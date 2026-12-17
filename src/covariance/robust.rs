//! Fast minimum covariance determinant (FastMCD) and robust Gaussian outliers.
use super::{CovarianceStats, FittedCovariance, Shrinkage};
use crate::{
    Array1, Axis, Matrix, Result, Vector, check, mt19937::Mt19937,
    preprocessing::contamination_cutoff,
};
use rayon::prelude::*;
use statrs::distribution::{ChiSquared, ContinuousCDF};
use std::ops::Deref;

/// Fit a low-determinant subset via concentration steps, then reweight by
/// the 97.5% chi-square ellipsoid.
#[derive(Clone, Copy, Debug)]
pub struct MinCovDet {
    pub support_fraction: Option<f64>,
    pub random_state: u32,
    pub assume_centered: bool,
    pub store_precision: bool,
}

impl Default for MinCovDet {
    fn default() -> Self {
        Self {
            support_fraction: None,
            random_state: 0,
            assume_centered: false,
            store_precision: true,
        }
    }
}

pub struct RobustFit {
    pub model: FittedCovariance,
    pub raw_location: Vector,
    pub raw_covariance: Matrix,
    pub raw_support: Array1<bool>,
    pub support: Array1<bool>,
    pub dist: Vector,
}

impl Deref for RobustFit {
    type Target = FittedCovariance;
    fn deref(&self) -> &Self::Target {
        &self.model
    }
}

struct Candidate {
    rows: Vec<usize>,
    fit: FittedCovariance,
}

fn nearest(dist: &Vector, h: usize) -> Vec<usize> {
    let mut ids: Vec<_> = (0..dist.len()).collect();
    ids.select_nth_unstable_by(h - 1, |&i, &j| dist[i].total_cmp(&dist[j]).then(i.cmp(&j)));
    ids.truncate(h);
    ids.sort_unstable();
    ids
}

fn subset(x: &Matrix, rows: &[usize], centered: bool) -> Result<FittedCovariance> {
    let mut blocks = rows.chunks((524288 / x.ncols()).clamp(1, 4096));
    let first = blocks
        .next()
        .ok_or("no observations in the robust support")?;
    let mut stats = CovarianceStats::from_batch(&x.select(Axis(0), first), centered)?;
    for block in blocks {
        stats.partial_fit(&x.select(Axis(0), block))?;
    }
    stats.estimate(Shrinkage::Fixed(0.), true)
}

impl Candidate {
    fn estimate(x: &Matrix, rows: Vec<usize>) -> Result<Self> {
        Ok(Self {
            fit: subset(x, &rows, false)?,
            rows,
        })
    }
    fn logdet(&self) -> f64 {
        -self.fit.precision.as_ref().unwrap().logdet
    }
    // Retain the h smallest squared distances. An exact concentration step
    // cannot increase the determinant; reject an increase from roundoff.
    fn refine(mut self, x: &Matrix, steps: usize) -> Result<Self> {
        for _ in 0..steps {
            if !self.logdet().is_finite() {
                break;
            }
            let rows = nearest(&self.fit.mahalanobis(x)?, self.rows.len());
            if rows == self.rows {
                break;
            }
            let next = Self::estimate(x, rows)?;
            if next.logdet() > self.logdet() {
                break;
            }
            self = next;
        }
        Ok(self)
    }
    fn transfer(&self, x: &Matrix, h: usize) -> Result<Self> {
        let rows = nearest(&self.fit.mahalanobis(x)?, h);
        Self::estimate(x, rows)?.refine(x, 30)
    }
}

// Keep only the winning matrices and one block of trials. In particular,
// a 500-start search must not retain 500 dense covariances and inverses.
fn screen(
    starts: &[Vec<usize>],
    count: usize,
    evaluate: impl Fn(&[usize]) -> Result<Candidate> + Send + Sync,
) -> Result<Vec<Candidate>> {
    let mut winners = Vec::new();
    for block in starts.chunks(16) {
        let fits = block
            .par_iter()
            .map(|rows| evaluate(rows))
            .collect::<Result<Vec<_>>>()?;
        winners.extend(fits);
        winners.sort_by(|a, b| a.logdet().total_cmp(&b.logdet()));
        winners.truncate(count);
    }
    Ok(winners)
}

fn starts(x: &Matrix, h: usize, trials: usize, rng: &mut Mt19937) -> Result<Vec<Candidate>> {
    // Draw sequentially so that the seed is independent of worker count.
    let starts: Vec<_> = (0..trials)
        .map(|_| {
            let mut rows = rng.permutation(x.nrows());
            rows.truncate(h);
            rows.sort_unstable();
            rows
        })
        .collect();
    screen(&starts, 10, |rows| {
        Candidate::estimate(x, rows.to_vec())?.refine(x, 2)
    })
}

// In one dimension the shortest half-sample interval supplies the center.
fn univariate(x: &Matrix, h: usize) -> Result<Candidate> {
    let mut sorted = x.column(0).to_vec();
    sorted.sort_unstable_by(f64::total_cmp);
    let intervals = || {
        sorted
            .windows(h + 1)
            .map(|w| (w[h] - w[0], (w[h] + w[0]) / 2.))
    };
    let width = intervals().map(|p| p.0).fold(f64::INFINITY, f64::min);
    let centers: Vec<_> = intervals().filter(|p| p.0 == width).map(|p| p.1).collect();
    let center = centers.iter().sum::<f64>() / centers.len() as f64;
    let ids = nearest(&x.column(0).mapv(|v| (v - center).abs()), h);
    let mut candidate = Candidate::estimate(x, ids)?;
    candidate.fit.location[0] = center;
    Ok(candidate)
}

fn search(x: &Matrix, h: usize, seed: u32) -> Result<Candidate> {
    let (n, p) = x.dim();
    if h == n {
        return Candidate::estimate(x, (0..n).collect());
    }
    if p == 1 {
        return univariate(x, h);
    }
    let mut rng = Mt19937::new(seed);
    let candidates = if n <= 500 {
        starts(x, h, 30, &mut rng)?
    } else {
        // Use small shuffled subsets, then screen their winners on up to
        // 1500 rows. Bound the initial search to 500 starts on large inputs.
        let order = rng.permutation(n);
        let group_size = n / (n / 300);
        let groups = (n / 300).min(50);
        let size = |m: usize| {
            if m == n {
                h
            } else {
                (m as f64 * (h as f64 / n as f64)).ceil() as usize
            }
        };
        let mut pooled = Vec::new();
        for ids in order.chunks_exact(group_size).take(groups) {
            let group = x.select(Axis(0), ids);
            for candidate in starts(&group, size(group_size), 500 / groups, &mut rng)? {
                pooled.push(candidate.rows.into_iter().map(|i| ids[i]).collect());
            }
        }
        let sample = rng.permutation(n);
        let m = n.min(1500);
        let merged = x.select(Axis(0), &sample[..m]);
        let mut finalists = screen(&pooled, if n > m { 10 } else { 1 }, |rows| {
            Candidate::estimate(x, rows.to_vec())?.transfer(&merged, size(m))
        })?;
        if n == m {
            let mut winner = finalists.pop().unwrap();
            for idx in &mut winner.rows {
                *idx = sample[*idx];
            }
            return Ok(winner);
        }
        finalists
    };
    // One full-data candidate at a time limits temporary storage to O(n+p²).
    let mut winner: Option<Candidate> = None;
    for candidate in candidates {
        let fit = candidate.transfer(x, h)?;
        if winner
            .as_ref()
            .is_none_or(|old| fit.logdet() < old.logdet())
        {
            winner = Some(fit);
        }
    }
    winner.ok_or("no robust covariance candidate")
}

fn mask(n: usize, ids: &[usize]) -> Array1<bool> {
    let mut out = Array1::from_elem(n, false);
    for &i in ids {
        out[i] = true;
    }
    out
}

// For a Gaussian truncated at quantile q of χ²_p, scale the covariance by
// q / F_{p+2}(F_p^{-1}(q)) to undo the effect of the truncation.
fn correction(p: usize, q: f64) -> (f64, f64) {
    if q == 1. {
        return (f64::INFINITY, 1.);
    }
    let cut = ChiSquared::new(p as f64).unwrap().inverse_cdf(q);
    let mass = ChiSquared::new(p as f64 + 2.).unwrap().cdf(cut);
    (cut, q / mass)
}

impl MinCovDet {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn fit(&self, x: &Matrix) -> Result<RobustFit> {
        let (n, p) = x.dim();
        check(x, p)?;
        let h = match self.support_fraction {
            None => (n + p + 1).div_ceil(2).min(n),
            Some(q) if q > 0. && q <= 1. => (n as f64 * q) as usize,
            _ => return Err("support_fraction must be in (0, 1]"),
        };
        if h < 2 {
            return Err("robust covariance needs at least two support rows");
        }
        let Candidate { rows, mut fit } = search(x, h, self.random_state)?;
        if self.assume_centered {
            fit = subset(x, &rows, true)?;
        }
        if h < n && fit.covariance.iter().all(|v| v.abs() <= 1e-8) {
            return Err("zero support covariance; increase support_fraction");
        }
        let (_, raw_factor) = correction(p, h as f64 / n as f64);
        let (cut, factor) = correction(p, 0.975);
        let distances = fit.mahalanobis(x)?;
        let kept: Vec<_> = distances
            .iter()
            .enumerate()
            .filter_map(|(i, &d)| (d < raw_factor * cut).then_some(i))
            .collect();
        let mut model = subset(x, &kept, self.assume_centered)?;
        model.covariance *= factor;
        let precision = model.precision.as_mut().unwrap();
        precision.matrix /= factor;
        precision.logdet -= p as f64 * factor.ln();
        let dist = model.mahalanobis(x)?;
        if !self.store_precision {
            model.precision = None;
        }
        Ok(RobustFit {
            model,
            dist,
            raw_location: fit.location,
            raw_covariance: fit.covariance,
            raw_support: mask(n, &rows),
            support: mask(n, &kept),
        })
    }
}

/// Classify Gaussian outliers by a quantile of robust squared distances.
#[derive(Clone, Copy, Debug)]
pub struct EllipticEnvelope {
    pub contamination: f64,
    pub estimator: MinCovDet,
}

impl Default for EllipticEnvelope {
    fn default() -> Self {
        Self {
            contamination: 0.1,
            estimator: MinCovDet::default(),
        }
    }
}

pub struct FittedEllipticEnvelope {
    pub fit: RobustFit,
    pub offset: f64,
}

impl Deref for FittedEllipticEnvelope {
    type Target = RobustFit;
    fn deref(&self) -> &Self::Target {
        &self.fit
    }
}

impl EllipticEnvelope {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn fit(&self, x: &Matrix) -> Result<FittedEllipticEnvelope> {
        if !(self.contamination > 0. && self.contamination <= 0.5) {
            return Err("contamination must be in (0, 0.5]");
        }
        let fit = self.estimator.fit(x)?;
        let mut scores: Vec<_> = fit.dist.iter().map(|d| -d).collect();
        let offset = contamination_cutoff(&mut scores, self.contamination);
        Ok(FittedEllipticEnvelope { fit, offset })
    }
    pub fn fit_predict(&self, x: &Matrix) -> Result<Array1<isize>> {
        let fit = self.fit(x)?;
        Ok(fit.dist.mapv(|d| if -d < fit.offset { -1 } else { 1 }))
    }
}

impl FittedEllipticEnvelope {
    pub fn score_samples(&self, x: &Matrix) -> Result<Vector> {
        Ok(-self.mahalanobis(x)?)
    }
    pub fn decision_function(&self, x: &Matrix) -> Result<Vector> {
        Ok(self.score_samples(x)? - self.offset)
    }
    pub fn predict(&self, x: &Matrix) -> Result<Array1<isize>> {
        Ok(self
            .decision_function(x)?
            .mapv(|v| if v < 0. { -1 } else { 1 }))
    }
}
