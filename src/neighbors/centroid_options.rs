//! Shrink class centers and, for unequal priors, compare standardized distances.
use super::{DistanceMetric, NearestCentroid};
use crate::{
    Labels, Matrix, Result,
    csr::Features,
    impute::{Mean, sparse_median},
};
use std::collections::BTreeMap;

type Groups = BTreeMap<usize, Vec<usize>>;

/// Class probabilities for [`NearestCentroid::fit_with_options`].
#[derive(Clone, Copy, Debug, Default)]
pub enum CentroidPriors<'a> {
    /// Ordinary nearest-center prediction in the original feature units.
    #[default]
    Uniform,
    /// Use each class's share of the training rows.
    Empirical,
    /// Finite nonnegative weights in sorted class order, normalized at fit.
    /// Each positive weight must remain positive after normalization.
    Explicit(&'a [f64]),
}

impl CentroidPriors<'_> {
    pub(super) fn resolve(self, groups: &Groups, n: usize) -> Result<Option<Vec<f64>>> {
        let prior: Vec<f64> = match self {
            Self::Uniform => return Ok(None),
            Self::Empirical => groups
                .values()
                .map(|rows| rows.len() as f64 / n as f64)
                .collect(),
            Self::Explicit(values) => {
                let largest = values.iter().copied().fold(0., f64::max);
                if values.len() != groups.len()
                    || values.iter().any(|v| !v.is_finite() || *v < 0.)
                    || largest == 0.
                {
                    return Err(
                        "expected one finite nonnegative prior per class and positive mass",
                    );
                }
                let total: f64 = values.iter().sum();
                let (scale, sum) = if total.is_finite() {
                    (1., total)
                } else {
                    (largest, values.iter().map(|v| v / largest).sum())
                };
                values
                    .iter()
                    .map(|&v| {
                        let prob = v / scale / sum;
                        if v > 0. && prob == 0. {
                            Err("positive class prior is too small after normalization")
                        } else {
                            Ok(prob)
                        }
                    })
                    .collect::<Result<_>>()?
            }
        };
        Ok(unequal(&prior).then_some(prior))
    }
}

fn unequal(prior: &[f64]) -> bool {
    prior.windows(2).any(|p| p[0] != p[1])
}

#[derive(Clone)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(deny_unknown_fields)
)]
pub(super) struct Discriminant {
    pub(super) prior: Vec<f64>,
    spread: Vec<f64>,
}

// Sum squared differences in units of the largest difference. Even when
// squaring would overflow or underflow, the pooled spread can be finite.
#[derive(Clone, Default)]
struct Squares {
    scale: f64,
    total: f64,
}

impl Squares {
    fn add(&mut self, x: f64, center: f64, count: usize) {
        if count == 0 || x == center {
            return;
        }
        let mut d = (x - center).abs();
        let mut copies = count as f64;
        if d.is_infinite() {
            d = (x * 0.5 - center * 0.5).abs();
            copies *= 4.;
        }
        if d > self.scale {
            self.total *= (self.scale / d).powi(2);
            self.scale = d;
        }
        self.total += copies * (d / self.scale).powi(2);
    }
}

pub(super) fn adjust(
    x: Features<'_>,
    groups: &Groups,
    centers: &mut Matrix,
    threshold: Option<f64>,
    prior: Option<Vec<f64>>,
) -> Result<Option<Discriminant>> {
    if threshold.is_none() && prior.is_none() {
        return Ok(None);
    }
    let (n, p) = x.shape();
    let mut sums = vec![Squares::default(); p];
    let mut means = threshold.map(|_| vec![Mean::EMPTY; p]);
    let mut stored = vec![0; p];
    for (rows, center) in groups.values().zip(centers.rows()) {
        stored.fill(0);
        for &i in rows {
            x.visit(i, |j, v| {
                if v != 0. {
                    if let Some(m) = &mut means {
                        m[j].observe(v);
                    }
                    sums[j].add(v, center[j], 1);
                    stored[j] += 1;
                }
            });
        }
        // Explicit and implicit zeros have the same contribution.
        for j in 0..p {
            sums[j].add(0., center[j], rows.len() - stored[j]);
        }
    }
    // Singleton classes have zero residuals. If every class is a singleton
    // there is no estimated spread: use the original units and no shrinkage.
    let df = (n - groups.len()).max(1) as f64;
    let spread: Vec<_> = sums
        .into_iter()
        .map(|s| s.scale * (s.total / df).sqrt())
        .collect();
    if spread.iter().any(|s| !s.is_finite()) {
        return Err("within-class standard deviation is too large");
    }
    if let (Some(lambda), Some(means)) = (threshold, means) {
        let mut positive: Vec<_> = spread.iter().copied().filter(|&s| s > 0.).collect();
        let median = sparse_median(&mut positive, p);
        let global: Vec<_> = means.iter().map(|m| m.finish(n)).collect();
        for (rows, mut center) in groups.values().zip(centers.rows_mut()) {
            let scale = (((n - rows.len()) as f64 / n as f64) / rows.len() as f64).sqrt();
            for j in 0..p {
                center[j] = shrink(center[j], global[j], spread[j], median, scale, lambda);
            }
        }
    }
    Ok(prior.map(|prior| Discriminant { prior, spread }))
}

// Move toward the mean by at most lambda * scale * (spread + median).
// Working directly in feature units also defines the zero-spread case.
fn shrink(center: f64, mean: f64, spread: f64, median: f64, scale: f64, lambda: f64) -> f64 {
    let mut delta = mean - center;
    let mut width = spread + median;
    let half = !delta.is_finite() || !width.is_finite();
    if half {
        delta = mean * 0.5 - center * 0.5;
        width = spread.midpoint(median);
    }
    // A subnormal threshold can vanish when multiplied by the class
    // factor alone, even though the step in feature units is normal.
    let factor = lambda * scale;
    let step = if factor.is_normal() {
        width * factor
    } else {
        width * scale * lambda
    };
    if step >= delta.abs() {
        mean
    } else if half {
        (center * 0.5 + step.copysign(delta)) * 2.
    } else {
        center + step.copysign(delta)
    }
}

impl Discriminant {
    // Use the same tolerance as the reference predictor's isclose check.
    // Keep the actual normalized probabilities available to callers.
    pub(super) fn standardize(&self) -> bool {
        let uniform = 1. / self.prior.len() as f64;
        self.prior
            .iter()
            .any(|p| *p == 0. || (p - uniform).abs() > 1e-8 + 1e-5 * uniform)
    }

    #[cfg(feature = "serde")]
    pub(super) fn valid(&self, (k, p): (usize, usize)) -> bool {
        self.prior.len() == k
            && self.spread.len() == p
            && unequal(&self.prior)
            && self.prior.iter().all(|v| (0.0..=1.).contains(v))
            && (self.prior.iter().sum::<f64>() - 1.).abs() <= 8. * k as f64 * f64::EPSILON
            && self.spread.iter().all(|v| v.is_finite() && *v >= 0.)
    }

    pub(super) fn predict(&self, fit: &NearestCentroid, x: Features<'_>) -> Result<Labels> {
        let (n, p) = x.shape();
        if p != self.spread.len() {
            return Err("query width does not match the fitted centroids");
        }
        x.validate(|_| true)?;
        let l1 = fit.effective_metric() == DistanceMetric::Manhattan;
        let mut active = self.prior.iter().enumerate().filter(|(_, v)| **v > 0.);
        if let Some((only, _)) = active.next()
            && active.next().is_none()
        {
            return Ok(Labels::from_elem(n, fit.classes()[only]));
        }
        let offsets: Vec<_> = self.prior.iter().map(|&p| -2. * p.ln()).collect();
        let mut labels = Labels::zeros(n);
        for (i, label) in labels.iter_mut().enumerate() {
            let mut best = f64::INFINITY;
            let mut penalty = f64::INFINITY;
            for (k, center) in fit.centroids().rows().into_iter().enumerate() {
                if self.prior[k] == 0. {
                    continue;
                }
                let mut distance = 0_f64;
                let mut observe = |j: usize, v: f64| {
                    let s = self.spread[j];
                    let mut delta = v - center[j];
                    if s > 0. {
                        delta = if delta.is_finite() {
                            delta / s
                        } else {
                            v / s - center[j] / s
                        };
                    }
                    distance = if l1 {
                        distance + delta.abs()
                    } else {
                        distance.hypot(delta)
                    };
                };
                match x {
                    Features::Dense(a) => {
                        for (j, &v) in a.row(i).iter().enumerate() {
                            observe(j, v);
                        }
                    }
                    Features::Sparse(a) => {
                        let mut row = a.row(i).peekable();
                        for j in 0..p {
                            observe(j, row.next_if(|&(col, _)| col == j).map_or(0., |(_, v)| v));
                        }
                    }
                }
                // Compare distance² - 2 log(prior) by factoring the
                // difference of squares. Equal large distances must still
                // resolve in favor of the more probable class.
                if !distance.is_finite() {
                    continue;
                }
                let better = if distance == best {
                    offsets[k] < penalty
                } else {
                    (distance - best) * (distance + best) < penalty - offsets[k]
                };
                if better {
                    best = distance;
                    penalty = offsets[k];
                    *label = fit.classes()[k];
                }
            }
            if !best.is_finite() {
                return Err("non-finite standardized distance to every class with positive prior");
            }
        }
        Ok(labels)
    }
}
