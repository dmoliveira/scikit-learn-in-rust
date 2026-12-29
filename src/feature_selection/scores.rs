//! Column tests with one pass over each stored column. Implicit zeros form
//! a single additional group; sparse inputs never become dense matrices.
use crate::{Labels, Result, Vector, csr::Features};
use rayon::prelude::*;
use statrs::{
    distribution::{ChiSquared, ContinuousCDF},
    function::beta::beta_reg,
};

enum Columns<'a> {
    Dense(&'a crate::Matrix),
    Sparse(crate::csr::CsrMatrix),
}

impl<'a> Columns<'a> {
    fn new(x: Features<'a>) -> Self {
        match x {
            Features::Dense(x) => Self::Dense(x),
            Features::Sparse(x) => Self::Sparse(x.transpose()),
        }
    }
    fn visit(&self, j: usize, mut f: impl FnMut(usize, f64)) {
        match self {
            Self::Dense(x) => {
                for (i, &v) in x.column(j).iter().enumerate() {
                    f(i, v);
                }
            }
            Self::Sparse(x) => {
                for (i, v) in x.row(j) {
                    f(i, v);
                }
            }
        }
    }
}

#[derive(Default, Clone, Copy)]
struct Moment {
    n: usize,
    // Keep the running mean relative to the first reading. The absolute
    // mean of nearby timestamps may round back to one of the readings.
    origin: f64,
    mean: f64,
    m2: f64,
}

impl Moment {
    fn push(&mut self, x: f64) -> f64 {
        if self.n == 0 {
            self.origin = x;
        }
        let x = x - self.origin;
        self.n += 1;
        let d = x - self.mean;
        self.mean += d / self.n as f64;
        self.m2 += d * (x - self.mean);
        d
    }
    fn difference(&self, other: &Self) -> f64 {
        (self.origin - other.origin) + (self.mean - other.mean)
    }
    fn pad(&mut self, total: usize) {
        if self.n != total {
            // Merge the group of implicit zeros in original coordinates.
            self.mean += self.origin;
            self.origin = 0.;
            let fraction = self.n as f64 / total as f64;
            self.m2 += self.mean.powi(2) * fraction * (total - self.n) as f64;
            self.mean *= fraction;
            self.n = total;
        }
    }
}

fn paired(data: Vec<(f64, f64)>) -> (Vector, Vector) {
    let (s, p): (Vec<_>, Vec<_>) = data.into_iter().unzip();
    (s.into(), p.into())
}

// Evaluate the upper tail directly: subtracting the lower CDF from 1
// would erase significant p-values for strongly predictive columns.
fn f_tail(score: f64, df: f64, residual: f64) -> f64 {
    if score.is_nan() {
        return f64::NAN;
    }
    beta_reg(residual / 2., df / 2., residual / (residual + df * score))
}

/// Pearson correlations. Constant columns or constant targets return zero.
pub fn r_regression<'a>(x: impl Into<Features<'a>>, y: &Vector) -> Result<Vector> {
    let x = x.into();
    x.validate(|_| true)?;
    let (n, p) = x.shape();
    if n != y.len() || y.iter().any(|v| !v.is_finite()) {
        return Err("expected one finite target per sample");
    }
    let mut target = Moment::default();
    for &v in y {
        target.push(v);
    }
    if target.m2 == 0. {
        return Ok(Vector::zeros(p));
    }
    let columns = Columns::new(x);
    let values: Result<Vec<_>> = (0..p)
        .into_par_iter()
        .map(|j| {
            let mut feature = Moment::default();
            let mut cross = 0.;
            let mut mean_y = 0.;
            columns.visit(j, |i, v| {
                let dx = feature.push(v);
                let dy = y[i] - target.origin;
                mean_y += (dy - mean_y) / feature.n as f64;
                cross += dx * (dy - mean_y);
            });
            // Among omitted rows x is zero; only the shift of the target
            // mean between the stored subset and all rows affects covariance.
            if feature.n < n {
                cross +=
                    feature.n as f64 * (feature.origin + feature.mean) * (mean_y - target.mean);
            }
            feature.pad(n);
            if feature.m2 == 0. {
                return Ok(0.);
            }
            if feature.m2 == target.m2 && cross.abs() == target.m2 && cross.is_finite() {
                return Ok(cross.signum());
            }
            let r = cross / feature.m2.sqrt() / target.m2.sqrt();
            if !r.is_finite() {
                return Err("correlation overflow; rescale features");
            }
            Ok(r.clamp(-1., 1.))
        })
        .collect();
    Ok(values?.into())
}

/// Univariate linear regression F test with an intercept.
pub fn f_regression<'a>(x: impl Into<Features<'a>>, y: &Vector) -> Result<(Vector, Vector)> {
    if y.len() < 3 {
        return Err("regression F test requires at least three samples");
    }
    let df = (y.len() - 2) as f64;
    let r = r_regression(x, y)?;
    Ok(paired(
        r.iter()
            .map(|&r| {
                let r2 = r * r;
                if r2 == 1. {
                    return (f64::MAX, 0.);
                }
                let score = df * r2 / (1. - r2);
                (score, f_tail(score, 1., df))
            })
            .collect(),
    ))
}

/// One-way analysis of variance, with class labels in arbitrary order.
pub fn f_classif<'a>(x: impl Into<Features<'a>>, y: &Labels) -> Result<(Vector, Vector)> {
    class_scores(x.into(), y, false)
}

/// Pearson chi-square for nonnegative feature totals grouped by class.
pub fn chi2<'a>(x: impl Into<Features<'a>>, y: &Labels) -> Result<(Vector, Vector)> {
    class_scores(x.into(), y, true)
}

fn class_scores(x: Features<'_>, y: &Labels, chi: bool) -> Result<(Vector, Vector)> {
    x.validate(|v| !chi || *v >= 0.)?;
    let (n, p) = x.shape();
    let mut labels = y.to_vec();
    labels.sort_unstable();
    labels.dedup();
    let k = labels.len();
    if n != y.len() || k < 2 || (!chi && n == k) {
        return Err("expected matching labels, multiple classes and positive degrees of freedom");
    }
    let mut counts = vec![0; k];
    let ids: Vec<_> = y
        .iter()
        .map(|v| {
            let c = labels.binary_search(v).unwrap();
            counts[c] += 1;
            c
        })
        .collect();
    let columns = Columns::new(x);
    let df = (k - 1) as f64;
    let stats: Result<Vec<_>> = if chi {
        let dist = ChiSquared::new(df).unwrap();
        (0..p)
            .into_par_iter()
            .map_init(
                || vec![0.; k],
                |sums, j| {
                    sums.fill(0.);
                    columns.visit(j, |i, v| sums[ids[i]] += v);
                    let mean = sums.iter().sum::<f64>() / n as f64;
                    if !mean.is_finite() {
                        return Err("class total overflow; rescale features");
                    }
                    if mean == 0. {
                        return Ok((f64::NAN, f64::NAN));
                    }
                    let score = sums
                        .iter()
                        .zip(&counts)
                        .map(|(&v, &m)| {
                            let expected = mean * m as f64;
                            (v - expected) / expected * (v - expected)
                        })
                        .sum();
                    Ok((score, dist.sf(score)))
                },
            )
            .collect()
    } else {
        let residual = (n - k) as f64;
        (0..p)
            .into_par_iter()
            .map_init(
                || vec![Moment::default(); k],
                |groups, j| {
                    groups.fill(Moment::default());
                    columns.visit(j, |i, v| {
                        groups[ids[i]].push(v);
                    });
                    for (g, &m) in groups.iter_mut().zip(&counts) {
                        g.pad(m);
                    }
                    let origin = &groups[0];
                    let mean = groups
                        .iter()
                        .map(|g| g.n as f64 * g.difference(origin))
                        .sum::<f64>()
                        / n as f64;
                    let between = groups
                        .iter()
                        .map(|g| g.n as f64 * (g.difference(origin) - mean).powi(2))
                        .sum::<f64>();
                    let within = groups.iter().map(|g| g.m2).sum::<f64>();
                    if !between.is_finite() || !within.is_finite() {
                        return Err("variance overflow; rescale features");
                    }
                    let score = (between / df) / (within / residual);
                    Ok((score, f_tail(score, df, residual)))
                },
            )
            .collect()
    };
    Ok(paired(stats?))
}
