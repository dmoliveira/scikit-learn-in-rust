//! Smoothing is dense even for sparse documents. Validate the small set of
//! denominators first, then overwrite each class's existing output buffers.
use super::{DiscreteModel, DiscreteOptions, Likelihood};
use crate::naive_bayes::EMPTY_LIKELIHOOD;
use crate::{Matrix, Result, Vector};
use ndarray::{ArrayViewMut1, Zip};

const OVERFLOW: &str = "discrete likelihood overflow; rescale counts or smoothing";

// Short documents tend to leave many identical counts. Cache exact integer
// arguments only: fractional weights must take the ordinary logarithm.
const CACHE: usize = 64;

enum Complements<'a> {
    Pair(&'a Matrix),
    // Keep one largest class count out of each column sum. Subtracting it
    // from a rounded grand total can erase every other class in that column.
    Split {
        counts: &'a Matrix,
        largest: Vector,
        rest: Vector,
    },
}

impl<'a> Complements<'a> {
    fn new(counts: &'a Matrix) -> Result<Self> {
        if counts.nrows() == 2 {
            return Ok(Self::Pair(counts));
        }
        let mut largest = counts.row(0).to_owned();
        let mut rest = Vector::zeros(counts.ncols());
        for row in counts.rows().into_iter().skip(1) {
            Zip::from(&mut largest)
                .and(&mut rest)
                .and(row)
                .for_each(|top, sum, &n| {
                    *sum += top.min(n);
                    *top = top.max(n);
                });
        }
        // A one-class fit never uses its own counts in a denominator.
        if counts.nrows() == 1 && largest.iter().any(|v| !v.is_finite()) {
            return Err(OVERFLOW);
        }
        Ok(Self::Split {
            counts,
            largest,
            rest,
        })
    }

    fn map(&self, k: usize, out: ArrayViewMut1<f64>, f: impl Fn(f64) -> f64) {
        match self {
            Self::Pair(counts) => Zip::from(out)
                .and(counts.row(1 - k))
                .for_each(|v, &n| *v = f(n)),
            Self::Split {
                counts,
                largest,
                rest,
            } => Zip::from(out)
                .and(counts.row(k))
                .and(largest)
                .and(rest)
                .for_each(|v, &n, &top, &sum| {
                    // When n < top, the result includes top, so cancellation
                    // in the smaller terms cannot dominate the result.
                    *v = f(if n == top { sum } else { top + (sum - n) });
                }),
        }
    }
}

fn denominators(
    counts: &Matrix,
    complements: Option<&Complements<'_>>,
    options: DiscreteOptions,
) -> Result<Vector> {
    let DiscreteOptions { kind, alpha, .. } = options;
    // Match ndarray's contiguous row reduction, including its order of
    // additions. Adding width * alpha after summation rounds differently.
    let mut scratch = Vector::zeros(counts.ncols());
    let mut out = Vector::zeros(counts.nrows());
    for (k, dst) in out.iter_mut().enumerate() {
        if let Some(other) = complements {
            other.map(k, scratch.view_mut(), |n| n + alpha);
            if alpha == 0.
                && matches!(kind, Likelihood::Complement(true))
                && scratch.iter().any(|&v| v == 0.)
            {
                return Err("cannot normalize infinite complement weights; use a positive alpha");
            }
        } else {
            Zip::from(&mut scratch)
                .and(counts.row(k))
                .for_each(|v, &n| *v = n + alpha);
        }
        let total = scratch.sum();
        if total == 0. {
            return Err(EMPTY_LIKELIHOOD);
        }
        *dst = total.ln();
        if !dst.is_finite() {
            return Err(OVERFLOW);
        }
    }
    Ok(out)
}

pub(super) fn tables(
    options: DiscreteOptions,
    classes: &Vector,
    counts: &Matrix,
    bias: &mut Vector,
    previous: Option<&mut DiscreteModel>,
) -> Result<(Matrix, Option<Matrix>)> {
    let DiscreteOptions { kind, alpha, .. } = options;
    let complements = matches!(kind, Likelihood::Complement(_))
        .then(|| Complements::new(counts))
        .transpose()?;
    let denom = match kind {
        Likelihood::Binary(_) => {
            if alpha == 0. && classes.iter().any(|&n| n == 0.) {
                return Err(EMPTY_LIKELIHOOD);
            }
            let d = classes.mapv(|n| (n + 2. * alpha).ln());
            if d.iter().any(|v| !v.is_finite()) {
                return Err(OVERFLOW);
            }
            d
        }
        Likelihood::Complement(true) if counts.ncols() == 1 => {
            return Err("cannot normalize zero complement weights");
        }
        _ => denominators(counts, complements.as_ref(), options)?,
    };

    // All fallible checks must finish before reusing either fitted table.
    let (mut weights, mut odds) = match previous {
        Some(m) => (std::mem::take(&mut m.feature_log_prob), m.log_odds.take()),
        None => (
            Matrix::zeros(counts.dim()),
            matches!(kind, Likelihood::Binary(_)).then(|| Matrix::zeros(counts.dim())),
        ),
    };
    let wide = counts.ncols() >= 512;
    // A minimum split length alone still starts the global worker pool.
    // Keep small tables and single-class fits entirely on this thread.
    let parallel = counts.len() >= 32_768 && counts.nrows() > 1;
    if let Some(odds) = &mut odds {
        // Sum absent contributions in feature order, even across threads.
        let rows = Zip::indexed(weights.rows_mut())
            .and(odds.rows_mut())
            .and(bias);
        let binary = |k: usize,
                      mut row: ArrayViewMut1<f64>,
                      mut odds: ArrayViewMut1<f64>,
                      bias: &mut f64| {
            let logs = |v: f64| {
                let present = (v + alpha).ln() - denom[k];
                let absent = (classes[k] - v + alpha).ln() - denom[k];
                // A certain term has log odds +∞. Check it as a requirement
                // at prediction instead of adding −∞ to every query.
                let baseline = if absent == f64::NEG_INFINITY {
                    0.
                } else {
                    absent
                };
                (present, present - absent, baseline)
            };
            let mut cache = [(0., 0., 0.); CACHE];
            let size = if wide {
                CACHE.min((classes[k] as usize).saturating_add(1))
            } else {
                0
            };
            for (i, entry) in cache[..size].iter_mut().enumerate() {
                *entry = logs(i as f64);
            }
            for ((w, o), &n) in row.iter_mut().zip(&mut odds).zip(counts.row(k)) {
                let i = n as usize;
                let (present, log_odds, baseline) = if i < size && n == i as f64 {
                    cache[i]
                } else {
                    logs(n)
                };
                *w = present;
                *o = log_odds;
                *bias += baseline;
            }
        };
        if parallel {
            rows.par_for_each(binary);
        } else {
            rows.for_each(binary);
        }
    } else {
        if complements.is_some() && classes.len() > 1 {
            // ComplementNB uses its prior only in the single-class case.
            bias.fill(0.);
        }
        let mut cache = [0.; CACHE];
        if wide {
            for (i, value) in cache.iter_mut().enumerate() {
                *value = (i as f64 + alpha).ln();
            }
        }
        let rows = Zip::indexed(weights.rows_mut());
        let terms = |k: usize, mut row: ArrayViewMut1<f64>| {
            let log_prob = |n: f64| {
                let i = n as usize;
                let log = if wide && i < CACHE && n == i as f64 {
                    cache[i]
                } else {
                    (n + alpha).ln()
                };
                log - denom[k]
            };
            if let Some(other) = &complements {
                other.map(k, row.view_mut(), log_prob);
                let divisor = if matches!(kind, Likelihood::Complement(true)) {
                    row.sum()
                } else {
                    -1.
                };
                row /= divisor;
            } else {
                Zip::from(&mut row)
                    .and(counts.row(k))
                    .for_each(|w, &n| *w = log_prob(n));
            }
        };
        if parallel {
            rows.par_for_each(terms);
        } else {
            rows.for_each(terms);
        }
    }
    Ok((weights, odds))
}
