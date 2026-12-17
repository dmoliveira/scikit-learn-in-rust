//! Smoothing is dense even for sparse documents. Validate the small set of
//! denominators first, then overwrite each class's existing output buffers.
use super::{DiscreteModel, DiscreteOptions, Likelihood};
use crate::naive_bayes::EMPTY_LIKELIHOOD;
use crate::{Axis, Matrix, Result, Vector};
use ndarray::{ArrayViewMut1, Zip};

const OVERFLOW: &str = "discrete likelihood overflow; rescale counts or smoothing";

// Short documents tend to leave many identical counts. Cache exact integer
// arguments only: fractional weights must take the ordinary logarithm.
const CACHE: usize = 64;

fn denominators(
    counts: &Matrix,
    totals: Option<&Vector>,
    options: DiscreteOptions,
) -> Result<Vector> {
    let DiscreteOptions { kind, alpha, .. } = options;
    // Match ndarray's contiguous row reduction, including its order of
    // additions. Adding width * alpha after summation rounds differently.
    let mut scratch = Vector::zeros(counts.ncols());
    let mut out = Vector::zeros(counts.nrows());
    for (dst, row) in out.iter_mut().zip(counts.rows()) {
        if let Some(all) = totals {
            Zip::from(&mut scratch)
                .and(row)
                .and(all)
                .for_each(|v, &n, &t| *v = t - n + alpha);
            if alpha == 0.
                && matches!(kind, Likelihood::Complement(true))
                && scratch.iter().any(|&v| v == 0.)
            {
                return Err("cannot normalize infinite complement weights; use a positive alpha");
            }
        } else {
            Zip::from(&mut scratch)
                .and(row)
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
    let totals = matches!(kind, Likelihood::Complement(_)).then(|| counts.sum_axis(Axis(0)));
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
        _ => denominators(counts, totals.as_ref(), options)?,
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
        if totals.is_some() && classes.len() > 1 {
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
            if let Some(all) = &totals {
                Zip::from(&mut row)
                    .and(counts.row(k))
                    .and(all)
                    .for_each(|w, &n, &t| *w = log_prob(t - n));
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
