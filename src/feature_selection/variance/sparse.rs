//! CSR statistics for [`VarianceThreshold`](super::VarianceThreshold).
//! Two passes (plus a retry on overflow) and O(width) workspace. Absent
//! entries are observed zeros. Only stored NaNs reduce the divisor.
use crate::{Result, Vector, csr::CsrMatrix, preprocessing::sparse_scatter, reduction::FoldSum};
use std::collections::HashMap;

// Keep the fields accessed together in each pass in one cache-friendly
// record. The extrema are no longer needed once the range is known.
#[derive(Clone)]
struct Readings {
    sum: f64,
    present: usize,
    lo: f64,
    hi: f64,
}

impl Readings {
    fn range(&self, rows: usize) -> f64 {
        if self.present < rows {
            self.hi.max(0.) - self.lo.min(0.)
        } else {
            self.hi - self.lo
        }
    }

    fn center(self, count: usize) -> Centered {
        Centered {
            mean: if count == 0 {
                0.
            } else {
                self.sum / count as f64
            },
            zeros: count - self.present,
            residual: 0.,
            scatter: 0.,
        }
    }
}

struct Centered {
    mean: f64,
    zeros: usize,
    residual: f64,
    scatter: f64,
}

struct Retry {
    count: usize,
    zeros: usize,
    mean: f64,
    sum: FoldSum,
    squares: FoldSum,
}

// A finite variance can have an infinite sum of squares, and even a
// constant column can overflow its sum. Repeat only the failed columns'
// arithmetic, preserving ordinary rounding at strict cutoffs elsewhere.
#[cold]
fn rescaled<const ALLOW_NAN: bool>(
    x: &CsrMatrix<ALLOW_NAN>,
    mut retry: HashMap<usize, Retry>,
    output: &mut [f64],
) -> Result<()> {
    // Each input is below 2^424 in magnitude. The sum of up to 2^64
    // squared deviations fits, and the range bound stays in raw units.
    let unit = 2_f64.powi(600);
    let scale = unit.recip();
    for (j, v) in x.entries() {
        if !v.is_nan()
            && let Some(col) = retry.get_mut(&j)
        {
            col.sum.add(v * scale);
        }
    }
    for col in retry.values_mut() {
        col.mean = col.sum.mean(col.count);
        col.sum = FoldSum::ZERO;
    }
    for (j, v) in x.entries() {
        if !v.is_nan()
            && let Some(col) = retry.get_mut(&j)
        {
            let d = v * scale - col.mean;
            col.sum.add(d);
            col.squares.add(d * d);
        }
    }
    for (j, col) in retry {
        let scatter = sparse_scatter(
            col.squares.mean(1),
            col.sum.mean(1),
            col.mean,
            col.zeros,
            col.count,
        );
        let variance = scatter / col.count as f64 * unit * unit;
        output[j] = variance.min(output[j]);
        if !output[j].is_finite() {
            return Err("feature moments overflow");
        }
    }
    Ok(())
}

pub(super) fn variances<const ALLOW_NAN: bool>(
    x: &CsrMatrix<ALLOW_NAN>,
    cap: bool,
) -> Result<Vector> {
    let (rows, width) = x.shape();
    let empty = Readings {
        sum: 0.,
        present: 0,
        lo: f64::INFINITY,
        hi: f64::NEG_INFINITY,
    };
    // A valid CSR width need not fit even one dense row of statistics.
    // Reserve the largest per-column record before any width-sized buffer.
    let mut columns = Vec::new();
    columns
        .try_reserve_exact(width)
        .map_err(|_| "too many columns for VarianceThreshold")?;
    columns.resize(width, empty);
    let mut missing = if ALLOW_NAN {
        vec![0usize; width]
    } else {
        Vec::new()
    };
    for (j, v) in x.entries() {
        if ALLOW_NAN && v.is_nan() {
            missing[j] += 1;
            continue;
        }
        let col = &mut columns[j];
        col.present += 1;
        col.sum += v;
        if cap {
            col.lo = col.lo.min(v);
            col.hi = col.hi.max(v);
        }
    }
    let observed = |j: usize| if ALLOW_NAN { rows - missing[j] } else { rows };
    // Store the range in the output until we have the variance. A missing
    // observation makes the range undefined, so leave the cap unbounded.
    let mut output = vec![f64::INFINITY; width];
    let mut centered: Vec<_> = columns
        .into_iter()
        .enumerate()
        .map(|(j, col)| {
            let count = observed(j);
            if cap && count == rows {
                output[j] = col.range(rows);
            }
            col.center(count)
        })
        .collect();
    for (j, v) in x.entries() {
        let col = &mut centered[j];
        // A stored NaN contributes zero *residual*, not the residual
        // of an observed zero. Keep the two sums in storage order.
        let d = if ALLOW_NAN && v.is_nan() {
            0.
        } else {
            v - col.mean
        };
        col.residual += d;
        col.scatter += d * d;
    }
    let mut retry = HashMap::new();
    for (j, col) in centered.into_iter().enumerate() {
        let count = observed(j);
        if count == 0 {
            output[j] = f64::NAN;
            continue;
        }
        let scatter = sparse_scatter(col.scatter, col.residual, col.mean, col.zeros, count);
        if scatter.is_finite() {
            output[j] = (scatter / count as f64).min(output[j]);
        } else {
            retry.insert(
                j,
                Retry {
                    count,
                    zeros: col.zeros,
                    mean: 0.,
                    sum: FoldSum::ZERO,
                    squares: FoldSum::ZERO,
                },
            );
        }
    }
    if !retry.is_empty() {
        rescaled(x, retry, &mut output)?;
    }
    Ok(output.into())
}
