//! Fuse a block of certified assignments with its contribution to the next
//! centers. Intermediate distances are only needed for empty-cluster repair.
use super::{Batch, Clusters, Distances, Features, Matrix, Tiles, shift};
use crate::accelerate::gemm_scores;
use ndarray::s;

const MIN_ROWS: usize = 1024;

fn max_norm(x: &Matrix) -> f64 {
    x.rows()
        .into_iter()
        .map(|row| row.dot(&row))
        .fold(0., f64::max)
}

fn winner(scores: &[f64], norms: &[f64], gap: f64) -> Option<usize> {
    let (mut j, mut best, mut second) = (0, f64::INFINITY, f64::INFINITY);
    for (i, (&norm, &dot)) in norms.iter().zip(scores).enumerate() {
        let value = norm - 2. * dot;
        if value < best {
            second = best;
            best = value;
            j = i;
        } else {
            second = second.min(value);
        }
    }
    (second.is_finite() && second - best > gap).then_some(j)
}

impl Clusters {
    #[doc(hidden)]
    pub fn can_bound_labels(&self) -> bool {
        let (k, p) = self.centers.dim();
        p >= 256
            && (8..=64).contains(&k)
            && self.centers.len() <= Tiles::MAX_VALUES
            && rayon::current_num_threads() == 1
    }

    /// Only if every block succeeds is the whole query's inertia known
    /// to be finite. Otherwise discard all labels and use the ordered sums.
    #[doc(hidden)]
    pub fn bounded_labels(&self, rows: &Matrix, labels: &mut [usize]) -> bool {
        let centers = &self.centers;
        let p = centers.ncols();
        if !self.can_bound_labels()
            || rows.ncols() != p
            || rows.nrows() != labels.len()
            || !rows.is_standard_layout()
        {
            return false;
        }
        let Ok(metric) = Distances::for_search(rows.into(), centers, labels.len()) else {
            return false;
        };
        // A NaN must invalidate the entire block, even if f64::max would
        // discard it. Each squared distance is at most twice the scale
        // (up to rounding), so even 2^64 rows cannot approach overflow.
        let mut largest = 0_f64;
        for row in rows.rows() {
            let norm = row.dot(&row);
            if !norm.is_finite() {
                return false;
            }
            largest = largest.max(norm);
        }
        let norms: Vec<_> = centers.rows().into_iter().map(|c| c.dot(&c)).collect();
        let scale = largest + norms.iter().copied().fold(0., f64::max);
        if scale > 1e200 {
            return false;
        }
        let gap = error_bound(p, scale);
        if let Some(products) = gemm_scores(rows.view(), centers) {
            for (i, scores) in products.rows().into_iter().enumerate() {
                labels[i] = winner(scores.as_slice().unwrap(), &norms, gap)
                    .unwrap_or_else(|| metric.nearest(i).0);
            }
        } else {
            // A short tail can still satisfy the whole-query bound.
            for (i, value) in labels.iter_mut().enumerate() {
                *value = metric.nearest(i).0;
            }
        }
        true
    }
}

fn error_bound(p: usize, scale: f64) -> f64 {
    // ||x||² cancels between centers. The absolute dot-product terms sum
    // to at most (||x||² + ||c||²)/2. Allow for p rounded additions in
    // each dot, the ordered squared differences and both sides of the gap.
    // Packing caps p at 2^17. Include underflow even when scale rounds to 0.
    64. * (p + 4) as f64 * (f64::EPSILON * scale + f64::MIN_POSITIVE)
}

fn step(x: &Matrix, centers: &Matrix, x_max: f64) -> Option<Matrix> {
    let (k, p) = centers.dim();
    let norms: Vec<_> = centers.rows().into_iter().map(|c| c.dot(&c)).collect();
    let scale = x_max + norms.iter().copied().fold(0., f64::max);
    // Even 2^64 unweighted rows at this scale cannot overflow intermediate
    // inertia or sums. Let the ordinary path check more extreme inputs.
    if !scale.is_finite() || scale > 1e200 {
        return None;
    }
    let gap = error_bound(p, scale);
    let mut sums = Matrix::zeros((k, p));
    let mut counts = vec![0_f64; k];
    let dest = sums.as_slice_mut()?;
    let mut block_start = 0;
    while block_start < x.nrows() {
        // Join a short tail so every product amortizes the BLAS call.
        let end = if x.nrows() - block_start < 3 * MIN_ROWS {
            x.nrows()
        } else {
            block_start + 2 * MIN_ROWS
        };
        let block = x.slice(s![block_start..end, ..]);
        let scores = gemm_scores(block, centers)?;
        let rows = block.as_slice()?.chunks_exact(p);
        let products = scores.as_slice()?.chunks_exact(k);
        for (row, scores) in rows.zip(products) {
            let j = winner(scores, &norms, gap)?;
            counts[j] += 1.;
            for (sum, value) in dest[j * p..(j + 1) * p].iter_mut().zip(row) {
                *sum += value;
            }
        }
        block_start = end;
    }
    for (mut row, count) in sums.rows_mut().into_iter().zip(counts) {
        if count == 0. {
            return None;
        }
        row *= count.recip();
    }
    Some(sums)
}

/// Return the completed updates and whether the shift met the stopping rule.
/// Discard an uncertain step in full, including all its partial sums.
pub(super) fn advance(
    batch: Batch<'_>,
    centers: &mut Matrix,
    limit: usize,
    threshold: f64,
) -> (usize, bool) {
    let Features::Dense(x) = batch.x else {
        return (0, false);
    };
    if batch.ids.is_some()
        || batch.weights.is_some()
        || !x.is_standard_layout()
        || x.nrows() < MIN_ROWS
        || x.ncols() < 256
        || !(8..=64).contains(&centers.nrows())
        || centers.len() > Tiles::MAX_VALUES
    {
        return (0, false);
    }
    let x_max = max_norm(x);
    for i in 0..limit {
        let Some(next) = step(x, centers, x_max) else {
            return (i, false);
        };
        let moved = shift(centers, &next);
        *centers = next;
        // Unchanged labels reproduce the same ordered means. That zero
        // shift stops on the same iteration as the ordinary label check.
        if moved <= threshold {
            return (i + 1, true);
        }
    }
    (limit, false)
}
