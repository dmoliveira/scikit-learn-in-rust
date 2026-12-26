//! Fuse a block of certified assignments with its contribution to the next
//! centers. Intermediate distances are only needed for empty-cluster repair.
use super::{Batch, Distances, Features, Matrix, Tiles, shift};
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

/// Use the product only to identify a well-separated center. Recompute
/// its distance in feature order for the ordinary inertia reduction.
pub(super) fn predict(
    rows: &Matrix,
    metric: &Distances<'_>,
    labels: &mut [usize],
    distances: &mut [f64],
) -> bool {
    let centers = metric.centers;
    let (k, p) = centers.dim();
    if p < 256
        || !(8..=64).contains(&k)
        || centers.len() > Tiles::MAX_VALUES
        || rows.nrows() < 256
        || rayon::current_num_threads() != 1
    {
        return false;
    }
    let norms: Vec<_> = centers.rows().into_iter().map(|c| c.dot(&c)).collect();
    let scale = max_norm(rows) + norms.iter().copied().fold(0., f64::max);
    if !scale.is_finite() || scale > 1e200 {
        return false;
    }
    let Some(products) = gemm_scores(rows.view(), centers) else {
        return false;
    };
    let gap = 64. * (p + 4) as f64 * (f64::EPSILON * scale + f64::MIN_POSITIVE);
    for (i, scores) in products.rows().into_iter().enumerate() {
        if let Some(j) = winner(scores.as_slice().unwrap(), &norms, gap) {
            labels[i] = j;
            distances[i] = rows
                .row(i)
                .iter()
                .zip(centers.row(j))
                .map(|(&a, &b)| (a - b).powi(2))
                .sum();
        } else {
            (labels[i], distances[i]) = metric.nearest(i);
        }
    }
    true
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
    // ||x||² cancels between centers. The absolute dot-product terms sum
    // to at most (||x||² + ||c||²)/2. Allow for p rounded additions in
    // each dot, the ordered squared differences and both sides of the gap.
    // Packing caps p at 2^17. Include underflow even when scale rounds to 0.
    let gap = 64. * (p + 4) as f64 * (f64::EPSILON * scale + f64::MIN_POSITIVE);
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
