//! Shared binary and multinomial loss and probability kernels.
use crate::{Matrix, argmax};
use ndarray::ArrayViewMut1;

// Both the loss and its derivative use the same exponential in [0, 1].
// For a correct high-confidence prediction, compute the small tail directly:
// subtracting 1 from a rounded probability would erase the gradient.
#[inline]
pub(crate) fn binary_loss(z: f64, truth: usize) -> (f64, f64) {
    let sign = if truth == 1 { -1. } else { 1. };
    let margin = sign * z;
    let tail = (-margin.abs()).exp();
    let numerator = if margin < 0. { tail } else { 1. };
    (
        margin.max(0.) + tail.ln_1p(),
        sign * numerator / (1. + tail),
    )
}

#[inline]
pub(crate) fn binary_probabilities(z: f64) -> [f64; 2] {
    let tail = (-z.abs()).exp();
    let head = (1. + tail).recip();
    if z < 0. {
        [head, tail * head]
    } else {
        [tail * head, head]
    }
}

/// Calibration and multiclass SGD assign a uniform distribution when
/// every independent estimate vanishes. Divide directly: even a subnormal
/// positive total is usable, though its reciprocal can overflow.
pub(crate) fn normalize_or_uniform(mut row: ArrayViewMut1<'_, f64>) {
    let total = row.sum();
    if total == 0. {
        let p = 1. / row.len() as f64;
        row.fill(p);
    } else {
        row /= total;
    }
}

/// Either p or 1-p can be used for the Newton curvature q*(1-q).
/// Usually |gradient| suffices. For a confident mistake it can round to
/// one, erasing the curvature. Recover the small side from pre-stage
/// logits when subtraction would lose more than ten bits of precision.
#[inline]
pub(crate) fn curvature_factor(g: f64, scores: &Matrix, i: usize, j: usize) -> f64 {
    if g.abs() <= 1. - 1. / 1024. {
        return g.abs();
    }
    if scores.ncols() == 1 {
        let tail = (-scores[[i, 0]].abs()).exp();
        return tail / (1. + tail);
    }
    // Only the true class and at most one rival can need this pass.
    // Sum the remaining columns directly, not by subtraction.
    let row = scores.row(i);
    let peak = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let own = (row[j] - peak).exp();
    let rest: f64 = row
        .iter()
        .enumerate()
        .filter(|(c, _)| *c != j)
        .map(|(_, v)| (v - peak).exp())
        .sum();
    own.min(rest) / (own + rest)
}

pub(crate) fn binary_log_probabilities(z: f64) -> [f64; 2] {
    let offset = (-z.abs()).exp().ln_1p();
    [-z.max(0.) - offset, -(-z).max(0.) - offset]
}

// Return the negative log likelihood and overwrite the logits with dL/dlogit.
pub(crate) fn likelihood(scores: &mut [f64], truth: usize) -> f64 {
    if scores.len() == 1 {
        let (loss, gradient) = binary_loss(scores[0], truth);
        scores[0] = gradient;
        return loss;
    }
    // Keep one unit term out of the sum. Even if 1 + tail rounds to 1,
    // both log1p(tail) and the winning class residual are representable.
    let winner = argmax((&*scores).into());
    let best = scores[winner];
    let missing = best - scores[truth];
    let mut tail = 0.;
    for (j, v) in scores.iter_mut().enumerate() {
        *v = (*v - best).exp();
        if j != winner {
            tail += *v;
        }
    }
    for v in scores.iter_mut() {
        *v /= 1. + tail;
    }
    if truth == winner {
        scores[truth] = -tail / (1. + tail);
    } else {
        scores[truth] -= 1.;
    }
    missing + tail.ln_1p()
}

pub(crate) fn log_probabilities(mut scores: Matrix) -> Matrix {
    if scores.ncols() == 1 {
        let mut out = Matrix::zeros((scores.nrows(), 2));
        for (row, &z) in out
            .as_slice_mut()
            .unwrap()
            .as_chunks_mut::<2>()
            .0
            .iter_mut()
            .zip(&scores)
        {
            *row = binary_log_probabilities(z);
        }
        return out;
    }
    for mut row in scores.rows_mut() {
        let winner = argmax(row.view());
        let max = row[winner];
        row -= max;
        let tail: f64 = row
            .iter()
            .enumerate()
            .filter(|(j, _)| *j != winner)
            .map(|(_, v)| v.exp())
            .sum();
        row -= tail.ln_1p();
    }
    scores
}
