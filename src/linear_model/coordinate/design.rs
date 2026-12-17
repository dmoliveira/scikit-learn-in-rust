//! Center and row-scale the design once, before the first coordinate sweep.
//! Keep a column's origin separate from the mean of its deviations: adding
//! them before subtraction can round away a fraction of the entire spread.
use crate::{
    Axis, Matrix, Result, Vector,
    csr::CsrMatrix,
    sample_weight::{self, Rules},
};
use ndarray::{ArrayView2, s};

pub(super) fn weight_scale(w: &Vector, n: usize) -> Result<f64> {
    sample_weight::check(Some(w), n, Rules::SIGNED)?;
    // A common sign cancels in w_i / sum(w). Check the original signs:
    // dividing by the largest magnitude could hide a tiny opposite weight.
    let (lo, hi) = w
        .iter()
        .fold((0_f64, 0_f64), |(lo, hi), &v| (lo.min(v), hi.max(v)));
    if lo < 0. && hi > 0. {
        return Err("nonzero sample weights must all have the same sign");
    }
    Ok(if hi > 0. { hi } else { lo })
}

pub(super) enum Weights {
    Mass(Vector),
    Roots(Vector),
}

pub(super) fn weights(w: Option<&Vector>, n: usize) -> Result<Option<Weights>> {
    let Some(w) = w else { return Ok(None) };
    let unit = weight_scale(w, n)?;
    let mut scaled = w / unit;
    let gain = n as f64 / scaled.sum();
    // A positive ratio may disappear before its square root is taken.
    // Keep one vector in either case. Only switch units for a fit that
    // would lose precision in the initial division.
    if scaled
        .iter()
        .zip(w)
        .any(|(&v, &raw)| v < f64::MIN_POSITIVE && raw != 0.)
    {
        let ratio = gain.sqrt() / unit.abs().sqrt();
        scaled.zip_mut_with(w, |v, &raw| {
            *v = if *v < f64::MIN_POSITIVE {
                raw.abs().sqrt() * ratio
            } else {
                (*v * gain).sqrt()
            };
        });
        Ok(Some(Weights::Roots(scaled)))
    } else {
        scaled *= gain;
        Ok(Some(Weights::Mass(scaled)))
    }
}

pub(super) fn anchor(weights: Option<&Weights>) -> usize {
    // Weights have mean one. Don't anchor on a masked or tiny-weight
    // outlier, even if it happens to be the first observation.
    let (values, threshold) = match weights {
        None => return 0,
        Some(Weights::Mass(w)) => (w, 0.5),
        Some(Weights::Roots(r)) => (r, std::f64::consts::FRAC_1_SQRT_2),
    };
    values.iter().position(|&v| v >= threshold).unwrap()
}

fn scaled_delta(value: f64, origin: f64, root: f64) -> f64 {
    if root == 0. {
        return 0.;
    }
    let delta = value - origin;
    if delta.is_finite() {
        delta * root
    } else {
        value * root - origin * root
    }
}

/// Pack features and targets the same way: each output row is one
/// contiguous coordinate. Unweighted dense fits need no row-scale vectors.
pub(super) fn dense(
    a: ArrayView2<'_, f64>,
    order: Option<&[usize]>,
    anchor: Option<usize>,
    weights: Option<&Weights>,
) -> (Matrix, Vector) {
    let (n, p) = (order.map_or(a.nrows(), <[usize]>::len), a.ncols());
    let mut columns = Matrix::zeros((p, n));
    let mut mean = Vector::zeros(p);
    // Read a tile of rows while it is hot, rather than walking the entire
    // input once for every feature. Column-major and strided inputs work too.
    let rows = (16_384 / p).clamp(1, n);
    let tiles = columns.axis_chunks_iter_mut(Axis(1), rows);
    if let Some(order) = order {
        // A K-fold complement is usually two runs. Copy entire contiguous
        // tiles, gathering just the seam (or a shuffled training window).
        for (ids, mut dst) in order.chunks(rows).zip(tiles) {
            let start = ids[0];
            if ids.iter().copied().eq(start..start + ids.len()) {
                dst.assign(&a.slice(s![start..start + ids.len(), ..]).t());
            } else {
                for (&i, mut col) in ids.iter().zip(dst.columns_mut()) {
                    col.assign(&a.row(i));
                }
            }
        }
    } else {
        for (src, mut dst) in a.axis_chunks_iter(Axis(0), rows).zip(tiles) {
            dst.assign(&src.t());
        }
    }
    let weights = match weights {
        Some(Weights::Roots(roots)) => {
            for (j, mut col) in columns.rows_mut().into_iter().enumerate() {
                let origin = anchor.map_or(0., |i| col[i]);
                col.zip_mut_with(roots, |v, &r| *v = scaled_delta(*v, origin, r));
                if anchor.is_some() {
                    // Apply each root twice, with the data between the
                    // two multiplications, to keep a tiny row in the mean.
                    let shift = col.dot(roots) / n as f64;
                    mean[j] = origin + shift;
                    col.scaled_add(-shift, roots);
                }
            }
            return (columns, mean);
        }
        Some(Weights::Mass(w)) => Some(w),
        None => None,
    };
    for (j, mut col) in columns.rows_mut().into_iter().enumerate() {
        let shift = if let Some(i) = anchor {
            let origin = col[i];
            let shift = if let Some(w) = weights {
                for (v, &w) in col.iter_mut().zip(w) {
                    *v = if w == 0. { 0. } else { *v - origin };
                }
                col.dot(w) / n as f64
            } else {
                col -= origin;
                col.sum() / n as f64
            };
            mean[j] = origin + shift;
            shift
        } else {
            0.
        };
        if let Some(w) = weights {
            // Fuse the remaining subtraction and scaling. No second
            // row-sized allocation is needed for the square roots.
            col.zip_mut_with(w, |v, &weight| *v = (*v - shift) * weight.sqrt());
        } else if shift != 0. {
            col -= shift;
        }
    }
    (columns, mean)
}

#[derive(Clone, Copy, PartialEq)]
pub(super) enum Centering {
    Stored,   // centered entries, with no contribution from missing rows
    Deferred, // subtract the mean along the entire root vector in the solver
    Gaps,     // centered entries, plus -mean * root on missing rows only
}

pub(super) struct Center {
    pub root: Vector,
    pub mode: Vec<Centering>,
}

// Stored positions are strictly increasing even on shuffled folds. Walk
// their complement without allocating a dense column or a second index.
fn gaps(n: usize, ids: impl Iterator<Item = usize>) -> impl Iterator<Item = usize> {
    let mut start = 0;
    ids.chain([n]).flat_map(move |end| {
        let missing = start..end;
        start = end + 1;
        missing
    })
}

/// Correlations and residual updates must use exactly the same column.
pub(super) fn visit(
    columns: &CsrMatrix,
    center: Option<&Center>,
    mean: &Vector,
    j: usize,
    mut apply: impl FnMut(usize, f64),
) {
    for (i, v) in columns.row(j) {
        apply(i, v);
    }
    if let Some(c) = center
        && c.mode[j] == Centering::Gaps
    {
        for i in gaps(c.root.len(), columns.row(j).map(|(i, _)| i)) {
            apply(i, -mean[j] * c.root[i]);
        }
    }
}

pub(super) fn sparse(
    a: &CsrMatrix,
    order: Option<&[usize]>,
    anchor: Option<usize>,
    weights: Option<Weights>,
    norms: &mut Vector,
) -> (CsrMatrix, Vector, Option<Center>) {
    let (n, p) = (order.map_or(a.shape().0, <[usize]>::len), a.shape().1);
    let (factors, rooted) = match &weights {
        Some(Weights::Roots(r)) => (Some(r), true),
        Some(Weights::Mass(w)) => (Some(w), false),
        None => (None, false),
    };
    let factor = |i: usize| factors.map_or(1., |w| w[i]);
    let root = |i: usize| if rooted { factor(i) } else { factor(i).sqrt() };
    let active = factors.map_or(n, |w| w.iter().filter(|&&v| v > 0.).count());
    let mut columns = order.map_or_else(|| a.transpose(), |rows| a.transpose_rows(rows));
    let mut mean = Vector::zeros(p);
    let mut mode = vec![Centering::Stored; p];
    for j in 0..p {
        let (ids, values) = columns.row_mut(j);
        let mut shift = 0.;
        let mut missing = 0.;
        if let Some(i) = anchor {
            // A sensor stored in every contributing row can be centered in
            // place. Keeping its large offset in the residual would also
            // spoil correlations with the other (genuinely sparse) columns.
            let complete = ids.len() == n
                || (ids.len() >= active
                    && ids.iter().filter(|&&k| factor(k) > 0.).count() == active);
            if !complete {
                let mass = if factors.is_none() {
                    ids.len() as f64
                } else {
                    ids.iter()
                        .map(|&k| if rooted { factor(k).powi(2) } else { factor(k) })
                        .sum()
                };
                missing = n as f64 - mass;
                // Subtracting two almost equal masses can erase the entire
                // variance of a nearly constant sensor. Below half precision,
                // center at the anchor and visit the implicit zeros directly.
                mode[j] = if factors.is_some() && missing <= n as f64 * f64::EPSILON.sqrt() {
                    Centering::Gaps
                } else {
                    Centering::Deferred
                };
            }
            let origin = match mode[j] {
                Centering::Stored => values[ids.binary_search(&i).unwrap()],
                Centering::Deferred => 0.,
                Centering::Gaps => ids.binary_search(&i).map_or(0., |k| values[k]),
            };
            let mut total = 0.;
            for (&k, v) in ids.iter().zip(&mut *values) {
                let w = factor(k);
                *v = if rooted {
                    scaled_delta(*v, origin, w)
                } else if w == 0. {
                    0.
                } else {
                    *v - origin
                };
                total += w * *v;
            }
            if mode[j] == Centering::Gaps {
                for k in gaps(n, ids.iter().copied()) {
                    total -= (origin * root(k)) * root(k);
                }
            }
            shift = total / n as f64;
            mean[j] = origin + shift;
            if mean[j] == 0. {
                mode[j] = Centering::Stored;
            }
        }
        for (&i, v) in ids.iter().zip(values) {
            let root = root(i);
            let centered = if rooted && anchor.is_some() {
                *v - root * shift
            } else {
                root * (*v - shift)
            };
            norms[j] += centered.powi(2);
            if mode[j] != Centering::Deferred {
                *v = centered;
            } else if !rooted {
                *v *= root;
            }
        }
        match mode[j] {
            Centering::Stored => {}
            Centering::Deferred => norms[j] += missing * shift.powi(2),
            Centering::Gaps => {
                for k in gaps(n, ids.iter().copied()) {
                    norms[j] += (mean[j] * root(k)).powi(2);
                }
            }
        }
    }
    let center = mode.iter().any(|&v| v != Centering::Stored).then(|| {
        let root = match weights {
            None => Vector::ones(n),
            Some(Weights::Roots(r)) => r,
            Some(Weights::Mass(mut w)) => {
                w.mapv_inplace(f64::sqrt);
                w
            }
        };
        Center { root, mode }
    });
    (columns, mean, center)
}
