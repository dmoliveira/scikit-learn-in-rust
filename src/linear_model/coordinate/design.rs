//! Center and row-scale the design once, before the first coordinate sweep.
//! Keep a column's origin separate from the mean of its deviations: adding
//! them before subtraction can round away a fraction of the entire spread.
use crate::{
    Axis, Matrix, Result, Vector,
    csr::CsrMatrix,
    sample_weight::{self, Rules},
};
use ndarray::{ArrayView2, ArrayViewMut1, s};

pub(super) fn weights(w: Option<&Vector>, n: usize) -> Result<Option<Vector>> {
    let Some(w) = w else { return Ok(None) };
    sample_weight::check(Some(w), n, Rules::SIGNED)?;
    // A common sign cancels in w_i / sum(w). Check the original signs:
    // dividing by the largest magnitude could hide a tiny opposite weight.
    let (lo, hi) = w
        .iter()
        .fold((0_f64, 0_f64), |(lo, hi), &v| (lo.min(v), hi.max(v)));
    if lo < 0. && hi > 0. {
        return Err("nonzero sample weights must all have the same sign");
    }
    let mut scaled = w / if hi > 0. { hi } else { lo };
    scaled *= n as f64 / scaled.sum();
    Ok(Some(scaled))
}

pub(super) fn anchor(weights: Option<&Vector>) -> usize {
    // Weights have mean one. Don't anchor on a masked or tiny-weight
    // outlier, even if it happens to be the first observation.
    weights.map_or(0, |w| w.iter().position(|&v| v >= 0.5).unwrap())
}

/// Pack features and targets the same way: each output row is one
/// contiguous coordinate. Unweighted dense fits need no row-scale vectors.
pub(super) fn dense(
    a: ArrayView2<'_, f64>,
    order: Option<&[usize]>,
    anchor: Option<usize>,
    weights: Option<&Vector>,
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
    for (j, col) in columns.rows_mut().into_iter().enumerate() {
        mean[j] = center_scale(col, anchor, weights);
    }
    (columns, mean)
}

/// Use identical arithmetic when refilling one independent response.
pub(super) fn center_scale(
    mut col: ArrayViewMut1<'_, f64>,
    anchor: Option<usize>,
    weights: Option<&Vector>,
) -> f64 {
    let n = col.len();
    let mut mean = 0.;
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
        mean = origin + shift;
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
    mean
}

/// A coordinate with implicit observations stores only its scaled nonzeros.
/// Its missing constant term points along `root`, not the all-ones vector.
pub(super) struct Center {
    pub root: Vector,
    pub implicit: Vec<bool>,
}

// If a column contains almost all of the weight, subtracting its mass
// from n can erase an entire group of observations. Sum the gaps between
// stored row IDs without subtraction. Share a sum tree across suspect
// columns so even a single heavy row shared by many features stays sparse.
struct WeightSums(Vec<f64>);

impl WeightSums {
    fn new(weights: &Vector) -> Self {
        let n = weights.len();
        let mut sums = vec![0.; n];
        sums.extend(weights.iter().copied());
        for i in (1..n).rev() {
            sums[i] = sums[2 * i] + sums[2 * i + 1];
        }
        Self(sums)
    }

    fn omitted(&self, ids: &[usize]) -> f64 {
        let n = self.0.len() / 2;
        let mut start = 0;
        let mut sum = 0.;
        for end in ids.iter().copied().chain([n]) {
            let (mut l, mut r) = (n + start, n + end);
            while l < r {
                if l % 2 == 1 {
                    sum += self.0[l];
                    l += 1;
                }
                if r % 2 == 1 {
                    r -= 1;
                    sum += self.0[r];
                }
                l /= 2;
                r /= 2;
            }
            start = end + 1;
        }
        sum
    }
}

pub(super) fn sparse(
    a: &CsrMatrix,
    order: Option<&[usize]>,
    anchor: Option<usize>,
    weights: Option<Vector>,
    norms: &mut Vector,
) -> (CsrMatrix, Vector, Option<Center>) {
    let (n, p) = (order.map_or(a.shape().0, <[usize]>::len), a.shape().1);
    let weight = |i: usize| weights.as_ref().map_or(1., |w| w[i]);
    let active = weights
        .as_ref()
        .map_or(n, |w| w.iter().filter(|&&v| v > 0.).count());
    let mut columns = order.map_or_else(|| a.transpose(), |rows| a.transpose_rows(rows));
    let mut mean = Vector::zeros(p);
    let mut implicit = vec![false; p];
    let mut sums = None;
    for j in 0..p {
        let (ids, values) = columns.row_mut(j);
        let mut offset = 0.;
        if let Some(i) = anchor {
            // A sensor stored in every contributing row can be centered in
            // place. Keeping its large offset in the residual would also
            // spoil correlations with the other (genuinely sparse) columns.
            let complete = ids.len() == n
                || (ids.len() >= active
                    && ids.iter().filter(|&&k| weight(k) > 0.).count() == active);
            let origin = if complete {
                values[ids.binary_search(&i).unwrap()]
            } else {
                0.
            };
            let mut total = 0.;
            for (&k, v) in ids.iter().zip(&mut *values) {
                let w = weight(k);
                *v = if w == 0. { 0. } else { *v - origin };
                total += w * *v;
            }
            let shift = total / n as f64;
            mean[j] = origin + shift;
            if complete {
                for v in &mut *values {
                    *v -= shift;
                }
            } else {
                offset = shift;
                implicit[j] = shift != 0.;
            }
        }
        let mut mass = 0.;
        for (&i, v) in ids.iter().zip(values) {
            let w = weight(i);
            let root = w.sqrt();
            mass += w;
            norms[j] += (root * (*v - offset)).powi(2);
            *v *= root;
        }
        if implicit[j] {
            let mut missing = n as f64 - mass;
            if let Some(w) = &weights
                && missing < f64::EPSILON.sqrt() * n as f64
            {
                missing = sums.get_or_insert_with(|| WeightSums::new(w)).omitted(ids);
            }
            norms[j] += (missing.sqrt() * offset).powi(2);
        }
    }
    let center = implicit.contains(&true).then(|| {
        let root = weights.map_or_else(
            || Vector::ones(n),
            |mut w| {
                w.mapv_inplace(f64::sqrt);
                w
            },
        );
        Center { root, implicit }
    });
    (columns, mean, center)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_weight_includes_prefix_interior_and_suffix_gaps() {
        for n in 1..=10 {
            let w = Vector::from_shape_fn(n, |i| 2f64.powi((i % 4) as i32 - 65));
            let sums = WeightSums::new(&w);
            for mask in 0..1usize << n {
                let ids: Vec<_> = (0..n).filter(|i| mask & (1 << i) != 0).collect();
                let expected = (0..n)
                    .filter(|i| !ids.contains(i))
                    .map(|i| w[i])
                    .sum::<f64>();
                assert_eq!(sums.omitted(&ids), expected);
            }
        }
    }
}
