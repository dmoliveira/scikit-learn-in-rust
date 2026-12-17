//! Leave-one-out weights and symmetric gradient for NeighborhoodComponentsAnalysis.
use crate::{
    Axis, Labels, Matrix, distance2, finite_matrix,
    reduction::{FoldSum, Products, weighted_contrast},
};
use ndarray::{ArrayView1, ArrayView2};
use rayon::prelude::*;
use std::borrow::Cow;

// Both the loss and the gradient depend only on feature differences.
// A common offset can erase those differences in X Aᵀ or amplify tiny
// errors in the zero column sums of dZ when multiplying dZᵀ X. Shift a
// column only when every subtraction is exact (Sterbenz's lemma).
pub(super) fn learning_coordinates(x: &Matrix) -> Cow<'_, Matrix> {
    let origin = x.map_axis(Axis(0), |col| {
        let (mut lo, mut hi) = (col[0], col[0]);
        for &v in col {
            lo = lo.min(v);
            hi = hi.max(v);
        }
        if lo > 0. && hi * 0.5 <= lo {
            lo
        } else if hi < 0. && lo * 0.5 >= hi {
            hi
        } else {
            0.
        }
    });
    if origin.iter().all(|&v| v == 0.) {
        Cow::Borrowed(x)
    } else {
        Cow::Owned(x - &origin)
    }
}

// |a-b|² - |a-c|² can be small even when neither square can be stored.
// Cancel the common a² first, then round only the difference.
#[cold]
fn gap(a: ArrayView1<'_, f64>, b: ArrayView1<'_, f64>, c: ArrayView1<'_, f64>) -> f64 {
    let mut delta = Products::ZERO;
    for ((&x, &y), &z) in a.iter().zip(b).zip(c) {
        if y != z {
            delta.add(y, y);
            delta.add(-z, z);
            delta.add_twice(x, z);
            delta.add_twice(-x, y);
        }
    }
    delta.rounded()
}

enum Shift {
    Distance(f64),
    Neighbor(usize),
}

struct Row {
    shift: Shift,
    inverse: f64,
    hit: f64,
    miss: f64,
}

impl Row {
    fn new(shift: Shift, sum: f64, hits: f64, misses: f64) -> Self {
        let hit = hits / sum;
        Self {
            shift,
            inverse: 1. / sum,
            hit,
            // A near-certain hit can still have a nonzero derivative.
            miss: if hit > 1. - f64::EPSILON.sqrt() {
                misses / sum
            } else {
                1. - hit
            },
        }
    }

    fn scan(i: usize, z: &Matrix, y: &Labels) -> Self {
        let zi = z.row(i);
        let (mut min, mut second) = (f64::INFINITY, f64::INFINITY);
        let (mut sum, mut hits, mut misses) = (0., 0., 0.);
        for (j, zj) in z.rows().into_iter().enumerate() {
            if i == j {
                continue;
            }
            let d = distance2(zi, zj);
            if !d.is_finite() {
                continue;
            }
            if d < min {
                let scale = (d - min).exp();
                sum *= scale;
                hits *= scale;
                misses *= scale;
                second = min;
                min = d;
            } else {
                second = second.min(d);
            }
            let weight = (min - d).exp();
            sum += weight;
            if y[i] == y[j] {
                hits += weight;
            } else {
                misses += weight;
            }
        }
        // Retry when rounding the two squared distances can materially
        // change their difference and the runner-up may carry weight.
        // exp(-746) already rounds to zero in binary64.
        let margin = min * f64::EPSILON * (z.ncols() as f64 + 4.);
        if !min.is_finite() || (margin > 1e-10 && second <= min + 746. + 4. * margin) {
            return Self::relative(i, z, y);
        }
        Self::new(Shift::Distance(min), sum, hits, misses)
    }

    #[cold]
    fn relative(i: usize, z: &Matrix, y: &Labels) -> Self {
        let zi = z.row(i);
        let mut nearest = usize::from(i == 0);
        for (j, zj) in z.rows().into_iter().enumerate() {
            if j != i && j != nearest && gap(zi, zj, z.row(nearest)) < 0. {
                nearest = j;
            }
        }
        let (mut hits, mut misses) = (0., 0.);
        for (j, zj) in z.rows().into_iter().enumerate() {
            if i != j {
                let weight = (-gap(zi, zj, z.row(nearest))).exp();
                if y[i] == y[j] {
                    hits += weight;
                } else {
                    misses += weight;
                }
            }
        }
        Self::new(Shift::Neighbor(nearest), hits + misses, hits, misses)
    }

    fn weight(&self, z: &Matrix, i: usize, j: usize, d: f64) -> f64 {
        match self.shift {
            Shift::Distance(min) => (min - d).exp(),
            Shift::Neighbor(k) => (-gap(z.row(i), z.row(j), z.row(k))).exp(),
        }
    }

    fn contribution(&self, z: &Matrix, i: usize, j: usize, d: f64, same: bool) -> f64 {
        self.weight(z, i, j, d) * self.inverse * if same { self.miss } else { -self.hit }
    }
}

// If a product can lose over sqrt(epsilon) in absolute terms, a small
// rounding error in dZ may dominate the true derivative. Recompute just
// those cells from directed hit/miss contrasts, before rounding dZ. Keep
// a single row of weights, and skip rows having only one kind of neighbor.
#[cold]
fn repair(x: &Matrix, z: &Matrix, y: &Labels, stats: &[Row], da: &mut Matrix) {
    let maxima =
        |a: &Matrix| a.map_axis(Axis(0), |col| col.iter().fold(0_f64, |m, v| m.max(v.abs())));
    let (xs, zs) = (maxima(x), maxima(z));
    let mut cells = Vec::new();
    for ((axis, column), v) in da.indexed_iter() {
        if !v.is_finite() || xs[column] * zs[axis] >= 1. / f64::EPSILON.sqrt() {
            cells.push((axis, column, FoldSum::ZERO));
        }
    }
    let (mut hits, mut misses) = (Vec::new(), Vec::new());
    for (i, row) in stats.iter().enumerate() {
        hits.clear();
        misses.clear();
        for (j, zj) in z.rows().into_iter().enumerate() {
            if j != i {
                let weight = row.weight(z, i, j, distance2(z.row(i), zj));
                if weight > 0. {
                    let group = if y[i] == y[j] { &mut hits } else { &mut misses };
                    group.push((j, weight));
                }
            }
        }
        if hits.is_empty() || misses.is_empty() {
            continue;
        }
        let scale = 2. * row.inverse * row.inverse;
        for (axis, column, total) in &mut cells {
            let point = |j: usize| (x[[j, *column]], z[[j, *axis]]);
            total.add(weighted_contrast(&hits, &misses, point(i), point, scale));
        }
    }
    for (axis, column, total) in cells {
        da[[axis, column]] = total.divided_by(1.);
    }
}

// Keep only row summaries. Recompute both directed probabilities when
// forming each row of the embedding gradient.
pub(super) fn objective(x: &Matrix, y: &Labels, params: &[f64], gradient: &mut [f64]) -> f64 {
    let shape = (params.len() / x.ncols(), x.ncols());
    let a = ArrayView2::from_shape(shape, params).unwrap();
    let z = x.dot(&a.t());
    if !finite_matrix(z.view()) {
        return f64::INFINITY;
    }
    let stats: Vec<_> = (0..z.nrows())
        .into_par_iter()
        .with_min_len(32)
        .map(|i| Row::scan(i, &z, y))
        .collect();
    let mut dz = Matrix::zeros(z.dim());
    dz.axis_iter_mut(Axis(0))
        .into_par_iter()
        .with_min_len(32)
        .enumerate()
        .for_each(|(i, mut row)| {
            let zi = z.row(i);
            for (j, zj) in z.rows().into_iter().enumerate() {
                if i == j {
                    continue;
                }
                let d = distance2(zi, zj);
                let same = y[i] == y[j];
                let factor = 2.
                    * (stats[i].contribution(&z, i, j, d, same)
                        + stats[j].contribution(&z, j, i, d, same));
                if factor == 0. {
                    continue;
                }
                for ((g, &a), &b) in row.iter_mut().zip(zi).zip(zj) {
                    let diff = a - b;
                    *g += if diff.is_finite() {
                        factor * diff
                    } else {
                        factor * a - factor * b
                    };
                }
            }
        });
    let mut da = dz.t().dot(x);
    let max_abs = |a: &Matrix| a.iter().fold(0_f64, |m, v| m.max(v.abs()));
    if !finite_matrix(da.view()) || max_abs(x) * max_abs(&z) >= 1. / f64::EPSILON.sqrt() {
        repair(x, &z, y, &stats, &mut da);
    }
    for (g, &v) in gradient.iter_mut().zip(&da) {
        *g = v;
    }
    -stats.iter().map(|s| s.hit).sum::<f64>()
}
