//! Tall indicator matrices contain many repeated column pairs. Tally
//! XᵀX once, then solve on the features without scanning every observation
//! at each iteration. Center with the rank-one correction for an intercept.
use super::{CsrMatrix, IndicatorCodes, MultiLinearModel};
use crate::{Axis, Vector};
use ndarray::ArrayView1;

const MAX_ROW_ENTRIES: usize = 32;

fn start(j: usize) -> usize {
    j * (j + 1) / 2
}

fn use_counts(n: usize, p: usize, nnz: usize, alpha: f64) -> bool {
    // Keep the temporary triangular count table under 33 MiB. The
    // penalty must bound conditioning before forming normal equations.
    p <= 4096
        && n >= 1024
        && n / p >= 16
        && n <= u32::MAX as usize
        && start(p) <= nnz
        && nnz <= n.saturating_mul(16)
        && alpha.is_normal()
        && alpha > 0.
        && alpha >= f64::EPSILON.sqrt() * nnz as f64
}

pub(super) fn solve(
    x: &CsrMatrix,
    y: ArrayView1<'_, f64>,
    intercept: bool,
    alpha: f64,
) -> Option<MultiLinearModel> {
    let (n, p) = x.shape();
    if !use_counts(n, p, x.nnz(), alpha) || x.entries().any(|(_, value)| value != 1.) {
        return None;
    }
    let mut totals = Totals::new(p, y, intercept);
    for (i, &target) in y.iter().enumerate() {
        let columns = x.row_indices(i);
        if columns.len() > MAX_ROW_ENTRIES {
            return None;
        }
        totals.add(target, columns);
    }
    totals.fit(n, intercept, alpha)
}

pub(super) fn solve_codes(
    x: &IndicatorCodes<'_>,
    y: &Vector,
    alpha: f64,
) -> Option<MultiLinearModel> {
    let (n, p) = x.shape();
    if !use_counts(n, p, x.nnz(), alpha) {
        return None;
    }
    let mut totals = Totals::new(p, y.view(), true);
    let mut columns = [0; MAX_ROW_ENTRIES];
    let active = columns.get_mut(..x.n_fields())?;
    for (i, &target) in y.iter().enumerate() {
        for (out, column) in active.iter_mut().zip(x.row(i)) {
            *out = column;
        }
        totals.add(target, active);
    }
    totals.fit(n, true, alpha)
}

struct Totals {
    counts: Vec<u32>,
    rhs: Vector,
    center: f64,
    target_sum: f64,
}

impl Totals {
    fn new(p: usize, y: ArrayView1<'_, f64>, intercept: bool) -> Self {
        let n = y.len();
        let center = if intercept {
            y[0] + y.iter().map(|v| v - y[0]).sum::<f64>() / n as f64
        } else {
            0.
        };
        Self {
            counts: vec![0; start(p)],
            rhs: Vector::zeros(p),
            center,
            target_sum: 0.,
        }
    }

    fn add(&mut self, target: f64, columns: &[usize]) {
        let target = target - self.center;
        self.target_sum += target;
        for (k, &j) in columns.iter().enumerate() {
            self.rhs[j] += target;
            let row = &mut self.counts[start(j)..start(j + 1)];
            for &l in &columns[..=k] {
                row[l] += 1;
            }
        }
    }

    fn fit(self, n: usize, intercept: bool, alpha: f64) -> Option<MultiLinearModel> {
        let Self {
            counts,
            mut rhs,
            center,
            target_sum,
        } = self;
        let p = rhs.len();

        // A constant column disappears after centering. Remove its edges,
        // so cancellation against the rank-one term cannot give it a slope.
        let mass = Vector::from_shape_fn(p, |j| {
            let frequency = f64::from(counts[start(j) + j]);
            if intercept && frequency == n as f64 {
                0.
            } else {
                frequency
            }
        });
        let mean = if intercept {
            &mass / n as f64
        } else {
            Vector::zeros(p)
        };
        let diagonal = &mass + alpha;
        let mut offsets = Vec::with_capacity(p + 1);
        let mut indices = Vec::new();
        let mut pairs = Vec::new();
        offsets.push(0);
        for j in 0..p {
            if mass[j] != 0. {
                rhs[j] -= mean[j] * target_sum;
                for (l, &value) in counts[start(j)..start(j) + j].iter().enumerate() {
                    if value != 0 && mass[l] != 0. {
                        indices.push(l);
                        pairs.push(f64::from(value));
                    }
                }
            } else {
                rhs[j] = 0.;
            }
            offsets.push(indices.len());
        }
        drop(counts);
        let gram = CsrMatrix::new((p, p), offsets, indices, pairs).ok()?;
        let apply = |v: &Vector, out: &mut Vector| {
            let offset = mean.dot(v);
            for (j, entry) in out.iter_mut().enumerate() {
                *entry = diagonal[j] * v[j] - mass[j] * offset;
            }
            for j in 0..p {
                let mut sum = 0.;
                for (l, count) in gram.row(j) {
                    out[l] += count * v[j];
                    sum += count * v[l];
                }
                out[j] += sum;
            }
        };
        let scale = &diagonal - &(&mass * &mean);
        let slopes = conjugate_gradient(rhs, &scale, apply)?;
        MultiLinearModel::from_centered(
            slopes.insert_axis(Axis(0)),
            &mean,
            Vector::from_elem(1, center),
        )
        .ok()
    }
}

// Jacobi-preconditioned conjugate gradients. Check the actual residual
// before accepting the solution: recurrence error can hide slow convergence.
fn conjugate_gradient(
    rhs: Vector,
    diagonal: &Vector,
    apply: impl Fn(&Vector, &mut Vector),
) -> Option<Vector> {
    let p = rhs.len();
    let bound = rhs.dot(&rhs) * 1e-26; // Squared relative residual of 1e-13.
    let mut slopes = Vector::zeros(p);
    if !bound.is_finite() {
        return None;
    }
    if rhs.iter().all(|&v| v == 0.) {
        return Some(slopes);
    }
    let mut residual = rhs.clone();
    let mut direction = &residual / diagonal;
    let mut norm = residual.dot(&direction);
    let mut product = Vector::zeros(p);
    for _ in 0..(4 * p + 8).min(512) {
        apply(&direction, &mut product);
        let step = norm / direction.dot(&product);
        if !step.is_finite() || step <= 0. {
            return None;
        }
        slopes.scaled_add(step, &direction);
        residual.scaled_add(-step, &product);
        if residual.dot(&residual) <= bound {
            apply(&slopes, &mut product);
            product -= &rhs;
            return (product.dot(&product) <= 4. * bound).then_some(slopes);
        }
        let mut next = 0.;
        for (&v, &d) in residual.iter().zip(diagonal) {
            next += v * (v / d);
        }
        direction *= next / norm;
        for ((v, &r), &d) in direction.iter_mut().zip(&residual).zip(diagonal) {
            *v += r / d;
        }
        norm = next;
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Matrix, Result, csr::Features, linear_model::Ridge};

    #[test]
    fn indicator_products_preserve_the_penalized_fit() -> Result<()> {
        let x = Matrix::from_shape_fn((2048, 13), |(i, j)| {
            f64::from(match j {
                0 => true,
                1 | 2 => i % 13 < 6,
                3..=11 => (i / 13 + i % 5) % 9 == j - 3,
                _ => false,
            })
        });
        let y = Vector::from_shape_fn(x.nrows(), |i| 8. + (i as f64 / 21.).sin());
        let sparse = Features::from(&x).to_csr()?;
        for intercept in [true, false] {
            let ridge = Ridge::new(1.);
            let fit = solve(&sparse, y.view(), intercept, 1.).expect("indicator fit");
            let (lsqr, _) = ridge.solve_lsqr(
                &sparse,
                y.view().insert_axis(Axis(1)),
                None,
                intercept,
                1e-13,
                256,
            )?;
            assert!((&fit.coef - &lsqr.coef).iter().all(|v| v.abs() < 1e-9));
            assert!((fit.intercept[0] - lsqr.intercept[0]).abs() < 1e-9);
            assert_eq!(fit.coef[[0, 12]], 0.);
            if intercept {
                assert_eq!(fit.coef[[0, 0]], 0.);
            }
        }
        assert!(solve(&sparse, y.view(), true, 1e-12).is_none());
        assert!(solve(&Features::from(&(&x * 2.)).to_csr()?, y.view(), true, 1.).is_none());
        Ok(())
    }
}
