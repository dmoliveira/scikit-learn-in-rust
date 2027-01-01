//! Leading eigenpairs of a symmetric operator specified by its action on
//! one vector. Spectral embedding and centered CSR PCA share the restart.
use crate::{Axis, Matrix, Result, Vector, covariance::symmetric_eigen, mt19937::Mt19937};
use ndarray::{ArrayView1, ArrayViewMut1, s};

// Two orthogonalization passes avoid repeated Ritz values when dominant
// eigenvalues are close or exactly equal (disconnected components).
fn orthogonalize(v: &mut Vector, rows: &Matrix, used: usize) -> bool {
    for _ in 0..2 {
        for row in rows.slice(s![..used, ..]).rows() {
            let projection = row.dot(v);
            v.scaled_add(-projection, &row);
        }
    }
    let norm = v.dot(v).sqrt();
    if norm <= 1e-12 {
        return false;
    }
    *v /= norm;
    true
}

/// Thick-restarted block Krylov iteration. `apply` overwrites its output.
/// Both callers normalize the operator before specifying a residual tolerance.
/// The first k columns of the result correspond to the k largest eigenvalues.
pub(crate) fn leading(
    n: usize,
    k: usize,
    seed: u32,
    tolerance: f64,
    mut apply: impl FnMut(ArrayView1<'_, f64>, ArrayViewMut1<'_, f64>),
) -> Result<(Vector, Matrix)> {
    debug_assert!((1..=n).contains(&k));
    let width = k.saturating_mul(4).saturating_add(20).max(48).min(n);
    if n.saturating_mul(width) > isize::MAX as usize / size_of::<f64>() {
        return Err("spectral Krylov workspace is too large");
    }
    if width == n {
        // The entire space fits in one block. Use the coordinate basis
        // directly, including when the requested rank exceeds n / 2.
        let mut projected = Matrix::zeros((n, n));
        let mut e = Vector::zeros(n);
        for (i, row) in projected.rows_mut().into_iter().enumerate() {
            e[i] = 1.;
            apply(e.view(), row);
            e[i] = 0.;
        }
        let (values, axes) = symmetric_eigen(&((&projected + &projected.t()) * 0.5))?;
        // The direct solver has its own stopping criterion. Check the
        // requested modes against the original operator before returning.
        for (i, axis) in axes.columns().into_iter().take(k).enumerate() {
            apply(axis, e.view_mut());
            e.scaled_add(-values[i], &axis);
            let norm = e.iter().copied().fold(0_f64, f64::hypot);
            if !norm.is_finite() || norm > tolerance {
                return Err("sparse spectral eigensolver did not converge");
            }
        }
        return Ok((values, axes));
    }
    let keep = (k + 4).min(width / 2);
    let mut rng = Mt19937::new(seed);
    let mut q = Matrix::zeros((width, n));
    let mut aq = Matrix::zeros((width, n));
    let mut v = Vector::zeros(n);
    let mut retained = 0;
    for _ in 0..100 {
        let mut source = 0;
        for i in 0..width {
            if i >= retained {
                let mut independent = false;
                if retained > 0 || i >= k.max(2) {
                    while source < i {
                        v.assign(&aq.row(source));
                        source += 1;
                        if orthogonalize(&mut v, &q, i) {
                            independent = true;
                            break;
                        }
                    }
                }
                if !independent {
                    v.mapv_inplace(|_| rng.normal());
                    if !orthogonalize(&mut v, &q, i) {
                        return Err("could not expand the spectral basis");
                    }
                }
                q.row_mut(i).assign(&v);
            }
            apply(q.row(i), aq.row_mut(i));
        }
        let projected = q.dot(&aq.t());
        let (values, axes) = symmetric_eigen(&((&projected + &projected.t()) * 0.5))?;
        let ritz = axes.slice(s![.., ..keep]).t().dot(&q);
        let mut residual = axes.slice(s![.., ..k]).t().dot(&aq);
        let mut converged = true;
        for (i, mut row) in residual.axis_iter_mut(Axis(0)).enumerate() {
            row.scaled_add(-values[i], &ritz.row(i));
            if row.dot(&row) > tolerance * tolerance {
                converged = false;
            }
        }
        if converged {
            return Ok((values, ritz.reversed_axes()));
        }
        q.slice_mut(s![..keep, ..]).assign(&ritz);
        retained = keep;
    }
    Err("sparse spectral eigensolver did not converge")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_unrepresentable_basis_is_rejected_before_applying_the_operator() {
        let max_elements = isize::MAX as usize / size_of::<f64>();
        let full_width = max_elements.isqrt() + 1;
        for (n, k) in [(full_width, full_width), (max_elements / 48 + 1, 1)] {
            let result = leading(n, k, 0, 1e-12, |_, _| unreachable!());
            assert_eq!(result.err(), Some("spectral Krylov workspace is too large"));
        }
    }
}
