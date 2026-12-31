//! Weighted least squares for full data or a selection of rows. Share a
//! thin SVD across dense targets; for CSR, apply the centered design and
//! its transpose without storing the centered matrix.
use super::{LinearModel, SolverStop};
use crate::{
    Axis, Matrix, Result, Vector,
    csr::Features,
    sample_weight::{self, Rules},
};
use nalgebra::{DMatrix, Dyn, linalg::SVD};
use ndarray::ArrayView2;

mod center;
pub(super) use center::{Centering, Mean};
mod positive;

fn dense_solve(
    design: impl Fn() -> DMatrix<f64>,
    mut b: DMatrix<f64>,
    tol: f64,
    damp: f64,
) -> Result<DMatrix<f64>> {
    let a = design();
    if a.iter().chain(b.iter()).any(|v| !v.is_finite()) {
        return Err("weighted centering overflow");
    }
    let (n, p) = a.shape();
    let svd = a.svd(true, true);
    let scale = svd.singular_values.max();
    let roundoff = f64::EPSILON * n.max(p) as f64;
    // A computed numerical zero can otherwise produce an arbitrary null
    // component when damping is small. Omit it only if Ridge would retain
    // at most a roundoff fraction of its signal (s² / (s² + damp²)).
    let negligible = (scale * roundoff).min(damp * roundoff.sqrt());
    let solve = |svd: SVD<f64, Dyn, Dyn>, rhs: &DMatrix<f64>| {
        if damp == 0. {
            return svd.solve(rhs, tol * scale);
        }
        let mut projected = svd.u.unwrap().tr_mul(rhs);
        for (i, &s) in svd.singular_values.iter().enumerate() {
            if s <= negligible {
                projected.row_mut(i).fill(0.);
            } else {
                let norm = s.hypot(damp);
                projected.row_mut(i).scale_mut((s / norm) / norm);
            }
        }
        Ok(svd.v_t.unwrap().tr_mul(&projected))
    };
    // With dependent columns the bidiagonal SVD can lose accuracy in the
    // *retained* vectors as it deflates a numerical zero. A small singular
    // value alone is not a reason to truncate a regularized solution.
    let cutoff = if damp == 0. {
        roundoff.min(tol)
    } else {
        roundoff
    };
    let rank = svd.rank(scale * cutoff);
    // Allow the stationarity error from the directions actually dropped
    // by `solve`. Using the user cutoff itself can hide inaccurate large
    // singular vectors when only a numerical zero was discarded.
    let dropped = if damp == 0. {
        svd.singular_values
            .iter()
            .copied()
            .find(|&s| s <= tol * scale)
            .unwrap_or(0.)
    } else {
        0.
    };
    let solution = solve(svd, &b)?;
    if rank == 0 || rank == n.min(p) {
        return Ok(solution);
    }
    // Rebuild A only after dropping U. Test stationarity in the original
    // coordinates; for least squares allow for the requested SVD cutoff.
    let a = design();
    let gradient = a.tr_mul(&(&a * &solution - &b)) + (&solution * damp) * damp;
    let bound = 8. * roundoff * scale + dropped;
    if gradient
        .column_iter()
        .zip(b.column_iter())
        .all(|(g, target)| g.amax() <= bound * target.norm())
    {
        return Ok(solution);
    }
    // Reduce to R without explicitly forming Q. Drop roundoff rows only
    // when the penalty already damps directions at that scale.
    let qr = a.col_piv_qr();
    qr.q_tr_mul(&mut b);
    let permutation = qr.p().clone();
    let mut r = qr.unpack_r();
    if damp == 0. || negligible >= scale * cutoff {
        r.resize_vertically_mut(rank, 0.);
    }
    b.resize_vertically_mut(r.nrows(), 0.);
    permutation.inv_permute_columns(&mut r);
    solve(r.svd(true, true), &b)
}

#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct MultiLinearModel {
    /// One row per response, one column per feature.
    pub coef: Matrix,
    pub intercept: Vector,
}

impl MultiLinearModel {
    pub(super) fn from_centered(coef: Matrix, mx: &Vector, my: Vector) -> Result<Self> {
        let intercept = my - coef.dot(mx);
        if coef.iter().chain(&intercept).any(|v| !v.is_finite()) {
            return Err("nonfinite least-squares fit");
        }
        Ok(Self { coef, intercept })
    }

    pub fn predict<'a>(&self, x: impl Into<Features<'a>>) -> Result<Matrix> {
        predict(x.into(), &self.coef, &self.intercept)
    }

    pub(super) fn single(self) -> LinearModel {
        debug_assert_eq!(self.coef.nrows(), 1);
        LinearModel {
            coef: self.coef.index_axis_move(Axis(0), 0),
            intercept: self.intercept[0],
        }
    }
}

pub(super) fn predict(x: Features<'_>, coef: &Matrix, intercept: &Vector) -> Result<Matrix> {
    if x.shape().1 != coef.ncols() || intercept.is_empty() || intercept.len() != coef.nrows() {
        return Err("feature or response count mismatch");
    }
    x.validate(|_| true)?;
    let mut z = match x {
        #[cfg(target_os = "macos")]
        Features::Dense(a) => crate::accelerate::score_product(a, coef),
        #[cfg(not(target_os = "macos"))]
        Features::Dense(a) => a.dot(&coef.t()),
        Features::Sparse(a) => a.dot_transposed(coef),
    };
    z += intercept;
    if !crate::finite_matrix(z.view()) {
        for ((i, j), value) in z.indexed_iter_mut() {
            if !value.is_finite() {
                *value = super::retry_prediction(x, i, coef.row(j), intercept[j])?;
            }
        }
    }
    Ok(z)
}

/// Minimum-norm least squares, with an unpenalized intercept by default.
/// Dense input uses an SVD, CSR input uses matrix-free LSQR.
pub struct LinearRegression;

/// LSQR recurrence estimates for one response. The system includes damping
/// rows and uses weights divided by their maximum before centering/scaling.
#[derive(Clone, Copy, Debug)]
pub struct LsqrDiagnostics {
    pub n_iter: usize,
    pub stop_reason: SolverStop,
    /// Estimated Euclidean norm of `r = b - A x`.
    pub residual_norm: f64,
    /// Estimated Euclidean norm of `Aᵀ r`.
    pub normal_residual_norm: f64,
}

pub(super) fn tolerance(x: Features<'_>) -> f64 {
    match x {
        Features::Dense(x) => f64::EPSILON * x.nrows().max(x.ncols()) as f64,
        Features::Sparse(_) => 1e-10,
    }
}

impl LinearRegression {
    pub fn fit<'a>(&self, x: impl Into<Features<'a>>, y: &Vector) -> Result<LinearModel> {
        let x = x.into();
        self.solve(x, y.view().insert_axis(Axis(1)), None, true, tolerance(x))
            .map(MultiLinearModel::single)
    }

    pub fn fit_with_sample_weight<'a>(
        &self,
        x: impl Into<Features<'a>>,
        y: &Vector,
        w: &Vector,
    ) -> Result<LinearModel> {
        let x = x.into();
        self.solve(
            x,
            y.view().insert_axis(Axis(1)),
            Some(w),
            true,
            tolerance(x),
        )
        .map(MultiLinearModel::single)
    }

    pub fn fit_multiple<'a>(
        &self,
        x: impl Into<Features<'a>>,
        y: &Matrix,
    ) -> Result<MultiLinearModel> {
        let x = x.into();
        self.solve(x, y.view(), None, true, tolerance(x))
    }

    /// Weighted single- or multi-response solve. `tol` is the relative
    /// singular-value cutoff for dense data or the relative stopping
    /// tolerance for the sparse iterative solver.
    pub fn solve<'a>(
        &self,
        x: impl Into<Features<'a>>,
        y: ArrayView2<'_, f64>,
        weights: Option<&Vector>,
        fit_intercept: bool,
        tol: f64,
    ) -> Result<MultiLinearModel> {
        let data = RegressionData::new(x.into(), y, weights)?;
        let rows: Vec<_> = (0..y.nrows()).collect();
        data.solve(&rows, fit_intercept, tol)
    }
}

/// Validate once before drawing subsets. Row indices always refer to the
/// original input, including the sample weights.
pub(super) struct RegressionData<'a> {
    pub x: Features<'a>,
    pub y: ArrayView2<'a, f64>,
    pub weights: Option<&'a Vector>,
}

impl<'a> RegressionData<'a> {
    pub fn new(
        x: Features<'a>,
        y: ArrayView2<'a, f64>,
        weights: Option<&'a Vector>,
    ) -> Result<Self> {
        x.validate(|_| true)?;
        let (n, p) = x.shape();
        if y.is_empty() || n != y.nrows() || !crate::finite_matrix(y) {
            return Err("expected one finite target row per sample");
        }
        // Empty CSR rows can declare any width. Check the dense coefficient
        // table and the full n + p workspace for damped LSQR before a fold
        // or subset tries to allocate even the first feature mean.
        let limit = isize::MAX as usize / size_of::<f64>();
        if p > limit / y.ncols() || (matches!(x, Features::Sparse(_)) && n > limit - p) {
            return Err("too many features for least squares");
        }
        sample_weight::check(weights, y.nrows(), Rules::POSITIVE)?;
        Ok(Self { x, y, weights })
    }

    pub fn solve(&self, rows: &[usize], intercept: bool, tol: f64) -> Result<MultiLinearModel> {
        self.ridge(rows, intercept, tol, 0.)
    }

    pub fn ridge(
        &self,
        rows: &[usize],
        intercept: bool,
        tol: f64,
        alpha: f64,
    ) -> Result<MultiLinearModel> {
        self.ridge_with_reports(rows, intercept, tol, alpha, None)
            .map(|(model, _)| model)
    }

    pub fn ridge_with_reports(
        &self,
        rows: &[usize],
        intercept: bool,
        tol: f64,
        alpha: f64,
        max_iter: Option<usize>,
    ) -> Result<(MultiLinearModel, Vec<LsqrDiagnostics>)> {
        if !tol.is_finite() || tol <= 0. || !alpha.is_finite() || alpha < 0. {
            return Err("expected positive finite tolerance and nonnegative finite alpha");
        }
        let (n, p, k) = (rows.len(), self.x.shape().1, self.y.ncols());
        let c = self.center(rows, intercept)?;
        let root = &c.root;
        let damp = alpha.sqrt() / c.scale.sqrt();
        if !damp.is_finite() {
            return Err("ridge penalty overflow; rescale weights");
        }
        let centered = |i: usize, j: usize| c.my.weighted(j, self.y[[rows[i], j]], root[i]);
        let mut reports = Vec::new();
        let coef = match self.x {
            Features::Dense(x) => {
                let design =
                    || DMatrix::from_fn(n, p, |i, j| c.mx.weighted(j, x[[rows[i], j]], root[i]));
                let solution = dense_solve(design, DMatrix::from_fn(n, k, centered), tol, damp)?;
                Matrix::from_shape_fn((k, p), |(i, j)| solution[(j, i)])
            }
            Features::Sparse(x) => {
                let apply = |v: &Vector, u: &mut Vector, scale: f64| {
                    let offset = c.implicit.dot(v);
                    for (i, &row) in rows.iter().enumerate() {
                        if root[i] == 0. {
                            u[i] = 0.;
                            continue;
                        }
                        let dot = x.row(row).map(|(j, a)| c.stored(j, a) * v[j]).sum::<f64>();
                        u[i] = scale * u[i] + root[i] * (dot - offset);
                    }
                    // Append sqrt(alpha) I implicitly. This also keeps the
                    // LSQR stopping test valid for the penalized system.
                    if damp != 0. {
                        for j in 0..p {
                            u[n + j] = scale * u[n + j] + damp * v[j];
                        }
                    }
                };
                let transpose = |u: &Vector, v: &mut Vector, scale: f64| {
                    *v *= scale;
                    let mut sum = 0.;
                    for (i, &row) in rows.iter().enumerate() {
                        if root[i] == 0. {
                            continue;
                        }
                        let factor = root[i] * u[i];
                        sum += factor;
                        for (j, a) in x.row(row) {
                            v[j] += factor * c.stored(j, a);
                        }
                    }
                    v.scaled_add(-sum, &c.implicit);
                    if damp != 0. {
                        for j in 0..p {
                            v[j] += damp * u[n + j];
                        }
                    }
                };
                let mut coef = Matrix::zeros((k, p));
                let len = if damp == 0. { n } else { n + p };
                let limit = max_iter.unwrap_or(4 * p.min(len) + 8);
                for (j, mut row) in coef.rows_mut().into_iter().enumerate() {
                    let target =
                        Vector::from_shape_fn(len, |i| if i < n { centered(i, j) } else { 0. });
                    let (solution, report) = lsqr(p, target, tol, limit, apply, transpose)?;
                    row.assign(&solution);
                    if max_iter.is_some() {
                        reports.push(report);
                    }
                }
                coef
            }
        };
        Ok((c.model(coef)?, reports))
    }
}

fn lsqr_norm(v: &Vector) -> Result<f64> {
    let square = v.dot(v);
    // A finite nonzero norm may have an underflowing or overflowing square.
    let norm = if square.is_normal() {
        square.sqrt()
    } else {
        v.iter().copied().fold(0., f64::hypot)
    };
    if !norm.is_finite() {
        return Err("LSQR norm overflow; rescale data");
    }
    Ok(norm)
}

fn normalize(v: &mut Vector) -> Result<f64> {
    let norm = lsqr_norm(v)?;
    if norm > 0. {
        *v /= norm;
    }
    Ok(norm)
}

// Golub-Kahan bidiagonalization followed by a rotation that eliminates
// the new subdiagonal. Work vectors have lengths n or p, never n*p.
pub(super) fn lsqr(
    p: usize,
    mut u: Vector,
    tol: f64,
    max_iter: usize,
    apply: impl Fn(&Vector, &mut Vector, f64),
    transpose: impl Fn(&Vector, &mut Vector, f64),
) -> Result<(Vector, LsqrDiagnostics)> {
    let mut x = Vector::zeros(p);
    let b = normalize(&mut u)?;
    let mut report = LsqrDiagnostics {
        n_iter: 0,
        stop_reason: SolverStop::Converged,
        residual_norm: b,
        normal_residual_norm: 0.,
    };
    if b == 0. {
        return Ok((x, report));
    }
    let mut v = Vector::zeros(p);
    transpose(&u, &mut v, 0.);
    let mut alpha = normalize(&mut v)?;
    if alpha == 0. {
        return Ok((x, report));
    }
    report.stop_reason = SolverStop::IterationLimit;
    report.normal_residual_norm = alpha * b;
    let mut d = v.clone();
    let (mut diagonal, mut residual) = (alpha, b);
    let mut norm = 0.0_f64;
    for iteration in 1..=max_iter {
        apply(&v, &mut u, -alpha);
        let beta = normalize(&mut u)?;
        norm = norm.hypot(alpha).hypot(beta);
        transpose(&u, &mut v, -beta);
        alpha = normalize(&mut v)?;
        let rho = diagonal.hypot(beta);
        if rho == 0. {
            report.stop_reason = SolverStop::Stalled;
            break;
        }
        let (c, s) = (diagonal / rho, beta / rho);
        let phi = c * residual;
        diagonal = -c * alpha;
        residual *= s;
        x.scaled_add(phi / rho, &d);
        d *= -s * alpha / rho;
        d += &v;
        report.n_iter = iteration;
        report.residual_norm = residual;
        report.normal_residual_norm = alpha * (s * phi).abs();
        // Compatible systems stop on residual norm. For inconsistent
        // systems stop when the residual is orthogonal to the design.
        if residual <= tol * (b + norm * lsqr_norm(&x)?)
            || report.normal_residual_norm <= tol * norm * residual
        {
            report.stop_reason = SolverStop::Converged;
            break;
        }
    }
    Ok((x, report))
}

#[test]
fn sparse_workspace_limits_include_damping_and_all_responses() -> Result<()> {
    use crate::csr::CsrMatrix;
    let limit = isize::MAX as usize / size_of::<f64>();
    // Check the boundary without allocating the solver's work arrays.
    for k in [1, 2, 3] {
        let y = Matrix::zeros((4, k));
        let last = (limit / k).min(limit - 4);
        for p in [last, last + 1, usize::MAX] {
            let x = CsrMatrix::new((4, p), vec![0; 5], vec![], vec![])?;
            let data = RegressionData::new((&x).into(), y.view(), None);
            assert_eq!(data.is_ok(), p == last, "width {p}, responses {k}");
        }
    }
    Ok(())
}
