//! Centered products for ridge fits and prediction sum of squares (PRESS).
//! A single eigensystem supplies all deleted residuals and penalties.
use super::{MultiLinearModel, RegressionData, RidgeCV, RidgeSelection};
use crate::{
    Matrix, Result, Vector, covariance::symmetric_eigen, csr::Features,
    linear_model::least_squares::Centering, metrics::pairwise,
};
use nalgebra::DMatrix;
use ndarray::{Array3, ArrayView1, ArrayView2, ArrayViewMut2, Zip, linalg::general_mat_mul, s};

#[cfg(target_os = "macos")]
use crate::accelerate;

fn center_rows(
    mut block: ArrayViewMut2<'_, f64>,
    rows: ArrayView2<'_, f64>,
    roots: ArrayView1<'_, f64>,
    mean: &Vector,
) {
    for ((mut dst, src), &root) in block.rows_mut().into_iter().zip(rows.rows()).zip(roots) {
        if root == 0. {
            // Even a finite, ignored observation can overflow on subtraction.
            dst.fill(0.);
        } else {
            Zip::from(dst)
                .and(src)
                .and(mean)
                .for_each(|v, &x, &m| *v = root * (x - m));
        }
    }
}

fn responses(data: &RegressionData<'_>, c: &Centering) -> Matrix {
    let mut b = Matrix::zeros(data.y.dim());
    center_rows(b.view_mut(), data.y, c.root.view(), &c.my);
    b
}

// A tall design needs only p² centered products, not the n × p left
// singular vectors. Use one Cholesky factor for all responses when
// the penalty bounds the condition number; otherwise keep the SVD path.
pub(super) fn tall_ridge(
    data: &RegressionData<'_>,
    intercept: bool,
    alpha: f64,
) -> Option<MultiLinearModel> {
    let (n, p) = data.x.shape();
    if !matches!(data.x, Features::Dense(_)) || p < 2 || n < 512 || n / p < 4 || alpha <= 0. {
        return None;
    }
    let c = data.center(&(0..n).collect::<Vec<_>>(), intercept).ok()?;
    let penalty = alpha / c.scale;
    if !penalty.is_normal() {
        return None;
    }
    let (mut gram, rhs) = products(data, &c, false, true);
    // λmax(AᵀA) ≤ trace(AᵀA); λmin(AᵀA + penalty I) ≥ penalty.
    let trace = gram.diag().sum();
    if !(trace + penalty).is_finite() || penalty < f64::EPSILON.sqrt() * trace {
        return None;
    }
    gram.diag_mut().mapv_inplace(|v| v + penalty);
    // Cholesky reads only the lower triangle.
    let factor = DMatrix::from_row_slice(p, p, gram.as_slice()?).cholesky()?;
    let solution = factor.solve(&DMatrix::from_row_slice(p, rhs.ncols(), rhs.as_slice()?));
    let solution = Matrix::from_shape_fn(rhs.dim(), |ij| solution[ij]);
    coefficients(data.x, &c, solution, false).ok()
}

// A = diag(root) (X - mx), B = diag(root) (Y - my).
// Tall: return AᵀA and AᵀB. Wide: return AAᵀ and B, avoiding p² storage.
fn products(
    data: &RegressionData<'_>,
    c: &Centering,
    dual: bool,
    for_cholesky: bool,
) -> (Matrix, Matrix) {
    let x = data.x;
    let (n, p) = x.shape();
    let dim = n.min(p);
    let mut gram = Matrix::zeros((dim, dim));
    let mut rhs = Matrix::zeros((if dual { 0 } else { p }, data.y.ncols()));
    match x {
        Features::Dense(x) => {
            // Accumulate rows of A (or columns in the dual) in bounded
            // blocks. Center before multiplying, even for large offsets.
            let len = n.max(p);
            let lower_only = for_cholesky && !dual && dim >= 32 && cfg!(target_os = "macos");
            let block_rows = if lower_only { 128 } else { 256 };
            let mut block = Matrix::zeros((len.min(block_rows), dim));
            // A tall fit needs AᵀB, not all n × targets centered responses.
            let mut targets = Matrix::zeros((if dual { 0 } else { block.nrows() }, data.y.ncols()));
            for start in (0..len).step_by(block_rows) {
                let size = (len - start).min(block_rows);
                let mut a = block.slice_mut(s![..size, ..]);
                if dual {
                    for ((j, i), v) in a.indexed_iter_mut() {
                        let j = start + j;
                        *v = if c.root[i] == 0. {
                            0.
                        } else {
                            c.root[i] * (x[[i, j]] - c.mx[j])
                        };
                    }
                } else {
                    let roots = c.root.slice(s![start..start + size]);
                    center_rows(
                        a.view_mut(),
                        x.slice(s![start..start + size, ..]),
                        roots,
                        &c.mx,
                    );
                    let mut b = targets.slice_mut(s![..size, ..]);
                    center_rows(
                        b.view_mut(),
                        data.y.slice(s![start..start + size, ..]),
                        roots,
                        &c.my,
                    );
                    #[cfg(target_os = "macos")]
                    let accelerated = lower_only
                        && b.ncols() >= 8
                        && accelerate::add_cross(a.view(), b.view(), &mut rhs);
                    #[cfg(not(target_os = "macos"))]
                    let accelerated = false;
                    if !accelerated {
                        general_mat_mul(1., &a.t(), &b, 1., &mut rhs);
                    }
                }
                #[cfg(target_os = "macos")]
                let accelerated = lower_only && accelerate::add_gram(a.view(), &mut gram);
                #[cfg(not(target_os = "macos"))]
                let accelerated = false;
                if !accelerated {
                    general_mat_mul(1., &a.t(), &a, 1., &mut gram);
                }
            }
        }
        Features::Sparse(a) if dual => {
            let offsets = Vector::from_shape_fn(n, |i| a.row(i).map(|(j, v)| v * c.mx[j]).sum());
            let center = c.mx.dot(&c.mx);
            for i in 0..n {
                for j in 0..=i {
                    if c.root[i] == 0. || c.root[j] == 0. {
                        continue;
                    }
                    let dot = pairwise::sum(x, i, x, j, |v, w| v * w);
                    let value = c.root[i] * c.root[j] * (dot - offsets[i] - offsets[j] + center);
                    gram[[i, j]] = value;
                    gram[[j, i]] = value;
                }
            }
        }
        Features::Sparse(a) => {
            let b = responses(data, c);
            for (i, &r) in c.root.iter().enumerate() {
                if r == 0. {
                    continue;
                }
                for (j, x) in a.row(i) {
                    rhs.row_mut(j).scaled_add(r * x, &b.row(i));
                    for (l, y) in a.row(i) {
                        gram[[j, l]] += (r * x) * (r * y);
                    }
                }
            }
            let mass = c.root.dot(&c.root);
            let offset = c.root.dot(&b);
            for (j, &m) in c.mx.iter().enumerate() {
                gram.row_mut(j).scaled_add(-mass * m, &c.mx);
                rhs.row_mut(j).scaled_add(-m, &offset);
            }
        }
    }
    (gram, if dual { responses(data, c) } else { rhs })
}

// Map a primal solution directly, or apply Aᵀ to a dual solution. Never
// expand a sparse row to a dense training matrix.
fn coefficients(
    x: Features<'_>,
    c: &Centering,
    solution: Matrix,
    dual: bool,
) -> Result<MultiLinearModel> {
    let coef = if dual {
        let mut coef = Matrix::zeros((solution.ncols(), x.shape().1));
        for (i, &r) in c.root.iter().enumerate() {
            if r != 0. {
                x.visit(i, |j, a| {
                    let value = if matches!(x, Features::Dense(_)) {
                        a - c.mx[j]
                    } else {
                        a
                    };
                    coef.column_mut(j).scaled_add(r * value, &solution.row(i))
                });
            }
        }
        if matches!(x, Features::Sparse(_)) {
            let offset = c.root.dot(&solution);
            for (mut row, &s) in coef.rows_mut().into_iter().zip(&offset) {
                row.scaled_add(-s, &c.mx);
            }
        }
        coef
    } else {
        solution.reversed_axes()
    };
    let intercept = &c.my - &coef.dot(&c.mx);
    if coef.iter().chain(&intercept).any(|v| !v.is_finite()) {
        return Err("ridge coefficients overflow; rescale data");
    }
    Ok(MultiLinearModel { coef, intercept })
}

pub(super) fn fit(
    data: &RegressionData<'_>,
    opts: &RidgeCV,
    refit: Option<super::SignedColumn>,
) -> Result<RidgeSelection<MultiLinearModel>> {
    let (n, p) = data.x.shape();
    let k = data.y.ncols();
    let dual = n <= p;
    let dim = n.min(p);
    if dim > 8192 {
        return Err("exact leave-one-out needs a dense spectrum; set cv to a fold count");
    }
    let c = data.center(&(0..n).collect::<Vec<_>>(), opts.fit_intercept)?;
    if opts.fit_intercept && c.root.iter().filter(|&&v| v > 0.).count() < 2 {
        return Err("a deleted fit has zero weight");
    }
    let (gram, rhs) = products(data, &c, dual, false);
    let (mut values, mut vectors) = symmetric_eigen(&gram)?;
    drop(gram);
    values.mapv_inplace(|v| v.max(0.));
    let mass = c.root.dot(&c.root);
    if dual && opts.fit_intercept {
        // Project the unpenalized constant out of the inverse itself.
        // This keeps its diagonal accurate even for nearly unit leverage.
        let offset = c.root.dot(&vectors) / mass;
        for (mut row, &r) in vectors.rows_mut().into_iter().zip(&c.root) {
            row.scaled_add(-r, &offset);
        }
    }
    let mut z = vectors.t().dot(&rhs);
    let count = opts.alphas.len();
    let inverse = Matrix::from_shape_fn((count, dim), |(a, j)| {
        1. / (values[j] + opts.alphas[a] / c.scale)
    });
    let mut scores = Matrix::zeros((count, if opts.alpha_per_target { k } else { 1 }));
    let mut errors = opts.store_cv_results.then(|| Array3::zeros((n, k, count)));
    let mut q = Vector::zeros(dim);
    let mut residual = Vector::zeros(k);
    let mean = if dual {
        Vector::zeros(dim)
    } else {
        c.mx.dot(&vectors)
    };
    for (i, &r) in c.root.iter().enumerate() {
        if r == 0. {
            continue;
        }
        // q is either one row of the projected sample eigenvectors, or
        // one row of A V. Reuse it for every penalty.
        if dual {
            q.assign(&vectors.row(i));
        } else {
            match data.x {
                Features::Sparse(x) => {
                    q.assign(&mean);
                    q *= -r;
                    for (j, x) in x.row(i) {
                        q.scaled_add(r * x, &vectors.row(j));
                    }
                }
                Features::Dense(x) => {
                    q.fill(0.);
                    for (j, &x) in x.row(i).iter().enumerate() {
                        q.scaled_add(r * (x - c.mx[j]), &vectors.row(j));
                    }
                }
            }
        }
        for (a, inv) in inverse.rows().into_iter().enumerate() {
            // Primal: residual/(1-h_ii). Dual: (C B)_i/C_ii for
            // C = (I-H)/lambda; the common scale cancels.
            let mut denom = if dual {
                residual.fill(0.);
                0.
            } else {
                residual.assign(&data.y.row(i));
                residual -= &c.my;
                residual *= r;
                if opts.fit_intercept {
                    1. - r * r / mass
                } else {
                    1.
                }
            };
            for j in 0..dim {
                let f = if dual { q[j] * inv[j] } else { -q[j] * inv[j] };
                denom += q[j] * f;
                residual.scaled_add(f, &z.row(j));
            }
            if !denom.is_finite() || denom <= 0. {
                return Err("singular ridge deletion; rescale features or increase alpha");
            }
            for (t, &v) in residual.iter().enumerate() {
                let loss = c.scale * (v / denom).powi(2);
                scores[[a, if opts.alpha_per_target { t } else { 0 }]] -= loss;
                if let Some(out) = &mut errors {
                    out[[i, t, a]] = loss;
                }
            }
        }
    }
    scores /= if opts.alpha_per_target {
        n as f64
    } else {
        (n * k) as f64
    };
    opts.finish(scores, errors, |alpha| {
        if let Some(fit) = refit.and_then(|c| c.solve(alpha[0])) {
            return Ok(fit);
        }
        for ((j, t), v) in z.indexed_iter_mut() {
            *v /= values[j] + alpha[t % alpha.len()] / c.scale;
        }
        coefficients(data.x, &c, vectors.dot(&z), dual)
    })
}
