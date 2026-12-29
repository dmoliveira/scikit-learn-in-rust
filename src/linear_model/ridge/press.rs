//! Centered products for ridge fits and prediction sum of squares (PRESS).
//! Share an eigensystem across penalties; refit unstable primal deletions.
use super::{MultiLinearModel, RegressionData, RidgeCV, RidgeSelection};
use crate::{
    Matrix, Result, Vector,
    covariance::symmetric_eigen,
    csr::Features,
    linear_model::least_squares::{Centering, Mean},
};
use nalgebra::DMatrix;
use ndarray::{Array3, ArrayView1, ArrayView2, ArrayViewMut2, Zip, linalg::general_mat_mul, s};

#[cfg(target_os = "macos")]
use crate::accelerate;

fn center_rows(
    mut block: ArrayViewMut2<'_, f64>,
    rows: ArrayView2<'_, f64>,
    roots: ArrayView1<'_, f64>,
    mean: &Mean,
    start: usize,
    indices: Option<&[usize]>,
) {
    if indices.is_none()
        && let (Some(dst), Some(src), Some(offset), Some(tail)) = (
            block.as_slice_mut(),
            rows.as_slice(),
            mean.high.as_slice(),
            mean.low.as_slice(),
        )
    {
        let width = offset.len();
        let input = src[start * width..].chunks_exact(width);
        for ((out, row), &root) in dst.chunks_exact_mut(width).zip(input).zip(roots) {
            if root == 0. {
                out.fill(0.);
            } else {
                for (((v, &x), &m), &t) in out.iter_mut().zip(row).zip(offset).zip(tail) {
                    *v = root * ((x - m) - t);
                }
            }
        }
        return;
    }
    for (i, (mut dst, &root)) in block.rows_mut().into_iter().zip(roots).enumerate() {
        if root == 0. {
            // Even a finite, ignored observation can overflow on subtraction.
            dst.fill(0.);
        } else {
            let src = rows.row(indices.map_or(start + i, |ids| ids[start + i]));
            Zip::from(dst)
                .and(src)
                .and(&mean.high)
                .and(&mean.low)
                .for_each(|v, &x, &m, &t| *v = root * ((x - m) - t));
        }
    }
}

fn responses(data: &RegressionData<'_>, c: &Centering) -> Matrix {
    let mut b = Matrix::zeros(data.y.dim());
    center_rows(b.view_mut(), data.y, c.root.view(), &c.my, 0, None);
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
    if alpha <= 0. {
        return None;
    }
    TallRidge::new(data, intercept, None)?.solve(alpha)
}

/// Training products belong to one fold. Only the diagonal shift and
/// factorization depend on the penalty. Never subtract a held-out Gram
/// matrix from a full-data product: that leaks rounding and can cancel.
pub(super) struct TallRidge {
    center: Centering,
    gram: Matrix,
    rhs: DMatrix<f64>,
}

impl TallRidge {
    pub(super) fn new(
        data: &RegressionData<'_>,
        intercept: bool,
        rows: Option<&[usize]>,
    ) -> Option<Self> {
        let (n, p) = data.x.shape();
        let count = rows.map_or(n, <[usize]>::len);
        if !matches!(data.x, Features::Dense(_)) || p < 2 || count < 512 || count / p < 4 {
            return None;
        }
        let center = match rows {
            Some(train) => data.center(train, intercept),
            None => data.center_all(intercept),
        }
        .ok()?;
        let (gram, rhs) = products(data, &center, false, true, rows);
        let rhs = DMatrix::from_row_slice(p, rhs.ncols(), rhs.as_slice()?);
        Some(Self { center, gram, rhs })
    }

    pub(super) fn solve(&self, alpha: f64) -> Option<MultiLinearModel> {
        let penalty = alpha / self.center.scale;
        // λmax(AᵀA) ≤ trace(AᵀA); λmin(AᵀA + penalty I) ≥ penalty.
        let trace = self.gram.diag().sum();
        if !penalty.is_normal()
            || !(trace + penalty).is_finite()
            || penalty < f64::EPSILON.sqrt() * trace
        {
            return None;
        }
        let p = self.gram.nrows();
        let mut shifted = DMatrix::from_row_slice(p, p, self.gram.as_slice()?);
        for j in 0..p {
            shifted[(j, j)] += penalty;
        }
        // Cholesky reads only the lower triangle.
        let solution = shifted.cholesky()?.solve(&self.rhs);
        let coef = Matrix::from_shape_fn((p, solution.ncols()), |ij| solution[ij]).reversed_axes();
        self.center.model(coef).ok()
    }
}

// A = diag(root) (X - mx), B = diag(root) (Y - my).
// Tall: return AᵀA and AᵀB. Wide: return AAᵀ and B, avoiding p² storage.
fn products(
    data: &RegressionData<'_>,
    c: &Centering,
    dual: bool,
    for_cholesky: bool,
    rows: Option<&[usize]>,
) -> (Matrix, Matrix) {
    let x = data.x;
    let (n, p) = (c.root.len(), x.shape().1);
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
                        *v = c.mx.weighted(j, x[[i, j]], c.root[i]);
                    }
                } else {
                    let roots = c.root.slice(s![start..start + size]);
                    center_rows(a.view_mut(), x.view(), roots, &c.mx, start, rows);
                    let mut b = targets.slice_mut(s![..size, ..]);
                    center_rows(b.view_mut(), data.y, roots, &c.my, start, rows);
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
            let offsets = Vector::from_shape_fn(n, |i| {
                if c.root[i] == 0. {
                    return 0.;
                }
                a.row(i).map(|(j, v)| v * c.implicit[j]).sum()
            });
            let center = c.implicit.dot(&c.implicit);
            for i in 0..n {
                for j in 0..=i {
                    if c.root[i] == 0. || c.root[j] == 0. {
                        continue;
                    }
                    // Intersect supports. Complete columns have already
                    // contributed their means inside the stored products.
                    let mut right = a.row(j).peekable();
                    let mut dot = 0.;
                    for (k, v) in a.row(i) {
                        while right.next_if(|&(l, _)| l < k).is_some() {}
                        if let Some((_, w)) = right.next_if(|&(l, _)| l == k) {
                            dot += c.stored(k, v) * c.stored(k, w);
                        }
                    }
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
                    let x = c.stored(j, x);
                    rhs.row_mut(j).scaled_add(r * x, &b.row(i));
                    for (l, y) in a.row(i) {
                        gram[[j, l]] += (r * x) * (r * c.stored(l, y));
                    }
                }
            }
            let mass = c.root.dot(&c.root);
            let offset = c.root.dot(&b);
            for (j, &m) in c.implicit.iter().enumerate() {
                gram.row_mut(j).scaled_add(-mass * m, &c.implicit);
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
                        c.mx.delta(j, a)
                    } else {
                        c.stored(j, a)
                    };
                    coef.column_mut(j).scaled_add(r * value, &solution.row(i))
                });
            }
        }
        if matches!(x, Features::Sparse(_)) {
            let offset = c.root.dot(&solution);
            for (mut row, &s) in coef.rows_mut().into_iter().zip(&offset) {
                row.scaled_add(-s, &c.implicit);
            }
        }
        coef
    } else {
        solution.reversed_axes()
    };
    c.model(coef)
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
    let c = data.center_all(opts.fit_intercept)?;
    if opts.fit_intercept && c.root.iter().filter(|&&v| v > 0.).count() < 2 {
        return Err("a deleted fit has zero weight");
    }
    let (gram, rhs) = products(data, &c, dual, false, None);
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
    let mut errors = opts.store_cv_results.then(|| Array3::zeros((n, k, count)));
    let mut scores = deleted(data, opts, &c, &vectors, &z, &inverse, &mut errors)?;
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

fn multiply(left: ArrayView2<'_, f64>, right: ArrayView2<'_, f64>) -> Matrix {
    #[cfg(target_os = "macos")]
    if let Some(product) = accelerate::multiply(left, right) {
        return product;
    }
    left.dot(&right)
}

// Limit amplification of rounding in the fitted response and leverage
// to 10,000 in both primal paths. Even 1-h just above sqrt(eps) can turn
// a small error in a large prediction into a very different deleted loss.
const MIN_RELIABLE_COMPLEMENT: f64 = 1e-4;

// With Q = A V and D[j,a] = 1/(lambda[j] + penalty[a]), the fitted
// responses are Q (D[:,a] * Z) and leverages are (Q * Q) D, plus the
// intercept contribution. Compute all penalties together in row blocks.
// Do not store a second training matrix or the n-by-n hat matrix.
fn blocked(
    data: &RegressionData<'_>,
    opts: &RidgeCV,
    c: &Centering,
    vectors: &Matrix,
    z: &Matrix,
    inverse: &Matrix,
    errors: &mut Option<Array3<f64>>,
) -> Option<Matrix> {
    let Features::Dense(x) = data.x else {
        return None;
    };
    let (n, p) = x.dim();
    let k = z.ncols();
    let count = inverse.nrows();
    let width = count.checked_mul(k)?;
    if n < 512 || n / p < 4 || p < 16 || width > 1024 || p * width > 1 << 20 {
        return None;
    }
    // Keep the ordered computation for poorly conditioned systems.
    // Eigenvalues are descending. Compare the extreme inverse factors
    // within each system, independently of the order of the grid.
    if inverse.rows().into_iter().any(|row| {
        !row[0].is_normal() || !row[p - 1].is_normal() || row[p - 1] * f64::EPSILON.sqrt() > row[0]
    }) {
        return None;
    }
    // Adjacent columns vary the penalty for one response. This also
    // matches the last (contiguous) axis of stored per-row errors.
    let weights = Matrix::from_shape_fn((p, width), |(j, col)| {
        inverse[[col % count, j]] * z[[j, col / count]]
    });
    let mut scores = Matrix::zeros((if opts.alpha_per_target { k } else { 1 }, count));
    let totals = scores.as_slice_mut()?;
    let mut saved = match errors {
        Some(e) => Some(e.as_slice_mut()?),
        None => None,
    };
    let mass = c.root.dot(&c.root);
    let rows = 512.min((1 << 18) / p.max(width));
    let mut block = Matrix::zeros((rows, p));
    for start in (0..n).step_by(rows) {
        let size = rows.min(n - start);
        let roots = c.root.slice(s![start..start + size]);
        let mut a = block.slice_mut(s![..size, ..]);
        center_rows(a.view_mut(), x.view(), roots, &c.mx, start, None);
        let mut q = multiply(a.view(), vectors.view());
        let predictions = multiply(q.view(), weights.view());
        q.mapv_inplace(|v| v * v);
        let mut leverage = multiply(q.view(), inverse.t());
        let fitted = predictions.as_slice()?.chunks_exact(width);
        let diagonals = leverage.as_slice_mut()?.chunks_exact_mut(count);
        for (i, ((row, denom), &root)) in fitted.zip(diagonals).zip(roots).enumerate() {
            if root == 0. {
                continue;
            }
            let y = data.y.row(start + i);
            let base = if opts.fit_intercept {
                1. - root * root / mass
            } else {
                1.
            };
            for h in denom.iter_mut() {
                *h = base - *h;
                // Avoid amplifying differences in the product summation order.
                if !h.is_finite() || *h < MIN_RELIABLE_COMPLEMENT {
                    return None;
                }
            }
            for (t, fit) in row.chunks_exact(count).enumerate() {
                let target = root * c.my.delta(t, y[t]);
                let offset = if opts.alpha_per_target { t * count } else { 0 };
                let sums = &mut totals[offset..offset + count];
                let losses = fit
                    .iter()
                    .zip(denom.iter())
                    .map(|(&f, &d)| c.scale * ((target - f) / d).powi(2));
                if let Some(out) = &mut saved {
                    let first = (start + i) * width + t * count;
                    for ((sum, slot), loss) in sums.iter_mut().zip(&mut out[first..]).zip(losses) {
                        *slot = loss;
                        *sum -= loss;
                    }
                } else {
                    for (sum, loss) in sums.iter_mut().zip(losses) {
                        *sum -= loss;
                    }
                }
            }
        }
    }
    // If rounding could decide the winner, replay in the original order.
    for column in scores.rows() {
        let best = column.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        if column.iter().any(|s| !s.is_finite())
            || column
                .iter()
                .filter(|&&s| best - s <= 1e-11 * best.abs())
                .count()
                > 1
        {
            return None;
        }
    }
    Some(scores.reversed_axes().as_standard_layout().into_owned())
}

fn deleted(
    data: &RegressionData<'_>,
    opts: &RidgeCV,
    c: &Centering,
    vectors: &Matrix,
    z: &Matrix,
    inverse: &Matrix,
    errors: &mut Option<Array3<f64>>,
) -> Result<Matrix> {
    if let Some(scores) = blocked(data, opts, c, vectors, z, inverse, errors) {
        return Ok(scores);
    }
    // Overwrite every nonzero-weight row, including any partial block.
    let (n, p) = data.x.shape();
    let dual = n <= p;
    let dim = n.min(p);
    let k = z.ncols();
    let mass = c.root.dot(&c.root);
    let mut scores = Matrix::zeros((inverse.nrows(), if opts.alpha_per_target { k } else { 1 }));
    let mut q = Vector::zeros(dim);
    let mut residual = Vector::zeros(k);
    let mean = (!dual && matches!(data.x, Features::Sparse(_))).then(|| c.implicit.dot(vectors));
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
                    q.assign(mean.as_ref().unwrap());
                    q *= -r;
                    for (j, x) in x.row(i) {
                        q.scaled_add(r * c.stored(j, x), &vectors.row(j));
                    }
                }
                Features::Dense(x) => {
                    q.fill(0.);
                    for (j, &x) in x.row(i).iter().enumerate() {
                        q.scaled_add(r * c.mx.delta(j, x), &vectors.row(j));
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
                residual -= &c.my.high;
                residual -= &c.my.low;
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
            // Both the residual and 1 - h lose significant digits near
            // unit leverage. Refit without the held-out observation.
            // The dual denominator is an inverse diagonal, not 1 - h.
            if !dual && denom < MIN_RELIABLE_COMPLEMENT {
                let train: Vec<_> = (0..n).filter(|&j| j != i).collect();
                let fit = data.ridge(
                    &train,
                    opts.fit_intercept,
                    super::tolerance(data.x),
                    opts.alphas[a],
                )?;
                residual.assign(&fit.intercept);
                data.x.visit(i, |j, value| {
                    residual.scaled_add(value, &fit.coef.column(j))
                });
                residual -= &data.y.row(i);
                residual *= r;
                denom = 1.;
            }
            if !denom.is_finite() || denom <= 0. {
                return Err("singular ridge deletion; rescale features or increase alpha");
            }
            for (t, &v) in residual.iter().enumerate() {
                let loss = c.scale * (v / denom).powi(2);
                scores[[a, if opts.alpha_per_target { t } else { 0 }]] -= loss;
                if let Some(out) = errors {
                    out[[i, t, a]] = loss;
                }
            }
        }
    }
    Ok(scores)
}
