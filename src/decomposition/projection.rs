use crate::{Axis, Matrix, Result, Vector, check, csr::Features};
use nalgebra::{DMatrix, DMatrixView, linalg::givens::GivensRotation};
use std::cmp::Ordering;
use std::sync::OnceLock;

#[cfg(feature = "serde")]
mod checkpoint;
mod incremental;
mod sparse;
mod truncated;
pub use incremental::{IncrementalPCA, StreamingPCA};
pub use truncated::TruncatedSVD;

/// Centered principal component analysis. Dense fitting uses a full SVD.
/// CSR fitting applies the centered operator implicitly and computes only
/// the leading axes. Its count must be strictly below both dimensions;
/// `auto()` keeps one fewer than the smaller dimension on sparse input.
///
/// ```
/// use sklearn_rust::{array, decomposition::PCA};
/// let x = array![[1., 2.], [2., 4.], [3., 6.]];
/// let fit = PCA::new(1).fit_matrix(&x)?;
/// let z = fit.transform(&x)?;
/// assert!((fit.inverse_transform(&z)? - x).mapv(f64::abs).sum() < 1e-10);
/// # Ok::<_, sklearn_rust::Error>(())
/// ```
#[derive(Clone, Copy, Default)]
pub struct PCA {
    rank: Rank,
    whiten: bool,
    seed: u32,
}

#[derive(Clone, Copy, Default)]
enum Rank {
    #[default]
    All,
    Count(usize),
    Fraction(f64),
}

/// A fitted orthogonal projection. Rows of `components()` are unit axes.
#[derive(Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct Projection {
    #[cfg_attr(feature = "serde", serde(with = "crate::matrix_state::layout"))]
    components: Matrix,
    mean: Vector,
    singular_values: Vector,
    explained_variance: Vector,
    #[cfg_attr(feature = "serde", serde(serialize_with = "crate::nullable::write"))]
    explained_variance_ratio: Vector,
    noise_variance: f64,
    whiten: bool,
    // Uncentered SVD needs no shift. Dense-only callers never construct
    // the sparse centering plan. An incremental refit replaces this state.
    #[cfg_attr(feature = "serde", serde(serialize_with = "checkpoint::centered"))]
    centering: Option<OnceLock<sparse::Centering>>,
}

// Request right vectors only. No covariance matrix or squared condition number.
pub(crate) fn decompose(mut a: DMatrix<f64>) -> Result<(Vector, DMatrix<f64>)> {
    if a.iter().any(|v| !v.is_finite()) {
        return Err("non-finite SVD input; rescale features");
    }
    // Scale before the Householder steps, which take squared norms.
    let scale = a.amax();
    if scale > 0. {
        a.unscale_mut(scale);
    }
    // Work on a square core of the smaller dimension. For tall A = QR
    // the right vectors are those of R. For wide A = RᵀQᵀ we must also
    // map the right vectors of Rᵀ back through the thin Q.
    let (core, basis) = match a.nrows().cmp(&a.ncols()) {
        Ordering::Greater => (a.qr().unpack_r(), None),
        Ordering::Equal => (a, None),
        Ordering::Less => {
            let transpose = a.transpose();
            drop(a);
            let (q, mut r) = transpose.qr().unpack();
            r.transpose_mut();
            (r, Some(q))
        }
    };
    let (mut s, mut vt) = square_svd(core)?;
    s *= scale;
    if let Some(q) = basis {
        // View the column-major thin Q as Qᵀ without a second wide allocation.
        let qt =
            DMatrixView::from_slice_with_strides(q.as_slice(), q.ncols(), q.nrows(), q.nrows(), 1);
        vt *= qt;
    }
    if s.iter().chain(vt.iter()).any(|v| !v.is_finite()) {
        return Err("SVD overflow; rescale features");
    }
    Ok((s, vt))
}

// Bidiagonal SVD can mix a nearly null direction into a leading one,
// even when V itself is orthogonal. Check the columns of Z = AV and
// repair nonorthogonal pairs by one-sided Jacobi rotations of both Z
// and V. Usually the first sweep needs no rotations.
fn square_svd(a: DMatrix<f64>) -> Result<(Vector, DMatrix<f64>)> {
    let n = a.ncols();
    let svd = a
        .clone()
        .try_svd(false, true, 5. * f64::EPSILON, 10_000)
        .ok_or("SVD failed to converge")?;
    let mut v = svd.v_t.ok_or("missing right singular vectors")?;
    v.transpose_mut();
    let mut z = a * &v;
    let mut norms = Vector::from_iter(z.column_iter().map(|c| c.norm()));
    // Ignore projections at the roundoff scale of the largest column,
    // including noise in the numerical null space.
    let tol = 8. * f64::EPSILON * (n as f64).sqrt() * norms.iter().copied().fold(0., f64::max);
    for _ in 0..32 {
        let mut changed = false;
        for j in 1..n {
            for i in 0..j {
                let dot = z.column(i).dot(&z.column(j));
                if dot.abs() <= tol * norms[i].max(norms[j]) {
                    continue;
                }
                // Choose the smaller rotation (|tan| <= 1) without subtracting
                // nearly equal roots of the Jacobi quadratic.
                let t = (norms[j].powi(2) - norms[i].powi(2)) / (2. * dot);
                let tan = t.signum() / (t.abs() + t.hypot(1.));
                let (rotation, _) = GivensRotation::new(1., -tan);
                for m in [&mut z, &mut v] {
                    rotation.rotate_rows(&mut m.fixed_columns_with_step_mut::<2>(i, j - i - 1));
                }
                norms[i] = z.column(i).norm();
                norms[j] = z.column(j).norm();
                changed = true;
            }
        }
        if !changed {
            let mut order: Vec<_> = (0..n).collect();
            order.sort_by(|&i, &j| norms[j].total_cmp(&norms[i]));
            let s = Vector::from_iter(order.iter().map(|&i| norms[i]));
            let vt = DMatrix::from_fn(n, n, |i, j| v[(j, order[i])]);
            return Ok((s, vt));
        }
    }
    Err("SVD refinement failed to converge")
}

fn axes(vt: &DMatrix<f64>, k: usize) -> Matrix {
    let mut axes = Matrix::from_shape_fn((k, vt.ncols()), |(i, j)| vt[(i, j)]);
    orient(&mut axes);
    axes
}

fn orient(axes: &mut Matrix) {
    // Resolve sign ambiguity by making the first largest-magnitude loading positive.
    for mut row in axes.rows_mut() {
        let pivot = row
            .iter()
            .copied()
            .fold(0_f64, |a, b| if b.abs() > a.abs() { b } else { a });
        if pivot < 0. {
            row *= -1.;
        }
    }
}

impl PCA {
    pub fn new(n_components: usize) -> Self {
        Self {
            rank: Rank::Count(n_components),
            ..Self::default()
        }
    }
    pub fn auto() -> Self {
        Self::default()
    }
    /// Keep the fewest components whose cumulative ratio exceeds `fraction`.
    pub fn with_variance_ratio(fraction: f64) -> Self {
        Self {
            rank: Rank::Fraction(fraction),
            ..Self::default()
        }
    }
    pub fn with_whiten(mut self, whiten: bool) -> Self {
        self.whiten = whiten;
        self
    }

    /// Seed the initial subspace in the iterative CSR solver.
    pub fn with_seed(mut self, seed: u32) -> Self {
        self.seed = seed;
        self
    }

    /// Accept a unit target for compatibility with the full catalog's unsupervised interface.
    pub fn fit<'a>(&self, x: impl Into<Features<'a>>, _: &()) -> Result<Projection> {
        self.fit_matrix(x)
    }

    pub fn fit_matrix<'a>(&self, x: impl Into<Features<'a>>) -> Result<Projection> {
        let x = match x.into() {
            Features::Dense(x) => x,
            Features::Sparse(x) => return self.fit_sparse(x),
        };
        let (n, p) = x.dim();
        check(x, p)?;
        if n < 2 {
            return Err("PCA needs at least two samples");
        }
        let limit = n.min(p);
        match self.rank {
            Rank::Count(k) if k == 0 || k > limit => {
                return Err("invalid principal component count");
            }
            Rank::Fraction(q) if !(q > 0. && q < 1.) => {
                return Err("variance fraction must be between zero and one");
            }
            _ => {}
        }
        let mean = x.mean_axis(Axis(0)).unwrap();
        let a = DMatrix::from_fn(n, p, |i, j| x[[i, j]] - mean[j]);
        self.fit_centered(a, mean, n, None)
    }

    // With a truncated history the available singular values omit residual
    // variance. In that case use the exact total from the streaming moments.
    fn fit_centered(
        &self,
        a: DMatrix<f64>,
        mean: Vector,
        n: usize,
        total_variance: Option<f64>,
    ) -> Result<Projection> {
        let (s, vt) = decompose(a)?;
        let limit = s.len();
        let variance = s.mapv(|v| (v / ((n - 1) as f64).sqrt()).powi(2));
        let total = total_variance.unwrap_or_else(|| variance.sum());
        if !total.is_finite() || variance.iter().any(|v| !v.is_finite()) {
            return Err("variance overflow; rescale features");
        }
        let k = match self.rank {
            Rank::Count(k) => k,
            Rank::All => limit,
            Rank::Fraction(q) => {
                if total == 0. {
                    return Err("cannot select a variance fraction on constant data");
                }
                let mut sum = 0.;
                variance
                    .iter()
                    .position(|v| {
                        sum += v;
                        sum > q * total
                    })
                    .map_or(limit, |i| i + 1)
            }
        };
        let noise_variance = if k < limit {
            variance.iter().skip(k).sum::<f64>() / (limit - k) as f64
        } else {
            0.
        };
        let explained_variance = Vector::from_iter(variance.iter().take(k).copied());
        Ok(Projection {
            components: axes(&vt, k),
            mean,
            singular_values: Vector::from_iter(s.iter().take(k).copied()),
            explained_variance_ratio: &explained_variance / total,
            explained_variance,
            noise_variance,
            whiten: self.whiten,
            centering: Some(OnceLock::new()),
        })
    }
}

impl Projection {
    pub fn components(&self) -> &Matrix {
        &self.components
    }
    pub fn mean(&self) -> &Vector {
        &self.mean
    }
    pub fn singular_values(&self) -> &Vector {
        &self.singular_values
    }
    pub fn explained_variance(&self) -> &Vector {
        &self.explained_variance
    }
    /// Undefined (NaN) for a training set with zero total variance.
    pub fn explained_variance_ratio(&self) -> &Vector {
        &self.explained_variance_ratio
    }
    pub fn noise_variance(&self) -> f64 {
        self.noise_variance
    }

    /// Apply the projection to dense or compressed rows. Sparse centering
    /// handles large offsets before projection without expanding input rows.
    pub fn transform<'a>(&self, x: impl Into<Features<'a>>) -> Result<Matrix> {
        self.transform_with_whitening(x, self.whiten)
    }

    /// Choose the scale at readout time, without changing the learned basis.
    pub fn transform_with_whitening<'a>(
        &self,
        x: impl Into<Features<'a>>,
        whiten: bool,
    ) -> Result<Matrix> {
        let x = x.into();
        if x.shape().1 != self.components.ncols() {
            return Err("feature count mismatch");
        }
        let mut z = match x {
            Features::Dense(x) => {
                check(x, self.components.ncols())?;
                if self.centering.is_some() {
                    (x - &self.mean).dot(&self.components.t())
                } else {
                    x.dot(&self.components.t())
                }
            }
            Features::Sparse(x) => sparse::project(self, x),
        };
        if whiten {
            z /= &self.explained_variance.mapv(|v| v.sqrt().max(f64::EPSILON));
        }
        check(&z, self.components.nrows())?;
        Ok(z)
    }
    pub fn inverse_transform(&self, z: &Matrix) -> Result<Matrix> {
        self.inverse_with_whitening(z, self.whiten)
    }

    /// Reconstruct scores produced by [`Self::transform_with_whitening`].
    pub fn inverse_with_whitening(&self, z: &Matrix, whiten: bool) -> Result<Matrix> {
        check(z, self.components.nrows())?;
        let mut x = if whiten {
            (z * &self.explained_variance.mapv(f64::sqrt)).dot(&self.components)
        } else {
            z.dot(&self.components)
        };
        if self.centering.is_some() {
            x += &self.mean;
        }
        check(&x, self.components.ncols())?;
        Ok(x)
    }
}
