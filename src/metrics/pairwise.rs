//! Kernels on pairs of dense or CSR rows. Projecting onto coefficients
//! computes the cross-kernel in blocks rather than a test-by-training matrix.
use crate::{
    Axis, Matrix, Result, Vector, array_all, check,
    csr::{CsrMatrix, Features},
};
use ndarray::linalg::general_mat_mul;
use rayon::prelude::*;

mod assignment;
pub use assignment::{AssignmentGoal, linear_sum_assignment};
mod cosine;
mod distance;
pub(crate) use cosine::cosine_distance;
pub(crate) use distance::{euclidean_distance, minkowski_distance};

/// Euclidean distances over jointly observed entries, scaled by the square
/// root of (total columns / shared columns). A pair sharing no data gives NaN.
pub fn nan_euclidean_distances(x: &Matrix, y: &Matrix) -> Result<Matrix> {
    if x.is_empty()
        || y.is_empty()
        || x.ncols() != y.ncols()
        || x.iter().chain(y).any(|v| v.is_infinite())
    {
        return Err("expected matching nonempty features with finite values or NaN");
    }
    let mut out = Matrix::zeros((x.nrows(), y.nrows()));
    out.axis_iter_mut(Axis(0))
        .into_par_iter()
        .enumerate()
        .try_for_each(|(i, mut row)| {
            for (v, b) in row.iter_mut().zip(y.rows()) {
                *v = observed_distance(x.row(i), b, f64::is_nan)?.unwrap_or(f64::NAN);
            }
            Ok(())
        })?;
    Ok(out)
}

pub(crate) fn observed_distance(
    a: ndarray::ArrayView1<'_, f64>,
    b: ndarray::ArrayView1<'_, f64>,
    missing: impl Fn(f64) -> bool,
) -> Result<Option<f64>> {
    let deltas = a
        .iter()
        .zip(&b)
        .filter_map(|(&u, &v)| (!missing(u) && !missing(v)).then_some(u - v));
    let (mut shared, mut sum, mut nonzero) = (0usize, 0., false);
    for d in deltas.clone() {
        shared += 1;
        sum += d * d;
        nonzero |= d != 0.;
    }
    if shared == 0 {
        return Ok(None);
    }
    let norm = if sum.is_normal() || !nonzero {
        sum.sqrt()
    } else {
        deltas.fold(0., f64::hypot)
    };
    let distance = norm * (a.len() as f64 / shared as f64).sqrt();
    if !distance.is_finite() {
        return Err("distance overflow; rescale observed features");
    }
    Ok(Some(distance))
}

#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Kernel {
    Linear,
    /// Normalized dot product, with zero similarity for a zero row.
    /// Extreme finite rows are rescaled before taking products.
    Cosine,
    Rbf(f64),
    Laplacian(f64),
    Polynomial {
        gamma: f64,
        degree: u32,
        coef0: f64,
    },
    Sigmoid {
        gamma: f64,
        coef0: f64,
    },
    AdditiveChi2,
    Chi2(f64),
    Precomputed,
}

#[derive(Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub(crate) enum Basis {
    Dense(#[cfg_attr(feature = "serde", serde(with = "crate::matrix_state::layout"))] Matrix),
    Sparse(CsrMatrix),
    Precomputed(usize),
}

impl Basis {
    /// Validate a saved basis before projection can treat it as trusted.
    #[cfg(feature = "serde")]
    pub(crate) fn checked_shape(&self, kernel: Kernel) -> Result<(usize, usize)> {
        match (kernel, self) {
            (Kernel::Precomputed, Self::Precomputed(n)) if *n > 0 => Ok((*n, *n)),
            (Kernel::Precomputed, _) | (_, Self::Precomputed(_)) => {
                Err("kernel and training basis disagree")
            }
            _ => {
                let x = self.view().unwrap();
                kernel.validate(x)?;
                Ok(x.shape())
            }
        }
    }

    pub(crate) fn training(kernel: Kernel, x: Features<'_>) -> Result<Self> {
        if kernel == Kernel::Precomputed {
            Ok(Self::Precomputed(x.shape().0))
        } else {
            Self::select(x, None)
        }
    }
    pub(crate) fn select(x: Features<'_>, ids: Option<&[usize]>) -> Result<Self> {
        match (x, ids) {
            (Features::Dense(a), None) => Ok(Self::Dense(a.clone())),
            (Features::Sparse(a), None) => Ok(Self::Sparse(a.clone())),
            (Features::Dense(a), Some(ids)) => Ok(Self::Dense(a.select(Axis(0), ids))),
            (Features::Sparse(a), Some(ids)) => {
                let (mut offsets, mut indices, mut data) = (vec![0], Vec::new(), Vec::new());
                for &i in ids {
                    for (j, v) in a.row(i) {
                        indices.push(j);
                        data.push(v);
                    }
                    offsets.push(indices.len());
                }
                Ok(Self::Sparse(CsrMatrix::new(
                    (ids.len(), a.shape().1),
                    offsets,
                    indices,
                    data,
                )?))
            }
        }
    }
    pub(crate) fn view(&self) -> Option<Features<'_>> {
        match self {
            Self::Dense(x) => Some(x.into()),
            Self::Sparse(x) => Some(x.into()),
            Self::Precomputed(_) => None,
        }
    }
}

fn dense(x: Features<'_>) -> Matrix {
    match x {
        Features::Dense(a) => a.clone(),
        Features::Sparse(a) => a.to_dense(),
    }
}

// All supported coordinate functions are zero at (0,0).
// A merged CSR walk visits just the union of the two rows' supports.
pub(crate) fn sum(
    x: Features<'_>,
    i: usize,
    y: Features<'_>,
    j: usize,
    term: impl Fn(f64, f64) -> f64,
) -> f64 {
    match (x, y) {
        (Features::Dense(a), Features::Dense(b)) => a
            .row(i)
            .iter()
            .zip(b.row(j))
            .map(|(&u, &v)| term(u, v))
            .sum(),
        (Features::Sparse(a), Features::Sparse(b)) => {
            let mut row = b.row(j).peekable();
            let mut total = 0.;
            for (k, u) in a.row(i) {
                while row.peek().is_some_and(|&(l, _)| l < k) {
                    total += term(0., row.next().unwrap().1);
                }
                let v = row.next_if(|&(l, _)| l == k).map_or(0., |(_, v)| v);
                total += term(u, v);
            }
            // Keep adding in column order. Grouping the tail into a
            // subtotal can make K(i,j) and K(j,i) round differently.
            row.fold(total, |sum, (_, v)| sum + term(0., v))
        }
        _ => {
            let (a, b, swapped) = match (x, y) {
                (Features::Sparse(a), Features::Dense(b)) => (a.row(i), b.row(j), false),
                (Features::Dense(a), Features::Sparse(b)) => (b.row(j), a.row(i), true),
                _ => unreachable!(),
            };
            let mut row = a.peekable();
            b.iter()
                .enumerate()
                .map(|(k, &v)| {
                    let u = row.next_if(|&(l, _)| l == k).map_or(0., |(_, u)| u);
                    if swapped { term(v, u) } else { term(u, v) }
                })
                .sum()
        }
    }
}

pub(crate) fn squared_distance(x: Features<'_>, i: usize, y: Features<'_>, j: usize) -> f64 {
    sum(x, i, y, j, |a, b| (a - b).powi(2))
}

/// Inverse feature count times inverse population variance of validated
/// training entries. Shift before summation so equal decimals give exactly
/// zero variance. Use zero as the origin when CSR omits any coordinates.
pub(crate) fn rbf_scale(x: Features<'_>) -> f64 {
    let (n, p) = x.shape();
    let size = n as f64 * p as f64;
    let (origin, implicit) = match x {
        Features::Dense(a) => (a[[0, 0]], 0.),
        Features::Sparse(a) if n.checked_mul(p) == Some(a.nnz()) => (a.value(0, 0), 0.),
        Features::Sparse(a) => (0., size - a.nnz() as f64),
    };
    let mut sum = 0.;
    for i in 0..n {
        x.visit(i, |_, v| sum += v - origin);
    }
    let mean = sum / size;
    let mut squares = implicit * mean.powi(2);
    for i in 0..n {
        x.visit(i, |_, v| squares += (v - origin - mean).powi(2));
    }
    if squares == 0. {
        1.
    } else {
        n as f64 / squares
    }
}

struct Pairs<'a> {
    x: Features<'a>,
    y: Features<'a>,
    kernel: Kernel,
    norms: Option<cosine::Norms>,
}

impl Pairs<'_> {
    fn value(&self, i: usize, j: usize) -> f64 {
        let dot = || sum(self.x, i, self.y, j, |a, b| a * b);
        let chi = || {
            sum(self.x, i, self.y, j, |a, b| {
                if a + b == 0. {
                    0.
                } else {
                    (a - b).powi(2) / (a + b)
                }
            })
        };
        match self.kernel {
            Kernel::Linear => dot(),
            Kernel::Polynomial {
                gamma,
                degree,
                coef0,
            } => (gamma * dot() + coef0).powi(degree as i32),
            Kernel::Sigmoid { gamma, coef0 } => (gamma * dot() + coef0).tanh(),
            Kernel::Rbf(g) => (-g * squared_distance(self.x, i, self.y, j)).exp(),
            Kernel::Laplacian(g) => (-g * sum(self.x, i, self.y, j, |a, b| (a - b).abs())).exp(),
            Kernel::AdditiveChi2 => -chi(),
            Kernel::Chi2(g) => (-g * chi()).exp(),
            Kernel::Precomputed | Kernel::Cosine => unreachable!(),
        }
    }
    fn fill(&self, start: usize, mut block: ndarray::ArrayViewMut2<'_, f64>) {
        if let Some(norms) = &self.norms {
            norms.fill(self.x, self.y, start, block);
        } else if let (Kernel::Linear, Features::Dense(a), Features::Dense(b)) =
            (self.kernel, self.x, self.y)
        {
            let rows = a.slice(ndarray::s![start..start + block.nrows(), ..]);
            general_mat_mul(1., &rows, &b.t(), 0., &mut block);
        } else {
            for ((i, j), v) in block.indexed_iter_mut() {
                *v = self.value(start + i, j);
            }
        }
    }
}

impl Kernel {
    pub(crate) fn validate_parameters(self) -> Result<()> {
        let valid = match self {
            Self::Rbf(g) | Self::Laplacian(g) | Self::Chi2(g) => g.is_finite() && g >= 0.,
            Self::Polynomial {
                gamma,
                degree,
                coef0,
            } => gamma >= 0. && gamma.is_finite() && coef0.is_finite() && degree <= i32::MAX as u32,
            Self::Sigmoid { gamma, coef0 } => gamma >= 0. && gamma.is_finite() && coef0.is_finite(),
            _ => true,
        };
        if !valid {
            return Err("invalid kernel parameters");
        }
        Ok(())
    }

    pub(crate) fn validate(self, x: Features<'_>) -> Result<()> {
        self.validate_parameters()?;
        let nonnegative = matches!(self, Self::Chi2(_) | Self::AdditiveChi2);
        x.validate(|v| !nonnegative || *v >= 0.)
    }

    fn pairs<'a>(self, x: Features<'a>, y: Features<'a>) -> Pairs<'a> {
        Pairs {
            x,
            y,
            kernel: self,
            norms: (self == Self::Cosine).then(|| cosine::Norms::new(x, y)),
        }
    }

    pub fn matrix<'a>(
        self,
        x: impl Into<Features<'a>>,
        y: impl Into<Features<'a>>,
    ) -> Result<Matrix> {
        let (x, y) = (x.into(), y.into());
        let (n, m) = (x.shape().0, y.shape().0);
        if self == Self::Precomputed {
            x.validate(|_| true)?;
            if x.shape().1 != m {
                return Err("precomputed kernel width must match training rows");
            }
            return Ok(dense(x));
        }
        self.validate(x)?;
        self.validate(y)?;
        if x.shape().1 != y.shape().1 {
            return Err("kernel feature count mismatch");
        }
        let pairs = self.pairs(x, y);
        let mut k = Matrix::zeros((n, m));
        k.axis_chunks_iter_mut(Axis(0), 32)
            .into_par_iter()
            .enumerate()
            .for_each(|(i, block)| pairs.fill(i * 32, block));
        check(&k, m)?;
        Ok(k)
    }

    /// Evaluate specified `(left_row, right_row)` pairs in the supplied order.
    ///
    /// Currently supports only [`Kernel::Cosine`]; other kernels, including
    /// [`Kernel::Precomputed`], return an error. Both feature inputs must be
    /// nonempty, finite and have the same width, even if `pairs` is empty.
    /// Repeated pairs are included, and a zero row scores zero.
    ///
    /// Only requested rows have norms cached. Sparse inputs stay sparse and
    /// no left-by-right matrix is allocated.
    ///
    /// ```
    /// use sklearn_rust::{array, metrics::pairwise::Kernel};
    /// let x = array![[3., 4.], [0., 0.]];
    /// let y = array![[1., 0.], [0., 1.]];
    /// let scores = Kernel::Cosine.row_pairs(&x, &y, &[(0, 1), (1, 0), (0, 1)])?;
    /// assert_eq!(scores, array![0.8, 0., 0.8]);
    /// # Ok::<(), sklearn_rust::Error>(())
    /// ```
    pub fn row_pairs<'a>(
        self,
        x: impl Into<Features<'a>>,
        y: impl Into<Features<'a>>,
        pairs: &[(usize, usize)],
    ) -> Result<Vector> {
        if self != Self::Cosine {
            return Err("row pairs are supported only for the cosine kernel");
        }
        let (x, y) = (x.into(), y.into());
        self.validate(x)?;
        self.validate(y)?;
        let (n, width) = x.shape();
        let (m, other_width) = y.shape();
        if width != other_width {
            return Err("kernel feature count mismatch");
        }
        if pairs.iter().any(|&(i, j)| i >= n || j >= m) {
            return Err("kernel row pair index out of range");
        }
        Ok(cosine::row_pairs(x, y, pairs))
    }

    pub(crate) fn validate_training(self, x: Features<'_>) -> Result<()> {
        self.validate(x)?;
        if self != Self::Precomputed {
            return Ok(());
        }
        let (n, width) = x.shape();
        if width != n {
            return Err("precomputed kernel width must match training rows");
        }
        // Check both relative tolerances even when the transpose entry
        // is an implicit zero. A sparse kernel need not be expanded first.
        let close = |a: f64, b: f64| (a - b).abs() <= 1e-10 * (1. + a.abs().min(b.abs()));
        let symmetric = match x {
            Features::Dense(a) => (0..n).all(|i| (0..i).all(|j| close(a[[i, j]], a[[j, i]]))),
            Features::Sparse(a) => (0..n).all(|i| a.row(i).all(|(j, v)| close(v, a.value(j, i)))),
        };
        if !symmetric {
            return Err("precomputed training kernel must be symmetric");
        }
        Ok(())
    }

    /// Training kernels are symmetric, including when supplied by the caller.
    pub fn gram<'a>(self, x: impl Into<Features<'a>>) -> Result<Matrix> {
        let x = x.into();
        if self == Self::Precomputed {
            self.validate_training(x)?;
            return Ok(dense(x));
        }
        self.matrix(x, x)
    }

    pub(crate) fn project(self, x: Features<'_>, basis: &Basis, coef: &Matrix) -> Result<Matrix> {
        let n = x.shape().0;
        let (m, width) = match basis {
            Basis::Precomputed(m) => (*m, *m),
            _ => basis.view().unwrap().shape(),
        };
        if coef.nrows() != m {
            return Err("expected one coefficient row per basis vector");
        }
        // The basis was validated at fit time and is privately owned. Check
        // new observations even when the projection is identically zero.
        self.validate(x)?;
        if x.shape().1 != width {
            return Err(if self == Self::Precomputed {
                "expected one kernel value per training row"
            } else {
                "kernel feature count mismatch"
            });
        }
        let mut out = Matrix::zeros((n, coef.ncols()));
        // Coefficients can be edited after fitting. Test their current
        // values before allocating kernel blocks or computing cosine norms.
        if array_all(coef.view(), |value| value == 0.) {
            return Ok(out);
        }
        if matches!(basis, Basis::Precomputed(_)) {
            match x {
                Features::Dense(a) => general_mat_mul(1., a, coef, 0., &mut out),
                Features::Sparse(a) => {
                    for (i, mut row) in out.rows_mut().into_iter().enumerate() {
                        for (j, v) in a.row(i) {
                            row.scaled_add(v, &coef.row(j));
                        }
                    }
                }
            }
        } else {
            let pairs = self.pairs(x, basis.view().unwrap());
            // At most 1 MiB of kernel values per worker, or a single long row.
            let rows = (131072 / m).clamp(1, 128);
            out.axis_chunks_iter_mut(Axis(0), rows)
                .into_par_iter()
                .enumerate()
                .for_each_init(
                    || Matrix::zeros((rows.min(n), m)),
                    |buf, (i, mut block)| {
                        let mut k = buf.slice_mut(ndarray::s![..block.nrows(), ..]);
                        pairs.fill(i * rows, k.view_mut());
                        general_mat_mul(1., &k, coef, 0., &mut block);
                    },
                );
        }
        check(&out, coef.ncols())?;
        Ok(out)
    }
}
