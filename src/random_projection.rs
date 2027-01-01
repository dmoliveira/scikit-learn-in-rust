//! Data-independent dimension reduction. A single seeded map can be reused
//! on successive batches. Both dense and CSR inputs are supported.
//!
//! ```
//! use sklearn_rust::{array, random_projection::GaussianRandomProjection};
//! let x = array![[1., 2., 0.], [2., 4., 0.]];
//! let fit = GaussianRandomProjection::new(2).fit(&x)?;
//! let z = fit.transform(&x)?;
//! assert_eq!(z.dim(), (2, 2));
//! assert!((&z.row(1) - &z.row(0)*2.).iter().all(|d| d.abs() < 1e-12));
//! # Ok::<_, sklearn_rust::Error>(())
//! ```
use crate::{
    Axis, Matrix, Result, check,
    csr::{CsrMatrix, Features},
    mt19937::Mt19937,
};
use nalgebra::DMatrix;
use rayon::prelude::*;
use std::sync::OnceLock;

#[cfg(feature = "full")]
pub use ferrolearn_preprocess::random_projection as backend;

/// Standard Johnson–Lindenstrauss bound for the relative distortion `eps`
/// of **squared** pairwise distances. Follows scikit-learn's integer rounding.
pub fn johnson_lindenstrauss_min_dim(n_samples: usize, eps: f64) -> Result<usize> {
    if n_samples == 0 || !(eps > 0. && eps < 1.) {
        return Err("expected positive sample count and 0 < eps < 1");
    }
    let dim = 4. * (n_samples as f64).ln() / (eps.powi(2) / 2. - eps.powi(3) / 3.);
    if !dim.is_finite() || dim >= usize::MAX as f64 {
        return Err("target dimension overflow");
    }
    Ok(dim as usize)
}

/// Entries are independent Gaussian draws with variance `1 / n_components`.
#[derive(Clone, Copy, Debug)]
pub struct GaussianRandomProjection {
    /// `None` selects a dimension from `eps` and the training row count.
    pub n_components: Option<usize>,
    pub eps: f64,
    pub seed: u32,
}

/// A signed projection with mass `1-density` at zero. The default density
/// `1 / sqrt(n_features)` gives about `sqrt(n_features)` weights per axis.
#[derive(Clone, Copy, Debug)]
pub struct SparseRandomProjection {
    pub n_components: Option<usize>,
    pub eps: f64,
    pub seed: u32,
    pub density: Option<f64>,
}

impl Default for GaussianRandomProjection {
    fn default() -> Self {
        Self {
            n_components: None,
            eps: 0.1,
            seed: 0,
        }
    }
}
impl Default for SparseRandomProjection {
    fn default() -> Self {
        Self {
            n_components: None,
            eps: 0.1,
            seed: 0,
            density: None,
        }
    }
}

fn dimensions(x: Features<'_>, components: Option<usize>, eps: f64) -> Result<(usize, usize)> {
    x.validate(|_| true)?;
    let (n, p) = x.shape();
    let k = match components {
        Some(k) => k,
        None => {
            let k = johnson_lindenstrauss_min_dim(n, eps)?;
            if k > p {
                return Err("automatic dimension exceeds feature count; specify n_components");
            }
            k
        }
    };
    if k == 0 || !eps.is_finite() || eps <= 0. || k >= isize::MAX as usize / size_of::<usize>() {
        return Err("expected positive representable dimension and positive eps");
    }
    Ok((k, p))
}

fn dense_size(n: usize, p: usize) -> Result<()> {
    if n.checked_mul(p)
        .is_none_or(|len| len > isize::MAX as usize / size_of::<f64>())
    {
        return Err("dense matrix size overflow");
    }
    Ok(())
}

impl GaussianRandomProjection {
    pub fn new(n_components: usize) -> Self {
        Self {
            n_components: Some(n_components),
            ..Self::default()
        }
    }

    pub fn fit<'a>(&self, x: impl Into<Features<'a>>) -> Result<RandomProjection> {
        let (k, p) = dimensions(x.into(), self.n_components, self.eps)?;
        dense_size(k, p)?;
        let mut rng = Mt19937::new(self.seed);
        let scale = (k as f64).sqrt().recip();
        let axes = Matrix::from_shape_fn((k, p), |_| rng.normal() * scale);
        Ok(RandomProjection::new(Axes::Dense(axes), None))
    }
}

impl SparseRandomProjection {
    pub fn new(n_components: usize) -> Self {
        Self {
            n_components: Some(n_components),
            ..Self::default()
        }
    }

    pub fn fit<'a>(&self, x: impl Into<Features<'a>>) -> Result<RandomProjection> {
        let (k, p) = dimensions(x.into(), self.n_components, self.eps)?;
        let density = self.density.unwrap_or_else(|| (p as f64).sqrt().recip());
        if !(density > 0. && density <= 1.) || p as u64 > 1_u64 << 53 {
            return Err("expected 0 < density <= 1 and an exactly representable feature count");
        }
        let mut rng = Mt19937::new(self.seed);
        let scale = density.sqrt().recip() / (k as f64).sqrt();
        let signed = |rng: &mut Mt19937| if rng.uniform() > 0.5 { scale } else { -scale };
        if density == 1. {
            dense_size(k, p)?;
            let axes = Matrix::from_shape_fn((k, p), |_| signed(&mut rng));
            return Ok(RandomProjection::new(Axes::Dense(axes), Some(density)));
        }
        // Draw all supports before the signs. Sort (feature, sign) together
        // so CSR canonicalization does not change the seeded linear map.
        let mut offsets = vec![0];
        let mut ids = vec![];
        for _ in 0..k {
            let count = rng.binomial(p, density);
            ids.extend(rng.subset(p, count));
            offsets.push(ids.len());
        }
        let mut values = Vec::with_capacity(ids.len());
        let mut row = Vec::new();
        for range in offsets.windows(2) {
            let cols = &mut ids[range[0]..range[1]];
            row.clear();
            row.extend(cols.iter().map(|&j| (j, signed(&mut rng))));
            row.sort_unstable_by_key(|&(j, _)| j);
            for (col, &(id, v)) in cols.iter_mut().zip(&row) {
                *col = id;
                values.push(v);
            }
        }
        let axes = CsrMatrix::new((k, p), offsets, ids, values)?;
        Ok(RandomProjection::new(Axes::Sparse(axes), Some(density)))
    }
}

enum Axes {
    Dense(Matrix),
    Sparse(CsrMatrix),
}

/// The projection map stores no training samples. Sparse input builds a
/// compact column index on first use, with no allocation by original width.
pub struct RandomProjection {
    axes: Axes,
    density: Option<f64>,
    single_precision: bool,
    columns: OnceLock<Vec<(usize, usize, f64)>>,
    inverse: OnceLock<Result<Matrix>>,
}

fn apply_dense(x: Features<'_>, axes: &Matrix) -> Result<Matrix> {
    dense_size(x.shape().0, axes.nrows())?;
    let out = match x {
        Features::Dense(data) => data.dot(&axes.t()),
        Features::Sparse(data) => data.dot_transposed(axes),
    };
    check(&out, axes.nrows())?;
    Ok(out)
}

impl RandomProjection {
    fn new(axes: Axes, density: Option<f64>) -> Self {
        Self {
            axes,
            density,
            single_precision: false,
            columns: OnceLock::new(),
            inverse: OnceLock::new(),
        }
    }

    /// Round the fitted coefficients to `f32` precision, preserving sparse
    /// storage. Subsequent products accumulate in `f64` using those rounded
    /// coefficients. Rebuild the column index and pseudoinverse on demand,
    /// using the `f32` rank cutoff and coefficient precision for the inverse.
    pub fn into_f32_components(self) -> Result<Self> {
        let round = |x: f64| f64::from(x as f32);
        let axes = match self.axes {
            Axes::Dense(mut a) => {
                a.mapv_inplace(round);
                check(&a, a.ncols())?;
                Axes::Dense(a)
            }
            Axes::Sparse(a) => {
                let shape = a.shape();
                let (offsets, indices, mut data) = a.into_parts();
                for x in &mut data {
                    *x = round(*x);
                }
                Axes::Sparse(CsrMatrix::new(shape, offsets, indices, data)?)
            }
        };
        Ok(Self {
            single_precision: true,
            ..Self::new(axes, self.density)
        })
    }

    pub fn components(&self) -> Features<'_> {
        match &self.axes {
            Axes::Dense(a) => a.into(),
            Axes::Sparse(a) => a.into(),
        }
    }
    pub fn density(&self) -> Option<f64> {
        self.density
    }
    pub fn n_components(&self) -> usize {
        self.components().shape().0
    }

    fn index(&self, axes: &CsrMatrix) -> &[(usize, usize, f64)] {
        self.columns.get_or_init(|| {
            let mut postings = Vec::with_capacity(axes.nnz());
            for i in 0..axes.shape().0 {
                postings.extend(axes.row(i).map(|(j, v)| (j, i, v)));
            }
            postings.sort_unstable_by_key(|&(j, i, _)| (j, i));
            postings
        })
    }

    /// Return dense coordinates. For sparse inputs and a sparse map use
    /// [`Self::transform_sparse`] to avoid a dense output allocation.
    pub fn transform<'a>(&self, x: impl Into<Features<'a>>) -> Result<Matrix> {
        let x = x.into();
        let (k, p) = self.components().shape();
        if x.shape().1 != p {
            return Err("feature count mismatch");
        }
        x.validate(|_| true)?;
        let axes = match &self.axes {
            Axes::Sparse(axes) => axes,
            Axes::Dense(axes) => return apply_dense(x, axes),
        };
        dense_size(x.shape().0, k)?;
        let mut out = Matrix::zeros((x.shape().0, k));
        let rows = out
            .axis_iter_mut(Axis(0))
            .into_par_iter()
            .with_min_len(32)
            .enumerate();
        match x {
            Features::Dense(a) => rows.for_each(|(i, mut row)| {
                for (j, elem) in row.iter_mut().enumerate() {
                    *elem = axes.row(j).map(|(c, v)| a[[i, c]] * v).sum();
                }
            }),
            Features::Sparse(a) => {
                let index = self.index(axes);
                rows.for_each(|(i, mut row)| {
                    scatter(a, i, index, |j, v| row[j] += v);
                })
            }
        }
        check(&out, k)?;
        Ok(out)
    }

    /// CSR × sparse axes, dropping exact cancellations. The accumulator
    /// uses O(n_components) memory and resets only touched coordinates.
    pub fn transform_sparse(&self, x: &CsrMatrix) -> Result<CsrMatrix> {
        let Axes::Sparse(axes) = &self.axes else {
            return Err("CSR output requires sparse components");
        };
        let (k, p) = axes.shape();
        if x.shape().1 != p {
            return Err("feature count mismatch");
        }
        let index = self.index(axes);
        let (mut offsets, mut cols, mut values) = (vec![0], vec![], vec![]);
        let mut accumulator = vec![0.; k];
        let mut touched = Vec::new();
        let mut marked = vec![false; k];
        for i in 0..x.shape().0 {
            scatter(x, i, index, |j, v| {
                if !marked[j] {
                    marked[j] = true;
                    touched.push(j);
                }
                accumulator[j] += v;
            });
            touched.sort_unstable();
            for j in touched.drain(..) {
                marked[j] = false;
                let v = std::mem::take(&mut accumulator[j]);
                if v != 0. {
                    cols.push(j);
                    values.push(v);
                }
            }
            offsets.push(cols.len());
        }
        CsrMatrix::new((x.shape().0, k), offsets, cols, values)
    }

    /// Compute and cache the dense Moore–Penrose inverse, including for
    /// rank-deficient maps. This is the only operation that densifies axes.
    pub fn inverse_components(&self) -> Result<&Matrix> {
        self.inverse
            .get_or_init(|| {
                let (k, p) = self.components().shape();
                dense_size(k, p)?;
                let a = match &self.axes {
                    Axes::Dense(a) => DMatrix::from_fn(k, p, |i, j| a[[i, j]]),
                    Axes::Sparse(a) => {
                        let mut m = DMatrix::zeros(k, p);
                        for i in 0..k {
                            for (j, v) in a.row(i) {
                                m[(i, j)] = v;
                            }
                        }
                        m
                    }
                };
                let svd = a
                    .try_svd(true, true, 5. * f64::EPSILON, 10_000)
                    .ok_or("projection SVD failed")?;
                let epsilon = if self.single_precision {
                    f64::from(f32::EPSILON)
                } else {
                    f64::EPSILON
                };
                let cutoff = svd.singular_values.max() * k.max(p) as f64 * epsilon;
                let inv = svd.pseudo_inverse(cutoff)?;
                let mut inverse = Matrix::from_shape_fn((p, k), |(i, j)| inv[(i, j)]);
                if self.single_precision {
                    inverse.mapv_inplace(|x| f64::from(x as f32));
                }
                check(&inverse, k)?;
                Ok(inverse)
            })
            .as_ref()
            .map_err(|&e| e)
    }

    /// Minimum-norm reconstruction, not generally the original sample.
    pub fn inverse_transform<'a>(&self, z: impl Into<Features<'a>>) -> Result<Matrix> {
        let z = z.into();
        if z.shape().1 != self.n_components() {
            return Err("component count mismatch");
        }
        z.validate(|_| true)?;
        apply_dense(z, self.inverse_components()?)
    }
}

// Each input entry reaches only axes containing that feature.
fn scatter(
    x: &CsrMatrix,
    i: usize,
    index: &[(usize, usize, f64)],
    mut add: impl FnMut(usize, f64),
) {
    for (j, value) in x.row(i) {
        let first = index.partition_point(|&(col, _, _)| col < j);
        for &(col, axis, w) in &index[first..] {
            if col != j {
                break;
            }
            add(axis, value * w);
        }
    }
}
