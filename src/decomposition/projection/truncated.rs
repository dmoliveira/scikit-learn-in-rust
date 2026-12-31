use super::{DMatrix, Projection, axes, decompose};
use crate::{
    Axis, Matrix, Result, Vector,
    csr::{CsrMatrix, Features},
};
use rand::{Rng, SeedableRng, rngs::StdRng};

/// Uncentered decomposition. Dense fitting uses a full SVD; CSR fitting uses
/// seeded randomized range finding with QR power iterations. The default
/// sparse workspace is `O((rows + features) × (k + 10))`.
#[derive(Clone, Copy, Debug)]
pub struct TruncatedSVD {
    pub n_components: usize,
    pub n_iter: usize,
    pub seed: u64,
}

impl TruncatedSVD {
    pub fn new(n_components: usize) -> Self {
        Self {
            n_components,
            n_iter: 5,
            seed: 0,
        }
    }

    pub fn fit(&self, x: &Matrix, _: &()) -> Result<Projection> {
        self.fit_matrix(x)
    }

    pub fn fit_matrix<'a>(&self, x: impl Into<Features<'a>>) -> Result<Projection> {
        self.fit_matrix_with_oversamples(x, 10)
    }

    /// Choose how many columns to add to the sparse range sketch. The sketch
    /// width is capped at the smaller matrix dimension, and zero requests
    /// only the retained rank. Dense fits continue to use the full SVD.
    ///
    /// ```
    /// use sklearn_rust::{array, csr::Features, decomposition::TruncatedSVD};
    /// let x = array![[1., 0., 0.], [0., 3., 0.], [0., 0., 2.]];
    /// let rows = Features::from(&x).to_csr()?;
    /// let fit = TruncatedSVD::new(1).fit_matrix_with_oversamples(&rows, 2)?;
    /// assert!((fit.singular_values()[0] - 3.).abs() < 1e-12);
    /// # Ok::<(), sklearn_rust::Error>(())
    /// ```
    pub fn fit_matrix_with_oversamples<'a>(
        &self,
        x: impl Into<Features<'a>>,
        n_oversamples: usize,
    ) -> Result<Projection> {
        let x = x.into();
        let (n, p) = x.shape();
        let k = self.n_components;
        if p < 2 || k == 0 || k > n.min(p) {
            return Err("invalid truncated SVD dimensions");
        }
        let (a, total) = match x {
            Features::Dense(data) => {
                x.validate(|_| true)?;
                (
                    DMatrix::from_fn(n, p, |i, j| data[[i, j]]),
                    data.var_axis(Axis(0), 0.).sum(),
                )
            }
            Features::Sparse(data) => (self.compress(data, n_oversamples)?, sparse_variance(data)),
        };
        if !total.is_finite() {
            return Err("variance overflow; rescale features");
        }
        let (s, vt) = decompose(a)?;
        let mut fit = Projection {
            components: axes(&vt, k),
            mean: Vector::zeros(p),
            centering: None,
            singular_values: Vector::from_iter(s.iter().take(k).copied()),
            explained_variance: Vector::zeros(k),
            explained_variance_ratio: Vector::zeros(k),
            noise_variance: 0.,
            whiten: false,
        };
        // The input was not centered: singular values alone do not give variance.
        fit.explained_variance = fit.transform(x)?.var_axis(Axis(0), 0.);
        fit.explained_variance_ratio = &fit.explained_variance / total;
        Ok(fit)
    }

    // Approximate X by Q(QᵀX). Only the small QᵀX needs a full SVD.
    fn compress(&self, x: &CsrMatrix, n_oversamples: usize) -> Result<DMatrix<f64>> {
        let (n, p) = x.shape();
        let l = self
            .n_components
            .saturating_add(n_oversamples)
            .min(n)
            .min(p);
        // The sketch, thin Q factors, and projected matrix are each at
        // most max(rows, columns) by l, irrespective of the stored entries.
        if n.max(p) > isize::MAX as usize / size_of::<f64>() / l {
            return Err("truncated SVD workspace is too large");
        }
        let mut rng = StdRng::seed_from_u64(self.seed);
        let omega = DMatrix::from_fn(p, l, |_, _| rng.random_range(-1.0..1.0));
        let mut q = product(x, &omega, false)?.qr().q();
        for _ in 0..self.n_iter {
            let right = product(x, &q, true)?.qr().q();
            q = product(x, &right, false)?.qr().q();
        }
        Ok(product(x, &q, true)?.transpose())
    }
}

// Compute X·B or Xᵀ·B without allocating a transpose or a dense copy of X.
fn product(x: &CsrMatrix, b: &DMatrix<f64>, transpose: bool) -> Result<DMatrix<f64>> {
    let (n, p) = x.shape();
    let mut out = DMatrix::<f64>::zeros(if transpose { p } else { n }, b.ncols());
    for k in 0..b.ncols() {
        for i in 0..n {
            if transpose {
                let v = b[(i, k)];
                for (j, a) in x.row(i) {
                    out[(j, k)] += a * v;
                }
            } else {
                out[(i, k)] = x.row(i).map(|(j, a)| a * b[(j, k)]).sum();
            }
        }
    }
    if out.iter().any(|v| !v.is_finite()) {
        return Err("sparse product overflow");
    }
    Ok(out)
}

fn sparse_variance(x: &CsrMatrix) -> f64 {
    let (n, p) = x.shape();
    let mut mean = Vector::zeros(p);
    let mut missing = vec![n; p];
    for i in 0..n {
        for (j, v) in x.row(i) {
            mean[j] += v;
            missing[j] -= 1;
        }
    }
    mean /= n as f64;
    let mut total: f64 = mean
        .iter()
        .zip(missing)
        .map(|(m, z)| m * m * z as f64)
        .sum();
    for i in 0..n {
        for (j, v) in x.row(i) {
            total += (v - mean[j]).powi(2);
        }
    }
    total / n as f64
}
