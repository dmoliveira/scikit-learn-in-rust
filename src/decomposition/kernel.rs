use crate::{
    Axis, Matrix, Result, Vector,
    covariance::symmetric_eigen,
    csr::Features,
    kernel_ridge::{KernelFit, KernelRidge},
    metrics::pairwise::{Basis, Kernel},
    preprocessing::KernelCenterer,
};
use ndarray::s;

#[cfg(feature = "serde")]
mod checkpoint;

/// Principal coordinates of a centered training kernel. Fitting uses a
/// full eigendecomposition. Transforming new rows uses bounded kernel blocks.
#[derive(Clone, Copy)]
pub struct KernelPCA {
    pub n_components: Option<usize>,
    pub kernel: Kernel,
    pub remove_zero_eig: bool,
    /// Fit a kernel ridge map back to the input coordinates at this penalty.
    pub inverse_alpha: Option<f64>,
}

impl Default for KernelPCA {
    fn default() -> Self {
        Self {
            n_components: None,
            kernel: Kernel::Linear,
            remove_zero_eig: false,
            inverse_alpha: None,
        }
    }
}

#[derive(Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct KernelProjection {
    eigenvalues: Vector,
    #[cfg_attr(feature = "serde", serde(with = "crate::matrix_state::layout"))]
    eigenvectors: Matrix,
    kernel: Kernel,
    basis: Basis,
    #[cfg_attr(feature = "serde", serde(skip))]
    coef: Matrix,
    offset: Vector,
    #[cfg_attr(feature = "serde", serde(serialize_with = "checkpoint::inverse"))]
    inverse: Option<KernelFit>,
}

// (K_test − 1 cᵀ) H V Λ^(-1/2): push the centering operator H onto
// the coefficients so that each future block needs only K_test.
fn coefficients(vectors: &Matrix, values: &Vector) -> Matrix {
    let mut coef = vectors * &values.mapv(|v| if v == 0. { 0. } else { v.sqrt().recip() });
    coef -= &coef.mean_axis(Axis(0)).unwrap();
    coef
}

impl KernelPCA {
    pub fn new(k: usize) -> Self {
        Self {
            n_components: Some(k),
            ..Self::default()
        }
    }
    pub fn with_kernel(mut self, kernel: Kernel) -> Self {
        self.kernel = kernel;
        self
    }
    pub fn with_inverse(mut self, alpha: f64) -> Self {
        self.inverse_alpha = Some(alpha);
        self
    }

    pub fn fit<'a>(&self, x: impl Into<Features<'a>>) -> Result<KernelProjection> {
        let x = x.into();
        let n = x.shape().0;
        let mut k = self.n_components.unwrap_or(n).min(n);
        if k == 0 {
            return Err("expected positive number of components");
        }
        if let Some(a) = self.inverse_alpha
            && (self.kernel == Kernel::Precomputed
                || matches!(x, Features::Sparse(_))
                || !a.is_finite()
                || a < 0.)
        {
            return Err("inverse fitting requires dense original features and nonnegative alpha");
        }
        let mut gram = self.kernel.gram(x)?;
        let center = KernelCenterer::fit(&gram)?;
        center.transform_in_place(&mut gram)?;
        let (values, vectors) = symmetric_eigen(&gram)?;
        drop(gram);
        let largest = values[0];
        if largest < 0. || values[k - 1] < -(1e-10_f64.max(largest * 1e-5)) {
            return Err("the selected kernel spectrum is not positive semidefinite");
        }
        let mut eigenvalues = values
            .slice(s![..k])
            .mapv(|v| if v < largest * 1e-12 { 0. } else { v });
        if self.remove_zero_eig || self.n_components.is_none() {
            k = eigenvalues.iter().take_while(|&&v| v > 0.).count();
            eigenvalues = eigenvalues.slice(s![..k]).to_owned();
        }
        let mut eigenvectors = vectors.slice(s![.., ..k]).to_owned();
        drop(vectors);
        for mut col in eigenvectors.columns_mut() {
            let pivot = col
                .iter()
                .copied()
                .fold(0_f64, |a, b| if b.abs() > a.abs() { b } else { a });
            if pivot < 0. {
                col *= -1.;
            }
        }
        let coef = coefficients(&eigenvectors, &eigenvalues);
        let offset = center.column_mean().dot(&coef);
        let inverse = match (self.inverse_alpha, x) {
            (Some(alpha), Features::Dense(features)) => {
                let z = &eigenvectors * &eigenvalues.mapv(f64::sqrt);
                Some(
                    KernelRidge::new(alpha)
                        .with_kernel(self.kernel)
                        .fit_targets(&z, features, None, None)?,
                )
            }
            _ => None,
        };
        Ok(KernelProjection {
            eigenvalues,
            eigenvectors,
            kernel: self.kernel,
            basis: Basis::training(self.kernel, x)?,
            coef,
            offset,
            inverse,
        })
    }
}

impl KernelProjection {
    pub fn eigenvalues(&self) -> &Vector {
        &self.eigenvalues
    }
    /// Columns are unit vectors in training-sample space.
    pub fn eigenvectors(&self) -> &Matrix {
        &self.eigenvectors
    }
    pub fn training_coordinates(&self) -> Matrix {
        &self.eigenvectors * &self.eigenvalues.mapv(f64::sqrt)
    }
    /// The map from an uncentered cross-kernel K to K · coefficients − offset.
    pub fn projection_coefficients(&self) -> (&Matrix, &Vector) {
        (&self.coef, &self.offset)
    }
    pub fn transform<'a>(&self, x: impl Into<Features<'a>>) -> Result<Matrix> {
        let mut z = self.kernel.project(x.into(), &self.basis, &self.coef)?;
        z -= &self.offset;
        Ok(z)
    }
    pub fn inverse_coefficients(&self) -> Option<&Matrix> {
        self.inverse.as_ref().map(|fit| &fit.dual_coef)
    }
    /// The pre-image is a learned approximation, even for the linear kernel.
    pub fn inverse_transform(&self, z: &Matrix) -> Result<Matrix> {
        self.inverse
            .as_ref()
            .ok_or("fit with inverse_alpha to reconstruct observations")?
            .predict_targets(z)
    }
}
