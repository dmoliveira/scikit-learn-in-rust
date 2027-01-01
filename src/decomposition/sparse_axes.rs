//! Sparse loadings from dictionary learning on transposed centered observations.
use super::{
    DictionaryLearning, DictionaryMethod, DictionaryStopping, MiniBatchDictionaryLearning,
    MiniBatchTraining, SparseCoding, latent,
};
use crate::{Matrix, Result, Vector, check, csr::Features};
use nalgebra::DMatrix;

/// Fit sparse, generally nonorthogonal axes. `alpha` controls sparsity
/// of loadings; `ridge_alpha` regularizes scores of new observations.
///
/// ```
/// use sklearn_rust::{array, decomposition::SparsePCA};
/// let x = array![[1.,2.,0.],[-1.,-2.,0.],[0.,0.,3.],[0.,0.,-3.]];
/// let fit = SparsePCA::new(2).fit(&x)?;
/// let scores = fit.transform(&x)?;
/// assert_eq!(fit.inverse_transform(&scores)?.dim(), x.dim());
/// # Ok::<_, sklearn_rust::Error>(())
/// ```
#[derive(Clone, Copy, Debug)]
pub struct SparsePCA {
    pub n_components: Option<usize>,
    pub alpha: f64,
    pub ridge_alpha: f64,
    pub max_iter: usize,
    pub tol: f64,
    pub method: DictionaryMethod,
    pub seed: u32,
}

impl Default for SparsePCA {
    fn default() -> Self {
        Self {
            n_components: None,
            alpha: 1.,
            ridge_alpha: 0.01,
            max_iter: 1000,
            tol: 1e-8,
            method: DictionaryMethod::Lars,
            seed: 0,
        }
    }
}

pub struct MiniBatchSparsePCA(pub MiniBatchDictionaryLearning);

#[derive(Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct SparseAxes {
    #[cfg_attr(feature = "serde", serde(with = "crate::matrix_state::layout"))]
    pub components: Matrix,
    mean: Vector,
}

#[derive(Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct SparseProjection {
    axes: SparseAxes,
    #[cfg_attr(feature = "serde", serde(with = "crate::matrix_state::layout"))]
    encoder: Matrix,
    /// Joint dictionary objective after each update. Empty for mini-batch fits,
    /// which do not record a full-data objective.
    pub errors: Vec<f64>,
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for SparseAxes {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        use serde::de::Error;
        #[derive(serde::Deserialize)]
        #[serde(rename = "SparseAxes", deny_unknown_fields)]
        struct State {
            #[serde(with = "crate::matrix_state::layout")]
            components: Matrix,
            mean: Vector,
        }
        let State { components, mean } = State::deserialize(d)?;
        check(&components, mean.len()).map_err(D::Error::custom)?;
        if mean.iter().any(|v| !v.is_finite()) {
            return Err(D::Error::custom("invalid sparse projection center"));
        }
        // Already normalized at fit time. Scaling again could change rounding
        // and break the correspondence with the saved ridge encoder.
        Ok(Self { components, mean })
    }
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for SparseProjection {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        use serde::de::Error;
        #[derive(serde::Deserialize)]
        #[serde(rename = "SparseProjection", deny_unknown_fields)]
        struct State {
            axes: SparseAxes,
            #[serde(with = "crate::matrix_state::layout")]
            encoder: Matrix,
            errors: Vec<f64>,
        }
        let State {
            axes,
            encoder,
            errors,
        } = State::deserialize(d)?;
        check(&encoder, axes.mean.len()).map_err(D::Error::custom)?;
        if encoder.nrows() != axes.components.nrows()
            || errors.iter().any(|&v| !v.is_finite() || v < 0.)
        {
            return Err(D::Error::custom("invalid sparse encoder or objective"));
        }
        Ok(Self {
            axes,
            encoder,
            errors,
        })
    }
}

impl SparseAxes {
    fn new(mut components: Matrix, mean: Vector) -> Result<Self> {
        for mut row in components.rows_mut() {
            let norm = row.dot(&row).sqrt();
            if !norm.is_finite() {
                return Err("sparse loading overflow");
            }
            if norm > 0. {
                let peak = row
                    .iter()
                    .copied()
                    .fold(0_f64, |a, b| if b.abs() > a.abs() { b } else { a });
                row /= norm.copysign(peak);
            }
        }
        Ok(Self { components, mean })
    }

    // D = U S Vᵀ. The ridge encoder U diag(s/(s²+λ)) Vᵀ works for
    // dependent or inactive components, including the λ=0 pseudoinverse.
    fn encoder(&self, ridge: f64) -> Result<Matrix> {
        let (k, p) = self.components.dim();
        check(&self.components, self.mean.len())?;
        let svd = DMatrix::from_fn(k, p, |i, j| self.components[[i, j]])
            .try_svd(true, true, 5. * f64::EPSILON, 10_000)
            .ok_or("sparse projection SVD failed")?;
        let mut u = svd.u.unwrap();
        let cutoff = f64::EPSILON * k.max(p) as f64 * svd.singular_values.max();
        for (j, &s) in svd.singular_values.iter().enumerate() {
            let weight = if ridge == 0. && s <= cutoff {
                0.
            } else {
                s / (s * s + ridge)
            };
            u.column_mut(j).scale_mut(weight);
        }
        let encoder = u * svd.v_t.unwrap();
        let out = Matrix::from_shape_fn((k, p), |(i, j)| encoder[(i, j)]);
        check(&out, p)?;
        Ok(out)
    }

    pub fn mean(&self) -> &Vector {
        &self.mean
    }

    pub fn transform<'a>(&self, x: impl Into<Features<'a>>) -> Result<Matrix> {
        latent::project(x.into(), &self.mean, &self.encoder(0.01)?)
    }

    pub fn inverse_transform(&self, z: &Matrix) -> Result<Matrix> {
        check(z, self.components.nrows())?;
        check(&self.components, self.mean.len())?;
        let mut out = z.dot(&self.components);
        out += &self.mean;
        check(&out, self.mean.len())?;
        Ok(out)
    }
}

impl SparsePCA {
    pub fn new(k: usize) -> Self {
        Self {
            n_components: Some(k),
            ..Default::default()
        }
    }

    pub fn fit(&self, x: &Matrix) -> Result<SparseProjection> {
        self.fit_with_init(x, None)
    }

    /// Optional initial scores (samples × components) and loadings
    /// (components × features) for the centered observations.
    pub fn fit_with_init(
        &self,
        x: &Matrix,
        init: Option<(&Matrix, &Matrix)>,
    ) -> Result<SparseProjection> {
        if !self.ridge_alpha.is_finite() || self.ridge_alpha < 0. {
            return Err("expected a finite nonnegative ridge penalty");
        }
        let mean = latent::mean(x)?;
        let cfg = DictionaryLearning {
            n_components: Some(self.n_components.unwrap_or(x.ncols())),
            alpha: self.alpha,
            max_iter: self.max_iter,
            tol: self.tol,
            method: self.method,
            seed: self.seed,
            ..Default::default()
        };
        let data = (x - &mean).reversed_axes();
        let pair = init.map(|(u, v)| (v.t().to_owned(), u.t().to_owned()));
        let (model, code) =
            cfg.fit_transform_with_init(&data, pair.as_ref().map(|(z, d)| (z, d)))?;
        let axes = SparseAxes::new(code.reversed_axes(), mean)?;
        let encoder = axes.encoder(self.ridge_alpha)?;
        Ok(SparseProjection {
            axes,
            encoder,
            errors: model.errors,
        })
    }
}

impl SparseProjection {
    /// Round the center and loadings to float32 and rebuild the cached
    /// encoder with the specified ridge penalty. The encoder and projection
    /// arithmetic remain float64. Training errors describe the original fit.
    pub fn into_f32_basis(mut self, ridge_alpha: f64) -> Result<Self> {
        if !ridge_alpha.is_finite() || ridge_alpha < 0. {
            return Err("expected a finite nonnegative ridge penalty");
        }
        self.axes.components.mapv_inplace(|v| f64::from(v as f32));
        self.axes.mean.mapv_inplace(|v| f64::from(v as f32));
        if self.axes.mean.iter().any(|v| !v.is_finite()) {
            return Err("sparse projection center exceeds float32 range");
        }
        self.encoder = self.axes.encoder(ridge_alpha)?;
        Ok(self)
    }

    pub fn n_iter(&self) -> usize {
        self.errors.len()
    }
    pub fn mean(&self) -> &Vector {
        self.axes.mean()
    }
    pub fn components(&self) -> &Matrix {
        &self.axes.components
    }

    /// Apply the fitted ridge encoder with implicit centering on CSR input.
    pub fn transform<'a>(&self, x: impl Into<Features<'a>>) -> Result<Matrix> {
        latent::project(x.into(), self.mean(), &self.encoder)
    }

    pub fn inverse_transform(&self, z: &Matrix) -> Result<Matrix> {
        self.axes.inverse_transform(z)
    }
}

impl MiniBatchSparsePCA {
    /// Fit the sparse loadings and cache a ridge encoder for repeated queries.
    /// The penalty affects scores only. Zero uses the minimum-norm solution;
    /// `0.01` matches [`SparseAxes::transform`]. Mini-batch fits do not record
    /// an objective history, so [`SparseProjection::n_iter`] returns zero.
    pub fn fit_with_ridge(&self, x: &Matrix, ridge_alpha: f64) -> Result<SparseProjection> {
        self.fit_with_ridge_and_shuffle(x, ridge_alpha, true)
    }

    /// Fit a cached encoder with control over the training order. The
    /// dictionary learns from transposed centered rows, so `shuffle=false`
    /// visits features in input order and keeps seeded initialization.
    pub fn fit_with_ridge_and_shuffle(
        &self,
        x: &Matrix,
        ridge_alpha: f64,
        shuffle: bool,
    ) -> Result<SparseProjection> {
        self.fit_with_method(x, ridge_alpha, shuffle, DictionaryMethod::CoordinateDescent)
    }

    /// Choose the Lasso solver for both dictionary updates and the final
    /// sparse loadings. New observations use the cached ridge encoder.
    pub fn fit_with_method(
        &self,
        x: &Matrix,
        ridge_alpha: f64,
        shuffle: bool,
        method: DictionaryMethod,
    ) -> Result<SparseProjection> {
        Ok(self
            .fit_with_stopping(
                x,
                ridge_alpha,
                shuffle,
                method,
                DictionaryStopping::default(),
            )?
            .0)
    }

    /// Monitor dictionary convergence on centered, transposed data. Returns
    /// the fitted projection and number of feature passes, including a
    /// partial final pass. The encoder uses the final normalized loadings.
    pub fn fit_with_stopping(
        &self,
        x: &Matrix,
        ridge_alpha: f64,
        shuffle: bool,
        method: DictionaryMethod,
        stopping: DictionaryStopping,
    ) -> Result<(SparseProjection, usize)> {
        if !ridge_alpha.is_finite() || ridge_alpha < 0. {
            return Err("expected a finite nonnegative ridge penalty");
        }
        let (axes, epochs) = self.fit_axes(x, shuffle, method, stopping)?;
        let encoder = axes.encoder(ridge_alpha)?;
        Ok((
            SparseProjection {
                axes,
                encoder,
                errors: Vec::new(),
            },
            epochs,
        ))
    }

    pub fn fit(&self, x: &Matrix) -> Result<SparseAxes> {
        Ok(self
            .fit_axes(
                x,
                true,
                DictionaryMethod::CoordinateDescent,
                DictionaryStopping::default(),
            )?
            .0)
    }

    fn fit_axes(
        &self,
        x: &Matrix,
        shuffle: bool,
        method: DictionaryMethod,
        stopping: DictionaryStopping,
    ) -> Result<(SparseAxes, usize)> {
        let mean = latent::mean(x)?;
        let data = (x - &mean).reversed_axes();
        let options = MiniBatchTraining {
            method,
            shuffle,
            ..Default::default()
        };
        let coding = SparseCoding {
            algorithm: method.lasso(),
            ..Default::default()
        };
        let fit = self.0.fit_with_stopping(&data, None, options, stopping)?;
        let components = fit.coder.transform_with(&data, coding)?.reversed_axes();
        Ok((SparseAxes::new(components, mean)?, fit.epochs))
    }
}
