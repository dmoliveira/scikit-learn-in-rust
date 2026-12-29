//! Gaussian latent factors with feature-specific observation noise.
use super::{mean, polar, project};
use crate::{
    Axis, Matrix, Result, Vector, check, csr::Features, decomposition::decompose, mt19937::Mt19937,
};
use nalgebra::DMatrix;
use std::f64::consts::TAU;

const SMALL: f64 = 1e-12;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum FactorSolver {
    Exact,
    /// Ten oversamples, with QR-normalized power iterations.
    Randomized {
        iterated_power: usize,
        seed: u32,
    },
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum FactorRotation {
    Varimax,
    Quartimax,
}

/// Maximum-likelihood factor analysis. Zero components fits a diagonal
/// Gaussian; `None` retains as many axes as the thin SVD provides.
#[derive(Clone, Debug)]
pub struct FactorAnalysis {
    pub n_components: Option<usize>,
    pub tol: f64,
    pub max_iter: usize,
    pub noise_variance_init: Option<Vector>,
    pub solver: FactorSolver,
    pub rotation: Option<FactorRotation>,
}

impl Default for FactorAnalysis {
    fn default() -> Self {
        Self {
            n_components: None,
            tol: 0.01,
            max_iter: 1000,
            noise_variance_init: None,
            solver: FactorSolver::Randomized {
                iterated_power: 3,
                seed: 0,
            },
            rotation: None,
        }
    }
}

/// Stores the loading matrix W and a k-by-p posterior map. Full p-by-p
/// covariance and precision matrices are only built on explicit request.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct FactorModel {
    mean: Vector,
    components: Matrix,
    noise: Vector,
    #[cfg_attr(feature = "serde", serde(skip))]
    posterior: Matrix,
    #[cfg_attr(feature = "serde", serde(skip))]
    log_normalizer: f64,
    loglike: Vec<f64>,
    pub converged: bool,
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for FactorModel {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        use serde::de::Error;
        #[derive(serde::Deserialize)]
        #[serde(rename = "FactorModel", deny_unknown_fields)]
        struct State {
            mean: Vector,
            #[serde(deserialize_with = "crate::matrix_state::read")]
            components: Matrix,
            noise: Vector,
            loglike: Vec<f64>,
            converged: bool,
        }
        let s = State::deserialize(d)?;
        let (k, p) = s.components.dim();
        // Zero factors represent a diagonal Gaussian, with an empty posterior.
        if p == 0
            || k > p
            || s.mean.len() != p
            || s.noise.len() != p
            || s.loglike.is_empty()
            || (s.converged && s.loglike.len() < 2)
            || s.mean
                .iter()
                .chain(&s.components)
                .chain(&s.loglike)
                .any(|v| !v.is_finite())
            || s.noise.iter().any(|&v| !v.is_finite() || v <= 0.)
        {
            return Err(D::Error::custom("invalid Gaussian factor state"));
        }
        Self::from_loadings(s.mean, s.components, s.noise, s.loglike, s.converged)
            .map_err(D::Error::custom)
    }
}

// If X = Q R then X D⁻¹ and R D⁻¹ share every right singular vector
// and singular value, even as D changes at each noise update. Stack the
// previous R with one more block so tall inputs need only bounded scratch.
fn design(x: &Matrix, center: &Vector, exact: bool) -> Result<DMatrix<f64>> {
    let (n, p) = x.dim();
    let root = (n as f64).sqrt();
    let compress = n > 2 * p && (exact || p <= 256);
    let batch = if compress { (262144 / p).max(2 * p) } else { n };
    let mut r = DMatrix::zeros(0, p);
    for rows in x.axis_chunks_iter(Axis(0), batch) {
        let a = DMatrix::from_fn(r.nrows() + rows.nrows(), p, |i, j| {
            if i < r.nrows() {
                r[(i, j)]
            } else {
                (rows[[i - r.nrows(), j]] - center[j]) / root
            }
        });
        if a.iter().any(|v| !v.is_finite()) {
            return Err("nonfinite factor design; rescale features");
        }
        r = if compress { a.qr().unpack_r() } else { a };
    }
    Ok(r)
}

// Return the singular system and the Gaussian quadratic in noise-scaled
// coordinates. A retained direction has fitted variance max(1, s²): when
// its loading is clipped, it contributes its observed energy s², even at 0.
fn spectrum(
    mut a: DMatrix<f64>,
    k: usize,
    power: Option<usize>,
    rng: &mut Mt19937,
) -> Result<(Vector, DMatrix<f64>, f64)> {
    let (n, p) = a.shape();
    if k == 0 {
        return Ok((Vector::zeros(0), DMatrix::zeros(0, p), a.norm_squared()));
    }
    let Some(power) = power else {
        let (s, vt) = decompose(a)?;
        let quadratic = s
            .iter()
            .enumerate()
            .map(|(i, v)| if i < k && *v > 1. { 1. } else { v * v })
            .sum();
        return Ok((s, vt, quadratic));
    };
    if !a.norm_squared().is_finite() {
        return Err("factor variance overflow");
    }
    let l = k + 10;
    let probes = Matrix::from_shape_fn((n.min(p), l), |_| rng.normal());
    let mut q = DMatrix::from_fn(probes.nrows(), l, |i, j| probes[[i, j]]);
    let (s, vt) = if n >= p {
        for _ in 0..power {
            let left = (&a * &q).qr().q();
            q = a.tr_mul(&left).qr().q();
        }
        let left = (&a * q).qr().q();
        decompose(left.tr_mul(&a))?
    } else {
        for _ in 0..power {
            let right = a.tr_mul(&q).qr().q();
            q = (&a * right).qr().q();
        }
        let right = a.tr_mul(&q).qr().q();
        let (s, core) = decompose(&a * &right)?;
        (s, core.rows(0, k) * right.transpose())
    };
    // A range finder can miss part of the energy along a retained axis.
    // Measure it on the whole design. Form the residual in place to avoid
    // subtracting two large, nearly equal squared norms.
    let axes = vt.rows(0, k);
    let projected = &a * axes.transpose();
    a.gemm(-1., &projected, &axes, 1.);
    let mut quadratic = a.norm_squared();
    for i in 0..k {
        quadratic += projected.column(i).norm_squared() / (s[i] * s[i]).max(1.);
    }
    Ok((s, vt, quadratic))
}

fn rotate(w: Matrix, rotation: FactorRotation) -> Result<Matrix> {
    if w.nrows() <= 1 {
        return Ok(w);
    }
    let mut r = Matrix::eye(w.nrows());
    let mut last = 0.;
    for _ in 0..100 {
        let mut gradient = r.t().dot(&w);
        for mut row in gradient.rows_mut() {
            let correction = match rotation {
                FactorRotation::Varimax => row.dot(&row) / row.len() as f64,
                FactorRotation::Quartimax => 0.,
            };
            row.mapv_inplace(|v| v * (v * v - correction));
        }
        let (next, value) = polar(&w.dot(&gradient.t()))?;
        r = next;
        if value == 0. || value < last * (1. + 1e-6) {
            break;
        }
        last = value;
    }
    Ok(r.t().dot(&w))
}

impl FactorAnalysis {
    pub fn new(k: usize) -> Self {
        Self {
            n_components: Some(k),
            ..Default::default()
        }
    }

    pub fn fit(&self, x: &Matrix) -> Result<FactorModel> {
        let center = mean(x)?;
        let (n, p) = x.dim();
        let k = self.n_components.unwrap_or(n.min(p));
        if k > n.min(p) || self.max_iter == 0 || !self.tol.is_finite() || self.tol < 0. {
            return Err("invalid factor count or stopping options");
        }
        let mut noise = self
            .noise_variance_init
            .clone()
            .unwrap_or_else(|| Vector::ones(p));
        if noise.len() != p || noise.iter().any(|v| !v.is_finite() || *v <= 0.) {
            return Err("expected one positive finite noise variance per feature");
        }
        let (power, seed) = match self.solver {
            FactorSolver::Randomized {
                iterated_power,
                seed,
            } if k + 10 < n.min(p) => (Some(iterated_power), seed),
            _ => (None, 0),
        };
        let mut rng = Mt19937::new(seed);
        let base = design(x, &center, power.is_none())?;
        let variance = Vector::from_shape_fn(p, |j| base.column(j).norm_squared());
        let mut w = Matrix::zeros((k, p));
        let mut loglike = Vec::new();
        let mut converged = false;
        for iteration in 0..self.max_iter {
            let scale = noise.mapv(f64::sqrt);
            let a = DMatrix::from_fn(base.nrows(), p, |i, j| base[(i, j)] / scale[j]);
            let (s, vt, quadratic) = spectrum(a, k, power, &mut rng)?;
            let mut cost =
                p as f64 * TAU.ln() + quadratic + noise.iter().map(|v| v.ln()).sum::<f64>();
            for i in 0..k {
                let value = s[i] * s[i];
                cost += value.max(1.).ln();
                let amplitude = (value - 1.).max(0.).sqrt();
                for j in 0..p {
                    w[[i, j]] = amplitude * vt[(i, j)] * scale[j];
                }
            }
            let ll = -0.5 * n as f64 * cost;
            if !ll.is_finite() {
                return Err("nonfinite factor likelihood; rescale observations");
            }
            converged = loglike
                .last()
                .is_some_and(|previous| ll - previous < self.tol);
            loglike.push(ll);
            // The noise update belongs to the next set of loadings. Always
            // return the parameters that produced the last history entry.
            if converged || iteration + 1 == self.max_iter {
                break;
            }
            for j in 0..p {
                let col = w.column(j);
                noise[j] = (variance[j] - col.dot(&col)).max(SMALL);
            }
        }
        if let Some(rotation) = self.rotation {
            w = rotate(w, rotation)?;
        }
        FactorModel::from_loadings(center, w, noise, loglike, converged)
    }
}

impl FactorModel {
    fn from_loadings(
        center: Vector,
        w: Matrix,
        noise: Vector,
        loglike: Vec<f64>,
        converged: bool,
    ) -> Result<Self> {
        let (k, p) = w.dim();
        // M = I + W Ψ⁻¹ Wᵀ. Its Cholesky factor gives both the posterior
        // map M⁻¹ W Ψ⁻¹ and log|Σ| = log|Ψ| + log|M|.
        let mut posterior = &w / &noise;
        let mut logdet = noise.iter().map(|v| v.ln()).sum::<f64>();
        if k > 0 {
            let mut gram = posterior.dot(&w.t());
            gram.diag_mut().mapv_inplace(|v| v + 1.);
            let chol = DMatrix::from_fn(k, k, |i, j| gram[[i, j]])
                .cholesky()
                .ok_or("singular factor posterior")?;
            logdet += chol.ln_determinant();
            let map = chol.solve(&DMatrix::from_fn(k, p, |i, j| posterior[[i, j]]));
            posterior = Matrix::from_shape_fn((k, p), |(i, j)| map[(i, j)]);
            check(&posterior, p)?;
        }
        if !logdet.is_finite() {
            return Err("nonfinite factor determinant");
        }
        Ok(FactorModel {
            mean: center,
            components: w,
            noise,
            posterior,
            log_normalizer: p as f64 * TAU.ln() + logdet,
            loglike,
            converged,
        })
    }

    pub fn components(&self) -> &Matrix {
        &self.components
    }
    pub fn mean(&self) -> &Vector {
        &self.mean
    }
    pub fn noise_variance(&self) -> &Vector {
        &self.noise
    }
    /// Total training log likelihood at each evaluated set of parameters.
    pub fn loglike(&self) -> &[f64] {
        &self.loglike
    }
    pub fn n_iter(&self) -> usize {
        self.loglike.len()
    }

    /// Posterior means of the latent factors.
    pub fn transform<'a>(&self, x: impl Into<Features<'a>>) -> Result<Matrix> {
        project(x.into(), &self.mean, &self.posterior)
    }

    /// Conditional signal given the factors, without observation noise.
    pub fn inverse_transform(&self, z: &Matrix) -> Result<Matrix> {
        if z.nrows() == 0 || z.ncols() != self.components.nrows() {
            return Err("factor count mismatch");
        }
        let out = z.dot(&self.components) + &self.mean;
        check(&out, self.mean.len())?;
        Ok(out)
    }

    pub fn get_covariance(&self) -> Matrix {
        let mut out = self.components.t().dot(&self.components);
        out.diag_mut().scaled_add(1., &self.noise);
        out
    }

    pub fn get_precision(&self) -> Matrix {
        let mut out = -self.posterior.t().dot(&(&self.components / &self.noise));
        out.diag_mut().scaled_add(1., &self.noise.mapv(f64::recip));
        out
    }

    /// Evaluate the Gaussian quadratic as ‖z‖² + ‖x−μ−zW‖²_{Ψ⁻¹} at
    /// the posterior mean. Both terms stay nonnegative even for tiny noise.
    pub fn score_samples(&self, x: &Matrix) -> Result<Vector> {
        check(x, self.mean.len())?;
        let mut scores = Vector::zeros(x.nrows());
        let block = (131072 / x.ncols()).max(1);
        for (rows, mut out) in x
            .axis_chunks_iter(Axis(0), block)
            .zip(scores.axis_chunks_iter_mut(Axis(0), block))
        {
            let mut residual = &rows - &self.mean;
            let z = residual.dot(&self.posterior.t());
            if z.ncols() > 0 {
                ndarray::linalg::general_mat_mul(-1., &z, &self.components, 1., &mut residual);
            }
            for (i, value) in out.iter_mut().enumerate() {
                let error: f64 = residual
                    .row(i)
                    .iter()
                    .zip(&self.noise)
                    .map(|(v, s)| v * v / s)
                    .sum();
                *value = -0.5 * (self.log_normalizer + z.row(i).dot(&z.row(i)) + error);
                if !value.is_finite() {
                    return Err("factor score overflow");
                }
            }
        }
        Ok(scores)
    }
    pub fn score(&self, x: &Matrix) -> Result<f64> {
        Ok(self.score_samples(x)?.mean().unwrap())
    }
}
