//! Evidence maximization for Gaussian linear regression. The response noise
//! has precision alpha; lambda is the prior precision of each coefficient.
use super::LinearModel;
use crate::{
    Axis, Matrix, Result, Vector,
    sample_weight::{self, Rules},
    supervised,
};
use nalgebra::{DMatrix, DVector, Dyn, linalg::SVD};
use rayon::prelude::*;

mod ard;
pub use ard::ARDRegression;

/// Common convergence settings and Gamma hyperpriors. The `_1` parameters
/// are shapes; the `_2` parameters are rates.
#[derive(Clone, Copy, Debug)]
pub struct BayesianOptions {
    pub max_iter: usize,
    pub tol: f64,
    pub fit_intercept: bool,
    pub compute_score: bool,
    pub alpha_1: f64,
    pub alpha_2: f64,
    pub lambda_1: f64,
    pub lambda_2: f64,
}

impl Default for BayesianOptions {
    fn default() -> Self {
        Self {
            max_iter: 300,
            tol: 1e-3,
            fit_intercept: true,
            compute_score: false,
            alpha_1: 1e-6,
            alpha_2: 1e-6,
            lambda_1: 1e-6,
            lambda_2: 1e-6,
        }
    }
}

/// Learn one shared shrinkage strength. All updates reuse a thin SVD.
/// Fitting does not allocate a square feature matrix for wide data.
#[derive(Clone, Copy, Debug, Default)]
pub struct BayesianRidge {
    pub options: BayesianOptions,
    pub alpha_init: Option<f64>,
    pub lambda_init: Option<f64>,
}

/// Without a prior term the covariance is `rootᵀ root`.
struct Posterior {
    root: DMatrix<f64>,
    prior: Option<WidePrior>,
}

enum WidePrior {
    /// ARD's Woodbury correction to a diagonal prior.
    Ard(DVector<f64>),
    /// For wide Ridge, `root` holds unscaled rows of Vᵀ. Store standard
    /// deviations separately inside and outside this orthonormal basis.
    Ridge { along: DVector<f64>, outside: f64 },
}

// For P = I - V Vᵀ, the covariance is V diag(along²) Vᵀ + outside² PᵀP.
// P is an orthogonal projector. Its small diagonal entries need the
// squared residual, not 1 - ||Vᵀ e_j||², which can round to zero.
fn wide_covariance(vt: &DMatrix<f64>, along: &DVector<f64>, outside: f64) -> Matrix {
    let mut p = -vt.tr_mul(vt);
    for j in 0..p.ncols() {
        p[(j, j)] += 1.;
    }
    let mut observed = vt.clone();
    for (mut row, &sd) in observed.row_iter_mut().zip(along) {
        row.scale_mut(sd);
    }
    Matrix::from_shape_fn(p.shape(), |(i, j)| {
        // Only O(n) columns can have more than half their norm in the
        // n-dimensional basis. Avoid a cubic product in the feature count.
        let null = if p[(i, i)] < 0.5 && p[(j, j)] < 0.5 {
            p.column(i).dot(&p.column(j))
        } else {
            p[(i, j)]
        };
        observed.column(i).dot(&observed.column(j)) + outside * (outside * null)
    })
}

pub struct BayesianFit {
    pub model: LinearModel,
    pub alpha: f64,
    /// One precision for Bayesian ridge; one per original feature for ARD.
    pub lambda: Vector,
    pub n_iter: usize,
    /// Optional scikit-learn evidence trace. Bayesian ridge includes a final
    /// evaluation after the last precision update, using the previous
    /// coefficient penalty and the refitted residual (1.10 convention).
    pub scores: Vec<f64>,
    offset: Vector,
    active: Vec<usize>,
    posterior: Posterior,
}

impl std::ops::Deref for BayesianFit {
    type Target = LinearModel;
    fn deref(&self) -> &LinearModel {
        &self.model
    }
}

impl BayesianFit {
    pub fn active_features(&self) -> &[usize] {
        &self.active
    }
    pub fn x_offset(&self) -> &Vector {
        &self.offset
    }

    /// Materialize the square posterior covariance in active feature order.
    pub fn covariance(&self) -> Matrix {
        let Posterior { root, prior } = &self.posterior;
        if let Some(WidePrior::Ridge { along, outside }) = prior {
            return wide_covariance(root, along, *outside);
        }
        let cov = root.tr_mul(root);
        Matrix::from_shape_fn(cov.shape(), |(i, j)| match prior {
            None => cov[(i, j)],
            Some(WidePrior::Ard(v)) if i == j => (v[i] - cov[(i, i)]).max(0.),
            Some(_) => -cov[(i, j)],
        })
    }

    /// Predictive standard deviation includes observation noise. A query
    /// at the training mean has variance exactly `1 / alpha`.
    pub fn predict_with_std(&self, x: &Matrix) -> Result<(Vector, Vector)> {
        let mean = self.predict(x)?;
        let Posterior { root, prior } = &self.posterior;
        let mut std = Vector::zeros(x.nrows());
        std.axis_iter_mut(Axis(0))
            .into_par_iter()
            .with_min_len(64)
            .enumerate()
            .try_for_each_init(
                || {
                    (
                        DVector::zeros(self.active.len()),
                        DVector::zeros(root.nrows()),
                    )
                },
                |(q, t), (i, mut s)| {
                    for (k, &j) in self.active.iter().enumerate() {
                        q[k] = x[[i, j]] - self.offset[j];
                    }
                    t.gemv(1., root, q, 0.);
                    let uncertainty = match prior {
                        Some(WidePrior::Ridge { along, outside }) => {
                            // Work with the residual vector before squaring:
                            // two nearly equal squared norms can lose the
                            // entire uncertainty in an observed direction.
                            for (value, col) in q.iter_mut().zip(root.column_iter()) {
                                *value = (*value - col.dot(t)) * outside;
                            }
                            t.component_mul_assign(along);
                            q.norm_squared() + t.norm_squared()
                        }
                        Some(WidePrior::Ard(d)) => {
                            q.iter().zip(d).map(|(&a, &b)| a * a * b).sum::<f64>()
                                - t.norm_squared()
                        }
                        None => t.norm_squared(),
                    };
                    if !mean[i].is_finite() || !uncertainty.is_finite() {
                        return Err("prediction overflow; rescale features");
                    }
                    s[()] = (self.alpha.recip() + uncertainty.max(0.)).sqrt();
                    Ok(())
                },
            )?;
        Ok((mean, std))
    }
}

struct Design {
    x: DMatrix<f64>,
    y: DVector<f64>,
    mx: Vector,
    my: f64,
    mass: f64,
    alpha: f64,
}

fn precision(x: f64) -> Result<f64> {
    if x.is_finite() && x > 0. && x.recip().is_finite() {
        Ok(x)
    } else {
        Err("expected a positive finite precision; check priors and scaling")
    }
}

impl BayesianOptions {
    fn prepare(&self, x: &Matrix, y: &Vector, weights: Option<&Vector>) -> Result<Design> {
        supervised(x, y)?;
        if self.max_iter == 0
            || [
                self.tol,
                self.alpha_1,
                self.alpha_2,
                self.lambda_1,
                self.lambda_2,
            ]
            .iter()
            .any(|&v| !v.is_finite() || v < 0.)
        {
            return Err("expected positive max_iter and finite nonnegative tolerance and priors");
        }
        let (n, p) = x.dim();
        let mut mass = sample_weight::check(weights, n, Rules::FINITE_MASS)?;
        // Validate even excluded rows above. Remove them before computing
        // any moments, centered differences or the shape of the thin SVD.
        let (kept_x, kept_y);
        let (x, y, w) = if let Some(weights) = weights
            && weights.iter().any(|&v| v == 0.)
        {
            let rows: Vec<_> = (0..n).filter(|&i| weights[i] > 0.).collect();
            kept_x = x.select(Axis(0), &rows);
            kept_y = y.select(Axis(0), &rows);
            let kept_w = weights.select(Axis(0), &rows);
            // Use the same summation order as fitting the active rows alone.
            mass = sample_weight::check(Some(&kept_w), rows.len(), Rules::FINITE_MASS)?;
            (&kept_x, &kept_y, kept_w)
        } else {
            (x, y, weights.cloned().unwrap_or_else(|| Vector::ones(n)))
        };
        let n = x.nrows();
        let mean = w.dot(y) / mass;
        let variance = w
            .iter()
            .zip(y)
            .map(|(&a, &b)| a * (b - mean).powi(2))
            .sum::<f64>()
            / mass;
        let alpha = precision((variance + f64::EPSILON).recip())?;
        let (mx, my) = if self.fit_intercept {
            (x.t().dot(&w) / mass, mean)
        } else {
            (Vector::zeros(p), 0.)
        };
        let scale = w.mapv_into(f64::sqrt);
        let x = DMatrix::from_fn(n, p, |i, j| scale[i] * (x[[i, j]] - mx[j]));
        let y = DVector::from_fn(n, |i, _| scale[i] * (y[i] - my));
        if x.iter().chain(y.iter()).any(|v| !v.is_finite()) {
            return Err("weighted centering overflow");
        }
        Ok(Design {
            x,
            y,
            mx,
            my,
            mass,
            alpha,
        })
    }
}

fn change(a: &DVector<f64>, b: &DVector<f64>) -> f64 {
    a.iter().zip(b).map(|(a, b)| (a - b).abs()).sum()
}

type ThinSvd = SVD<f64, Dyn, Dyn>;

// Check the original design, including directions absent from the response.
// Reconstruct in blocks so a wide fit needs only a small scratch matrix.
fn reconstructs(x: &DMatrix<f64>, svd: &ThinSvd, tolerance: f64) -> bool {
    let u = svd.u.as_ref().unwrap();
    let vt = svd.v_t.as_ref().unwrap();
    for start in (0..x.ncols()).step_by(32) {
        let width = 32.min(x.ncols() - start);
        let mut block = vt.columns(start, width).into_owned();
        for (mut row, &s) in block.row_iter_mut().zip(&svd.singular_values) {
            row.scale_mut(s);
        }
        let difference = u * block - x.columns(start, width);
        if !difference.iter().all(|v| v.abs() <= tolerance) {
            return false;
        }
    }
    true
}

// Bidiagonal deflation near a zero can corrupt even the large singular
// directions. Keep an accurate decomposition, including any tiny values:
// shrinkage can still give those directions substantial weight.
fn ridge_svd(x: DMatrix<f64>) -> Result<ThinSvd> {
    let factor = |a: DMatrix<f64>| {
        a.try_svd(true, true, 5. * f64::EPSILON, 10_000)
            .ok_or("SVD did not converge")
    };
    let svd = factor(x.clone())?;
    let scale = svd.singular_values.max();
    let roundoff = f64::EPSILON * x.nrows().max(x.ncols()) as f64 * scale;
    if scale == 0. || svd.singular_values.min() > roundoff || reconstructs(&x, &svd, 16. * roundoff)
    {
        return Ok(svd);
    }
    drop(svd);
    // As in dense least squares, isolate the numerical null space with
    // pivoted QR before retrying. Reintroduce the omitted directions at
    // their prior variance, including for a square or tall input.
    let (q, mut r, permutation) = x.col_piv_qr().unpack();
    let last = (0..r.nrows())
        .rfind(|&i| r.row(i).amax() > roundoff)
        .ok_or("unresolved Bayesian design rank")?;
    r.resize_vertically_mut(last + 1, 0.);
    permutation.inv_permute_columns(&mut r);
    let mut reduced = factor(r.clone())?;
    if !reconstructs(&r, &reduced, 16. * roundoff) {
        return Err("inaccurate Bayesian design SVD");
    }
    reduced.u = Some(q.columns(0, r.nrows()) * reduced.u.take().unwrap());
    Ok(reduced)
}

impl BayesianRidge {
    pub fn fit(&self, x: &Matrix, y: &Vector) -> Result<BayesianFit> {
        self.train(self.options.prepare(x, y, None)?)
    }
    pub fn fit_with_sample_weight(
        &self,
        x: &Matrix,
        y: &Vector,
        w: &Vector,
    ) -> Result<BayesianFit> {
        self.train(self.options.prepare(x, y, Some(w))?)
    }
    fn train(&self, data: Design) -> Result<BayesianFit> {
        let Design {
            x,
            y,
            mx,
            my,
            mass,
            alpha,
        } = data;
        let cfg = self.options;
        let p = x.ncols();
        let mut alpha = precision(self.alpha_init.unwrap_or(alpha))?;
        let mut lambda = precision(self.lambda_init.unwrap_or(1.))?;
        let svd = ridge_svd(x)?;
        let (u, vt, s) = (svd.u.unwrap(), svd.v_t.unwrap(), svd.singular_values);
        let response = u.tr_mul(&y);
        // The part of y outside the column space is unaffected by shrinkage.
        let residual = (y - &u * &response).norm_squared();
        let spectrum = s.component_mul(&s);
        let mut scores = vec![];
        let mut previous = DVector::zeros(p);
        let mut n_iter = 0;
        let mut stop = false;
        // Always solve once more with the final updated precisions.
        let (coef, denom) = loop {
            let denom = spectrum.map(|v| lambda + alpha * v);
            let coef = vt.tr_mul(&DVector::from_fn(s.len(), |j, _| {
                s[j] * response[j] * (alpha / denom[j])
            }));
            let sse = residual
                + (0..s.len())
                    .map(|j| (response[j] * (lambda / denom[j])).powi(2))
                    .sum::<f64>();
            let norm = coef.norm_squared();
            if !sse.is_finite() || !norm.is_finite() || denom.iter().any(|v| !v.is_finite()) {
                return Err("non-finite Bayesian update; rescale features");
            }
            if cfg.compute_score {
                // The p-r null-space factors cancel in p*log(lambda)+log|Sigma|.
                let complexity = denom.iter().map(|v| lambda.ln() - v.ln()).sum::<f64>();
                let penalty = if stop || n_iter == cfg.max_iter {
                    previous.norm_squared()
                } else {
                    norm
                };
                scores.push(
                    cfg.lambda_1 * lambda.ln() - cfg.lambda_2 * lambda + cfg.alpha_1 * alpha.ln()
                        - cfg.alpha_2 * alpha
                        + 0.5
                            * (complexity + mass * (alpha.ln() - std::f64::consts::TAU.ln())
                                - alpha * sse
                                - lambda * penalty),
                );
            }
            if stop || n_iter == cfg.max_iter {
                break (coef, denom);
            }
            let gamma = spectrum
                .iter()
                .zip(&denom)
                .map(|(v, d)| alpha * v / d)
                .sum::<f64>();
            lambda = precision((gamma + 2. * cfg.lambda_1) / (norm + 2. * cfg.lambda_2))?;
            alpha = precision((mass - gamma + 2. * cfg.alpha_1) / (sse + 2. * cfg.alpha_2))?;
            stop = n_iter > 0 && change(&coef, &previous) < cfg.tol;
            n_iter += 1;
            previous = coef;
        };
        let mut root = vt;
        let prior = if root.nrows() < p {
            Some(WidePrior::Ridge {
                along: denom.map(|d| d.sqrt().recip()),
                outside: lambda.sqrt().recip(),
            })
        } else {
            for (j, mut row) in root.row_iter_mut().enumerate() {
                row.scale_mut(denom[j].sqrt().recip());
            }
            None
        };
        let coef = Vector::from_iter(coef.iter().copied());
        let intercept = my - mx.dot(&coef);
        if !intercept.is_finite() {
            return Err("intercept overflow");
        }
        Ok(BayesianFit {
            model: LinearModel { coef, intercept },
            alpha,
            lambda: Vector::from_elem(1, lambda),
            n_iter,
            scores,
            offset: mx,
            active: (0..p).collect(),
            posterior: Posterior { root, prior },
        })
    }
}
