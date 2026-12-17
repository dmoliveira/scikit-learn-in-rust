//! Generalized linear models with variance proportional to `mean^power`.
//! Fit the weighted average half deviance plus an elastic-net penalty.
//! Nonzero weights must share one sign with a finite, nonzero total.
//! Reversing every sign leaves the objective and the D² score unchanged.
use super::LinearModel;
use crate::{
    Result, Vector,
    csr::Features,
    lbfgs,
    metrics::deviance::{Targets, relative_slope, weighted_half},
};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Link {
    /// Identity for nonpositive powers, log otherwise.
    #[default]
    Auto,
    Identity,
    Log,
}

/// Only slopes are penalized. `l1_ratio = 0` selects ordinary L-BFGS;
/// positive L1 strength selects the orthant-wise variant.
#[derive(Clone, Copy, Debug)]
pub struct GlmOptions {
    pub alpha: f64,
    pub l1_ratio: f64,
    pub fit_intercept: bool,
    pub max_iter: usize,
    pub tol: f64,
}
impl Default for GlmOptions {
    fn default() -> Self {
        Self {
            alpha: 1.,
            l1_ratio: 0.,
            fit_intercept: true,
            max_iter: 100,
            tol: 1e-4,
        }
    }
}

/// Counts and nonnegative rates. Log link, power one.
///
/// ```
/// use sklearn_rust::{array,linear_model::PoissonRegressor};
/// let x = array![[0.],[1.],[2.],[3.]];
/// let fit = PoissonRegressor::default().fit(&x, &array![0.,1.,2.,4.])?;
/// assert!(fit.predict(&array![[-1.]])?[0] > 0.);
/// # Ok::<_, sklearn_rust::Error>(())
/// ```
#[derive(Clone, Copy, Debug, Default)]
pub struct PoissonRegressor(pub GlmOptions);

/// Positive responses with variance proportional to the squared mean.
#[derive(Clone, Copy, Debug, Default)]
pub struct GammaRegressor(pub GlmOptions);

/// Power zero is a Gaussian model. Powers between one and two allow
/// a point mass at zero together with positive continuous observations.
#[derive(Clone, Copy, Debug, Default)]
pub struct TweedieRegressor {
    pub power: f64,
    pub link: Link,
    pub options: GlmOptions,
}

#[derive(Debug)]
pub struct GlmFit {
    /// Linear predictor on the link scale, before exponentiation.
    pub model: LinearModel,
    pub power: f64,
    pub link: Link,
    pub n_iter: usize,
    pub converged: bool,
    /// Infinity norm of the minimum-norm subgradient.
    pub gradient_norm: f64,
    pub loss: f64,
}

impl std::ops::Deref for GlmFit {
    type Target = LinearModel;
    fn deref(&self) -> &LinearModel {
        &self.model
    }
}

macro_rules! log_family {
    ($name:ident,$power:literal) => {
        impl $name {
            pub fn new(alpha: f64) -> Self {
                Self(GlmOptions {
                    alpha,
                    ..Default::default()
                })
            }
            pub fn fit<'a>(&self, x: impl Into<Features<'a>>, y: &Vector) -> Result<GlmFit> {
                TweedieRegressor::from(*self).fit(x, y)
            }
            pub fn fit_with_sample_weight<'a>(
                &self,
                x: impl Into<Features<'a>>,
                y: &Vector,
                w: &Vector,
            ) -> Result<GlmFit> {
                TweedieRegressor::from(*self).fit_with_sample_weight(x, y, w)
            }
        }
        impl From<$name> for TweedieRegressor {
            fn from(cfg: $name) -> Self {
                Self {
                    power: $power,
                    link: Link::Log,
                    options: cfg.0,
                }
            }
        }
    };
}
log_family!(PoissonRegressor, 1.);
log_family!(GammaRegressor, 2.);

impl TweedieRegressor {
    pub fn fit<'a>(&self, x: impl Into<Features<'a>>, y: &Vector) -> Result<GlmFit> {
        self.fit_from(x, y, None, None)
    }
    pub fn fit_with_sample_weight<'a>(
        &self,
        x: impl Into<Features<'a>>,
        y: &Vector,
        w: &Vector,
    ) -> Result<GlmFit> {
        self.fit_from(x, y, Some(w), None)
    }
    /// Warm start with slopes and intercept on the link scale. Identity
    /// links at nonzero power need a strictly positive starting prediction.
    pub fn fit_from<'a>(
        &self,
        x: impl Into<Features<'a>>,
        y: &Vector,
        weights: Option<&Vector>,
        start: Option<&LinearModel>,
    ) -> Result<GlmFit> {
        let cfg = self.options;
        let x = x.into();
        let (n, p) = x.shape();
        x.validate(|_| true)?;
        if n != y.len()
            || !cfg.alpha.is_finite()
            || cfg.alpha < 0.
            || !(0.0..=1.).contains(&cfg.l1_ratio)
            || cfg.max_iter == 0
            || !cfg.tol.is_finite()
            || cfg.tol <= 0.
        {
            return Err(
                "expected matching targets, nonnegative alpha, l1_ratio in [0,1] and positive max_iter and tol",
            );
        }
        let targets = Targets::new(y, weights, self.power)?;
        let link = match self.link {
            Link::Auto if self.power > 0. => Link::Log,
            Link::Auto => Link::Identity,
            link => link,
        };
        let mut params = vec![0.; p + usize::from(cfg.fit_intercept)];
        if let Some(initial) = start {
            if initial.coef.len() != p {
                return Err("warm start feature count mismatch");
            }
            for (a, &v) in params.iter_mut().zip(&initial.coef) {
                *a = v;
            }
            if cfg.fit_intercept {
                params[p] = initial.intercept;
            }
        } else if cfg.fit_intercept {
            let mean = targets.mean();
            if (link == Link::Log || self.power != 0.) && mean <= 0. {
                return Err("a positive weighted mean is required for this link and power");
            }
            params[p] = if link == Link::Log { mean.ln() } else { mean };
        } else if link == Link::Identity && self.power != 0. {
            return Err(
                "nonzero power with identity link needs a fitted intercept or positive warm start",
            );
        }
        let l1 = cfg.alpha * cfg.l1_ratio;
        let l2 = cfg.alpha * (1. - cfg.l1_ratio);
        let exponent = f64::from(link == Link::Log) - self.power;
        let solution = lbfgs::minimize_l1(params, cfg.max_iter, cfg.tol, p, l1, |w, g| {
            let mut loss = 0.;
            let mut correction = 0.;
            let bias = w.get(p).copied().unwrap_or(0.);
            for (i, &y) in targets.y.iter().enumerate() {
                let weight = targets.weight(i);
                if weight == 0. {
                    continue;
                }
                let mut eta = bias;
                x.visit(i, |j, value| eta += value * w[j]);
                let mu = if link == Link::Log { eta.exp() } else { eta };
                if !mu.is_finite() || (self.power != 0. && mu <= 0.) {
                    return f64::INFINITY;
                }
                // Compensate rounding in the objective used by line search.
                let term = weighted_half(y, mu, self.power, weight) - correction;
                let next = loss + term;
                correction = (next - loss) - term;
                loss = next;
                // d(half deviance)/dμ = (μ-y) μ^-power. A log link
                // contributes one more factor of μ via the chain rule.
                let slope = match exponent {
                    0. => (mu - y) * weight,
                    -1. => relative_slope(mu - y, mu, weight),
                    1. => (mu - y) * mu * weight,
                    _ => (mu - y) * mu.powf(exponent) * weight,
                };
                x.visit(i, |j, value| g[j] += value * slope);
                if cfg.fit_intercept {
                    g[p] += slope;
                }
            }
            for (grad, &v) in g.iter_mut().zip(&w[..p]) {
                loss += 0.5 * l2 * v * v;
                *grad += l2 * v;
            }
            loss
        })?;
        let mut params = solution.params;
        let intercept = if cfg.fit_intercept {
            params.pop().unwrap()
        } else {
            0.
        };
        Ok(GlmFit {
            model: LinearModel {
                coef: Vector::from_vec(params),
                intercept,
            },
            link,
            power: self.power,
            n_iter: solution.iterations,
            loss: solution.loss,
            gradient_norm: solution.gradient_norm,
            converged: solution.gradient_norm <= cfg.tol,
        })
    }
}

impl GlmFit {
    /// Response means; `model.predict(x)` returns the linear predictor.
    pub fn predict<'a>(&self, x: impl Into<Features<'a>>) -> Result<Vector> {
        let mut out = self.model.predict(x)?;
        if self.link == Link::Log {
            out.mapv_inplace(f64::exp);
        }
        if out
            .iter()
            .any(|v| !v.is_finite() || (self.link == Link::Log && *v == 0.))
        {
            return Err("prediction outside floating-point range");
        }
        Ok(out)
    }
    pub fn score<'a>(&self, x: impl Into<Features<'a>>, y: &Vector) -> Result<f64> {
        Targets::new(y, None, self.power)?.score(&self.predict(x)?)
    }
    pub fn score_with_sample_weight<'a>(
        &self,
        x: impl Into<Features<'a>>,
        y: &Vector,
        w: &Vector,
    ) -> Result<f64> {
        Targets::new(y, Some(w), self.power)?.score(&self.predict(x)?)
    }
}
