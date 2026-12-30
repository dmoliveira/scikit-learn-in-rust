//! Concomitant Huber regression. Profile the positive scale out of the
//! objective, so the quasi-Newton search only needs unconstrained slopes
//! and an optional intercept.
use super::{LinearModel, median, validate};
use crate::{Result, Vector, csr::Features, lbfgs};

const MIN_SCALE: f64 = 10. * f64::EPSILON;

/// Robust regression with a fitted noise scale. Residuals larger than
/// `epsilon * scale` contribute linear rather than quadratic loss.
#[derive(Clone, Copy, Debug)]
pub struct HuberRegressor {
    pub epsilon: f64,
    /// L2 penalty on slopes, added to the **sum** of weighted losses.
    pub alpha: f64,
    pub fit_intercept: bool,
    pub max_iter: usize,
    pub tol: f64,
}

impl Default for HuberRegressor {
    fn default() -> Self {
        Self {
            epsilon: 1.35,
            alpha: 1e-4,
            fit_intercept: true,
            max_iter: 100,
            tol: 1e-5,
        }
    }
}

#[derive(Debug)]
pub struct HuberFit {
    pub model: LinearModel,
    pub scale: f64,
    pub outliers: Vec<bool>,
    pub n_iter: usize,
    pub loss: f64,
    pub gradient_norm: f64,
    pub converged: bool,
}

impl std::ops::Deref for HuberFit {
    type Target = LinearModel;
    fn deref(&self) -> &LinearModel {
        &self.model
    }
}

// At t = epsilon * scale the scale equation is
//   sum w_i min((r_i/t)^2, 1) = sum w_i / epsilon².
// Median partitioning discards half the remaining breakpoints each pass.
// Keep the left sum of squares in units of its last pivot to avoid squaring
// huge residuals; the right side contributes only its weight.
fn scale(mut pairs: &mut [(f64, f64)], mass: f64, epsilon: f64) -> f64 {
    if epsilon == 1. {
        return MIN_SCALE;
    }
    let mut needed = mass / epsilon / epsilon;
    let (mut unit, mut sum) = (0., 0.);
    while !pairs.is_empty() {
        let (left, pivot, right) =
            pairs.select_nth_unstable_by(pairs.len() / 2, |a, b| a.0.total_cmp(&b.0));
        let (t, w) = *pivot;
        if t == 0. {
            pairs = right;
            continue;
        }
        let smaller =
            sum * (unit / t).powi(2) + left.iter().map(|&(r, w)| w * (r / t).powi(2)).sum::<f64>();
        let larger = w + right.iter().map(|&(_, w)| w).sum::<f64>();
        if smaller + larger >= needed {
            sum = smaller + w;
            unit = t;
            pairs = right;
        } else {
            needed -= larger;
            pairs = left;
        }
    }
    if unit == 0. {
        return MIN_SCALE;
    }
    (unit * (sum / needed).sqrt() / epsilon).max(MIN_SCALE)
}

impl HuberRegressor {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn with_epsilon(mut self, v: f64) -> Self {
        self.epsilon = v;
        self
    }
    pub fn with_alpha(mut self, v: f64) -> Self {
        self.alpha = v;
        self
    }
    pub fn with_fit_intercept(mut self, v: bool) -> Self {
        self.fit_intercept = v;
        self
    }
    pub fn with_max_iter(mut self, v: usize) -> Self {
        self.max_iter = v;
        self
    }
    pub fn with_tol(mut self, v: f64) -> Self {
        self.tol = v;
        self
    }

    pub fn fit<'a>(&self, x: impl Into<Features<'a>>, y: &Vector) -> Result<HuberFit> {
        self.fit_from(x, y, None, None)
    }
    pub fn fit_with_sample_weight<'a>(
        &self,
        x: impl Into<Features<'a>>,
        y: &Vector,
        w: &Vector,
    ) -> Result<HuberFit> {
        self.fit_from(x, y, Some(w), None)
    }
    /// Start from a previous linear fit. The scale is re-estimated at
    /// every trial, including the starting point.
    pub fn fit_from<'a>(
        &self,
        x: impl Into<Features<'a>>,
        y: &Vector,
        weights: Option<&Vector>,
        start: Option<&LinearModel>,
    ) -> Result<HuberFit> {
        let x = x.into();
        x.validate(|_| true)?;
        let (n, p) = x.shape();
        let mass = validate(n, y, weights)?;
        let eps = self.epsilon;
        if eps < 1.
            || !(eps * eps).is_finite()
            || self.alpha < 0.
            || !self.alpha.is_finite()
            || self.max_iter == 0
            || self.tol <= 0.
            || !self.tol.is_finite()
        {
            return Err("require epsilon >= 1, alpha >= 0 and positive max_iter and tol");
        }
        let weight = |i: usize| weights.map_or(1., |w| w[i]);
        let mut params = vec![0.; super::super::parameter_count(p, self.fit_intercept, 1)?];
        if let Some(m) = start {
            if m.coef.len() != p {
                return Err("warm start feature count mismatch");
            }
            for (a, &b) in params.iter_mut().zip(&m.coef) {
                *a = b;
            }
            if self.fit_intercept {
                params[p] = m.intercept;
            }
        } else if self.fit_intercept {
            let mut values: Vec<_> = (0..n).filter(|&i| weight(i) > 0.).map(|i| y[i]).collect();
            params[p] = median(&mut values);
        }
        let mut residual = vec![0.; n];
        let mut pairs = Vec::with_capacity(n);
        let mut evaluate = |w: &[f64], g: &mut [f64]| {
            let bias = w.get(p).copied().unwrap_or(0.);
            pairs.clear();
            for (i, r) in residual.iter_mut().enumerate() {
                if weight(i) == 0. {
                    continue;
                }
                let mut pred = 0.;
                x.visit(i, |j, v| pred += v * w[j]);
                *r = pred + (bias - y[i]);
                if !r.is_finite() {
                    return f64::INFINITY;
                }
                pairs.push((r.abs(), weight(i)));
            }
            let sigma = scale(&mut pairs, mass, eps);
            let mut loss = mass * sigma;
            let mut correction = 0.;
            for (i, &r) in residual.iter().enumerate() {
                let a = weight(i);
                if a == 0. {
                    continue;
                }
                // At the optimal scale, its derivative vanishes. The clipped
                // standardized residual is half the prediction derivative.
                let z = (r / sigma).clamp(-eps, eps);
                let term = a * z * (r + (r - sigma * z)) - correction;
                let next = loss + term;
                correction = (next - loss) - term;
                loss = next;
                let slope = 2. * a * z;
                x.visit(i, |j, v| g[j] += v * slope);
                if self.fit_intercept {
                    g[p] += slope;
                }
            }
            for (derivative, &v) in g.iter_mut().zip(&w[..p]) {
                *derivative += 2. * self.alpha * v;
                loss += self.alpha * v * v;
            }
            loss
        };
        let result = lbfgs::minimize(params, self.max_iter, self.tol, &mut evaluate)?;
        let mut params = result.params;
        let intercept = if self.fit_intercept {
            params.pop().unwrap()
        } else {
            0.
        };
        let model = LinearModel {
            coef: Vector::from_vec(params),
            intercept,
        };
        // Recompute on the accepted iterate: the last line-search probe
        // may have been rejected. Report even the zero-weight rows.
        let errors = model.predict(x)? - y;
        pairs.clear();
        pairs.extend(
            errors
                .iter()
                .enumerate()
                .filter(|(i, _)| weight(*i) > 0.)
                .map(|(i, v)| (v.abs(), weight(i))),
        );
        let sigma = scale(&mut pairs, mass, eps);
        let outliers = errors.iter().map(|r| r.abs() > eps * sigma).collect();
        Ok(HuberFit {
            model,
            scale: sigma,
            outliers,
            n_iter: result.iterations,
            loss: result.loss,
            gradient_norm: result.gradient_norm,
            converged: result.gradient_norm <= self.tol,
        })
    }
}
