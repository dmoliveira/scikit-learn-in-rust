//! Maximum-likelihood Box–Cox and Yeo–Johnson feature transformations.
use crate::{Axis, Matrix, Result, Vector};
use ndarray::ArrayView1;
use rayon::prelude::*;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum PowerMethod {
    #[default]
    YeoJohnson,
    BoxCox,
}

/// Estimate one exponent per column, ignoring missing observations.
/// Box–Cox requires positive observations. Yeo–Johnson accepts both signs.
///
/// ```
/// use sklearn_rust::{array, preprocessing::PowerTransformer};
/// let x = array![[-1.],[0.],[1.],[3.],[25.]];
/// let fit = PowerTransformer::default().fit(&x)?;
/// let z = fit.transform(&x)?;
/// assert!(z.sum().abs() < 1e-10);
/// # Ok::<_, sklearn_rust::Error>(())
/// ```
#[derive(Clone, Copy, Debug)]
pub struct PowerTransformer {
    pub method: PowerMethod,
    pub standardize: bool,
}

impl Default for PowerTransformer {
    fn default() -> Self {
        Self {
            method: PowerMethod::YeoJohnson,
            standardize: true,
        }
    }
}

#[derive(Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct PowerMap {
    method: PowerMethod,
    lambdas: Vector,
    scaling: Scaling,
}

// A raw power has no fitted log origin, location or scale. A tagged
// representation cannot pair a raw transform with stale statistics.
#[derive(Clone)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(deny_unknown_fields)
)]
enum Scaling {
    Raw,
    Standardized {
        shifts: Vector,
        means: Vector,
        scales: Vector,
    },
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for PowerMap {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        use serde::de::Error;
        #[derive(serde::Deserialize)]
        #[serde(rename = "PowerMap", deny_unknown_fields)]
        struct State {
            method: PowerMethod,
            lambdas: Vector,
            scaling: Scaling,
        }
        let state = State::deserialize(d)?;
        let width = state.lambdas.len();
        if width == 0 || state.lambdas.iter().any(|v| !v.is_finite()) {
            return Err(D::Error::custom("invalid power exponents"));
        }
        if let Scaling::Standardized {
            shifts,
            means,
            scales,
        } = &state.scaling
            && ([shifts, means, scales]
                .iter()
                .any(|v| v.len() != width || v.iter().any(|x| !x.is_finite()))
                || scales.iter().any(|&s| s <= 0.))
        {
            return Err(D::Error::custom("invalid power standardization"));
        }
        Ok(Self {
            method: state.method,
            lambdas: state.lambdas,
            scaling: state.scaling,
        })
    }
}

// Both families integrate exp(k u) from 0 to t. For negative Yeo–Johnson
// observations use a negative log and k=λ−2, so dk/dλ=1 on both branches.
fn log_pair(x: f64, method: PowerMethod) -> (f64, f64) {
    match method {
        PowerMethod::BoxCox => (x.ln(), 0.),
        PowerMethod::YeoJohnson if x < 0. => (-(-x).ln_1p(), 2.),
        PowerMethod::YeoJohnson => (x.ln_1p(), 0.),
    }
}

fn power(t: f64, k: f64) -> f64 {
    if k == 0. { t } else { (k * t).exp_m1() / k }
}

fn inverse_power(y: f64, k: f64) -> f64 {
    if k == 0. { y } else { (k * y).ln_1p() / k }
}

// T, dT/dλ and d²T/dλ². Near a logarithmic limit evaluate the two
// derivatives by integrating the exponential series to avoid cancellation.
fn derivatives(t: f64, k: f64) -> (f64, f64, f64) {
    let y = power(t, k);
    let u = k * t;
    if u.abs() < 0.001 {
        let d = 0.5 + u * (1. / 3. + u * (1. / 8. + u * (1. / 30. + u / 144.)));
        let dd = 1. / 3. + u * (1. / 4. + u * (1. / 10. + u * (1. / 36. + u / 168.)));
        (y, t * t * d, t * t * t * dd)
    } else {
        let top = t * (1. + k * y);
        let d = (top - y) / k;
        (y, d, (t * top - 2. * d) / k)
    }
}

// Profile out the Gaussian mean and variance. The negative log likelihood
// per row is log(var(T))/2 − (λ−1) mean(t), up to a constant. Accumulate
// its first two derivatives from centered products in one pass.
fn score(logs: &[(f64, f64)], lambda: f64, mean_log: f64) -> Result<(f64, f64)> {
    let (mut mean, mut slope, mut second) = (0., 0., 0.);
    let (mut var, mut cov, mut curve) = (0., 0., 0.);
    for (i, &(t, offset)) in logs.iter().enumerate() {
        let (v, d, dd) = derivatives(t, lambda - offset);
        let inv = 1. / (i + 1) as f64;
        let (dv, ds) = (v - mean, d - slope);
        mean += dv * inv;
        slope += ds * inv;
        second += (dd - second) * inv;
        var += dv * (v - mean);
        cov += dv * (d - slope);
        curve += ds * (d - slope) + dv * (dd - second);
    }
    let ratio = cov / var;
    if !ratio.is_finite() || var <= 0. {
        return Err("power likelihood overflow; rescale the feature");
    }
    Ok((ratio - mean_log, curve / var - 2. * ratio * ratio))
}

fn optimum(logs: &[(f64, f64)], method: PowerMethod, shift: f64, mean_log: f64) -> Result<f64> {
    // Each squared pairwise difference is the square of an integral
    // of positive exponentials. Its log is convex in λ; hence the score
    // is monotone. Safeguard Newton steps with a shrinking bracket.
    let mut lambda: f64 = if method == PowerMethod::BoxCox {
        0.
    } else {
        1.
    };
    let (mut lo, mut hi) = (f64::NEG_INFINITY, f64::INFINITY);
    for &(t, offset) in logs {
        // The likelihood uses shifted logs, but Yeo–Johnson predictions
        // also need the original powers. Leave room to square both.
        let size = if method == PowerMethod::BoxCox {
            t.abs()
        } else {
            t.abs().max((t + shift).abs())
        };
        if size != 0. {
            let span = 300. / size;
            lo = lo.max(offset - span);
            hi = hi.min(offset + span);
        }
    }
    if lo >= hi {
        return Err("power input range too wide");
    }
    lambda = lambda.clamp(lo, hi);
    for _ in 0..80 {
        let (g, h) = score(logs, lambda, mean_log)?;
        if g == 0. {
            break;
        }
        if g > 0. {
            hi = lambda;
        } else {
            lo = lambda;
        }
        let step = lambda - g / h;
        let next = if h > 0. && step >= lo && step <= hi {
            step
        } else {
            lo.midpoint(hi)
        };
        if (next - lambda).abs() <= 1e-11 * (1. + lambda.abs()) {
            return Ok(next);
        }
        lambda = next;
    }
    Ok(lambda)
}

impl PowerTransformer {
    pub fn new(method: PowerMethod) -> Self {
        Self {
            method,
            ..Default::default()
        }
    }

    fn column(&self, col: ArrayView1<'_, f64>) -> Result<(f64, f64, f64, f64)> {
        let mut logs = Vec::with_capacity(col.len());
        for &x in col {
            if x.is_nan() {
                continue;
            }
            if x.is_infinite() || (self.method == PowerMethod::BoxCox && x <= 0.) {
                return Err("expected finite values, strictly positive for Box-Cox");
            }
            logs.push(log_pair(x, self.method));
        }
        let Some(&(first, side)) = logs.first() else {
            return Err("no observations for power fit");
        };
        let n = logs.len() as f64;
        let constant = logs.iter().all(|&(t, _)| t == first);
        if constant {
            if self.method == PowerMethod::BoxCox {
                return Err("Box-Cox needs a nonconstant feature");
            }
            let center = if self.standardize {
                *col.iter().find(|x| !x.is_nan()).unwrap()
            } else {
                0.
            };
            return Ok((1., 0., center, 1.));
        }
        let avg = logs.iter().map(|(t, _)| t - first).sum::<f64>() / n + first;
        // Within a single branch, shifting t by its mean just rescales
        // and translates the transformed feature. The Jacobian cancels
        // that scale in the likelihood. Retain the shift on standardized
        // features so close observations survive even at large exponents.
        let shift = if logs.iter().all(|&(_, s)| s == side) {
            avg
        } else {
            0.
        };
        for (t, _) in &mut logs {
            *t -= shift;
        }
        let lambda = optimum(&logs, self.method, shift, avg - shift)?;
        if !self.standardize {
            return Ok((lambda, 0., 0., 1.));
        }
        let (mut mean, mut m2) = (0., 0.);
        for (i, &(t, s)) in logs.iter().enumerate() {
            let y = power(t, lambda - s);
            let delta = y - mean;
            mean += delta / (i + 1) as f64;
            m2 += delta * (y - mean);
        }
        if !m2.is_finite() || !mean.is_finite() || m2 < 0. {
            return Err("power standardization overflow");
        }
        let scale = (m2 / n).sqrt();
        Ok((lambda, shift, mean, if scale == 0. { 1. } else { scale }))
    }

    pub fn fit(&self, x: &Matrix) -> Result<PowerMap> {
        if x.is_empty() {
            return Err("empty input to power transformation");
        }
        let cols = x
            .axis_iter(Axis(1))
            .into_par_iter()
            .map(|col| self.column(col))
            .collect::<Result<Vec<_>>>()?;
        Ok(PowerMap {
            method: self.method,
            lambdas: Vector::from_iter(cols.iter().map(|c| c.0)),
            scaling: if self.standardize {
                Scaling::Standardized {
                    shifts: Vector::from_iter(cols.iter().map(|c| c.1)),
                    means: Vector::from_iter(cols.iter().map(|c| c.2)),
                    scales: Vector::from_iter(cols.iter().map(|c| c.3)),
                }
            } else {
                Scaling::Raw
            },
        })
    }
}

impl PowerMap {
    pub fn lambdas(&self) -> &Vector {
        &self.lambdas
    }

    fn value(&self, x: f64, j: usize, inverse: bool) -> Result<f64> {
        if x.is_nan() {
            return Ok(x);
        }
        let lambda = self.lambdas[j];
        let (shift, mean, scale) = match &self.scaling {
            Scaling::Raw => (0., 0., 1.),
            Scaling::Standardized {
                shifts,
                means,
                scales,
            } => (shifts[j], means[j], scales[j]),
        };
        let signed = self.method == PowerMethod::YeoJohnson;
        let base = if signed && shift < 0. {
            lambda - 2.
        } else {
            lambda
        };
        let y = if signed && lambda == 1. && shift == 0. {
            if inverse {
                x * scale + mean
            } else {
                (x - mean) / scale
            }
        } else if inverse {
            let v = x * scale + mean;
            let zero = power(-shift, base);
            let t = if signed && (v < zero) != (shift < 0.) {
                let k = if v < zero { lambda - 2. } else { lambda };
                inverse_power((v - zero) * (base * shift).exp(), k)
            } else {
                inverse_power(v, base) + shift
            };
            match self.method {
                PowerMethod::BoxCox => t.exp(),
                PowerMethod::YeoJohnson => t.abs().exp_m1().copysign(t),
            }
        } else {
            if self.method == PowerMethod::BoxCox && x <= 0. {
                return Err("Box-Cox requires positive data");
            }
            let (t, offset) = log_pair(x, self.method);
            let v = if signed && (x < 0.) != (shift < 0.) {
                // A query on the opposite branch crosses zero. Integrate
                // from the fitted log origin to zero, then on the new branch.
                power(-shift, base) + (-base * shift).exp() * power(t, lambda - offset)
            } else {
                power(t - shift, lambda - offset)
            };
            (v - mean) / scale
        };
        if !x.is_finite() || !y.is_finite() {
            return Err("value outside the fitted power transform domain");
        }
        Ok(y)
    }

    fn apply(&self, x: &Matrix, inverse: bool) -> Result<Matrix> {
        if x.is_empty() || x.ncols() != self.lambdas.len() {
            return Err("power feature count mismatch");
        }
        let mut out = x.clone();
        out.axis_iter_mut(Axis(0))
            .into_par_iter()
            .with_min_len(128)
            .try_for_each(|mut row| {
                for (j, v) in row.iter_mut().enumerate() {
                    *v = self.value(*v, j, inverse)?;
                }
                Ok(())
            })?;
        Ok(out)
    }
    pub fn transform(&self, x: &Matrix) -> Result<Matrix> {
        self.apply(x, false)
    }
    pub fn inverse_transform(&self, x: &Matrix) -> Result<Matrix> {
        self.apply(x, true)
    }
}
