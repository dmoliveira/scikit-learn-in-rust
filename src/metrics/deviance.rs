//! Unit deviances shared by regression scores and generalized linear models.
use super::batch_errors::Loss;
use crate::{
    Result, Vector, array_all,
    reduction::roundoff,
    sample_weight::{self, Rules},
};

mod squared;

#[derive(Default)]
struct Sum {
    value: f64,
    correction: f64,
}

impl Sum {
    fn add(&mut self, term: f64) {
        let next = self.value + term;
        self.correction += roundoff(self.value, term, next);
        self.value = next;
    }

    fn total(self) -> f64 {
        self.value + self.correction
    }
}

/// Half the unit deviance, including the target-only term so a perfect
/// prediction has zero loss. `mu` must be positive unless `power == 0`.
#[inline]
pub(crate) fn half(y: f64, mu: f64, power: f64) -> f64 {
    if power == 0. {
        let delta = mu - y;
        return 0.5 * delta * delta;
    }
    positive_mean_half(y, mu, power)
}

fn positive_mean_half(y: f64, mu: f64, power: f64) -> f64 {
    let delta = mu - y;
    if delta == 0. {
        return 0.;
    }
    if power == 1.5 {
        let root = mu.sqrt();
        return 2. * (root - y.sqrt()).powi(2) / root;
    }
    if power == 3. {
        return 0.5 * (delta / mu).powi(2) / y;
    }
    let (a, b) = (2. - power, 1. - power);
    if y <= 0. {
        // For negative powers the target-only term uses max(y,0).
        if y == 0. {
            return mu.powf(a) / a;
        }
        return mu.powf(a) / a - y * mu.powf(b) / b;
    }
    let r = delta / y;
    if r.abs() * (1. + power.abs()) < 1e-4 {
        // Integrate (t-y)/t^power near the minimum; avoids subtracting
        // first-order terms to get a second-order quantity.
        return r * r * y.powf(a) * (0.5 - r * power * (1. / 3. - r * (power + 1.) / 8.));
    }
    let log_ratio = || {
        if r.abs() < 0.5 {
            r.ln_1p()
        } else {
            mu.ln() - y.ln()
        }
    };
    if power == 1. {
        return delta - y * log_ratio();
    }
    if power == 2. {
        return log_ratio() - delta / mu;
    }
    if a.abs().min(b.abs()) < 1e-3 {
        // Rewrite using expm1 to stay continuous near Poisson and Gamma.
        let t = log_ratio();
        return y.powf(a) * ((a * t).exp_m1() / a - (b * t).exp_m1() / b);
    }
    y.powf(a) / (a * b) - y * mu.powf(b) / b + mu.powf(a) / a
}

/// Raw weights may share either sign. Dividing by the signed total gives
/// nonnegative contributions without copying the vector or changing units.
pub(crate) struct Targets<'a> {
    pub y: &'a Vector,
    weights: Option<&'a Vector>,
    mass: f64,
    pub power: f64,
}
impl<'a> Targets<'a> {
    pub fn new(y: &'a Vector, w: Option<&'a Vector>, power: f64) -> Result<Self> {
        if !power.is_finite()
            || y.is_empty()
            || !array_all(y.view(), |v| {
                v.is_finite() & ((power <= 0.) | (v >= 0.)) & ((power < 2.) | (v > 0.))
            })
        {
            return Err("invalid targets for the requested Tweedie power");
        }
        let mass = sample_weight::check(w, y.len(), Rules::COMMON_SIGN)?;
        Ok(Self {
            y,
            weights: w,
            mass,
            power,
        })
    }
    fn raw_weight(&self, i: usize) -> f64 {
        self.weights.map_or(1., |w| w[i])
    }
    pub fn weight(&self, i: usize) -> f64 {
        self.raw_weight(i) / self.mass
    }
    pub fn mean(&self) -> f64 {
        let mut mean = 0.;
        let mut mass = 0.;
        for (i, &y) in self.y.iter().enumerate() {
            let w = self.weight(i);
            if w == 0. {
                continue;
            }
            mass += w;
            mean += (y - mean) * (w / mass);
        }
        mean
    }
    fn check_predictions(&self, predicted: &Vector) -> Result<()> {
        if predicted.len() != self.y.len()
            || !array_all(predicted.view(), |v| {
                v.is_finite() & ((self.power == 0.) | (v > 0.))
            })
        {
            return Err("expected one finite prediction per target, positive for nonzero power");
        }
        Ok(())
    }

    fn deviance(&self, predicted: &Vector) -> Result<f64> {
        self.check_predictions(predicted)?;
        let mut result = 2. * self.half_loss(predicted);
        // Even a normal mean can consist of subnormal weighted half-squares.
        let tiny = result < 2. * f64::MIN_POSITIVE * self.y.len() as f64;
        if self.power == 0. && (tiny || !result.is_finite()) {
            result = match self.weights {
                None => Loss::Mse.score(self.y, predicted).unwrap_or(f64::INFINITY),
                Some(weights) => self.rescaled_square(predicted, weights, tiny),
            };
        }
        if !result.is_finite() {
            return Err("deviance overflow; rescale targets");
        }
        Ok(result)
    }

    #[cold]
    #[inline(never)]
    fn subnormal_square(&self, raw: f64, delta: f64) -> f64 {
        // A nonzero subnormal ratio may retain just one significant bit.
        // Raise its numerator by 54 bits and offset that in the residual.
        let w = (raw * 2_f64.powi(54)) / self.mass;
        let d = delta * 2_f64.powi(-27);
        (w * d) * d
    }

    #[cold]
    fn rescaled_square(&self, predicted: &Vector, weights: &Vector, tiny: bool) -> f64 {
        // On overflow even the subtraction can fail. Quarter both inputs
        // first, then apply the weight before the second multiplication.
        // For tiny losses subtract first so equal large values still cancel.
        let unit = if tiny { 2_f64.powi(-600) } else { 4. };
        let mut sum = Sum::default();
        for ((&y, &mu), &raw) in self.y.iter().zip(predicted).zip(weights) {
            let w = raw / self.mass;
            if w == 0. || y == mu {
                continue;
            }
            let d = if tiny {
                (y - mu) / unit
            } else {
                y / unit - mu / unit
            };
            let term = if w.is_subnormal() {
                self.subnormal_square(raw, d)
            } else {
                (w * d) * d
            };
            sum.add(term);
        }
        sum.total() * unit * unit
    }

    #[inline]
    fn weighted_half(&self, raw: f64, y: f64, mu: f64, power: f64) -> f64 {
        let w = raw / self.mass;
        if w < f64::MIN_POSITIVE {
            if w == 0. {
                // Even finite inputs can overflow on subtraction.
                return 0.;
            }
            if power == 0. {
                return 0.5 * self.subnormal_square(raw, y - mu);
            }
        }
        w * half(y, mu, power)
    }

    // All rows have passed the domain checks, including any excluded below.
    fn half_loss(&self, predicted: &Vector) -> f64 {
        let mut loss = 0.;
        if self.power == 0.
            && let (Some(y), Some(mu), Some(weights)) = (
                self.y.as_slice(),
                predicted.as_slice(),
                self.weights.and_then(|w| w.as_slice()),
            )
        {
            for ((&target, &prediction), &raw) in y.iter().zip(mu).zip(weights) {
                if raw == 0. {
                    continue;
                }
                loss += self.weighted_half(raw, target, prediction, 0.);
            }
            return loss;
        }
        for i in 0..self.y.len() {
            loss += self.weighted_half(self.raw_weight(i), self.y[i], predicted[i], self.power);
        }
        loss
    }
    pub fn score(&self, predicted: &Vector) -> Result<f64> {
        if self.power == 0. {
            self.check_predictions(predicted)?;
            return Ok(self.squared_score(predicted));
        }
        let loss = self.deviance(predicted)?;
        if self.y.len() < 2 {
            return Ok(f64::NAN);
        }
        let mean = self.mean();
        if mean <= 0. {
            return Ok(if mean == 0. && self.power > 0. && loss > 0. {
                f64::NEG_INFINITY
            } else {
                f64::NAN
            });
        }
        let mut baseline = 0.;
        for (i, &y) in self.y.iter().enumerate() {
            let w = self.weight(i);
            if w > 0. {
                baseline += w * half(y, mean, self.power);
            }
        }
        Ok(1. - loss / (2. * baseline))
    }
}

fn metric<'a>(y: &'a Vector, weight: Option<&'a Vector>, power: f64) -> Result<Targets<'a>> {
    if power > 0. && power < 1. {
        return Err("Tweedie distributions require power <= 0 or power >= 1");
    }
    Targets::new(y, weight, power)
}

/// Weighted by observation count. Power zero equals mean squared error.
pub fn mean_tweedie_deviance(y: &Vector, predicted: &Vector, power: f64) -> Result<f64> {
    metric(y, None, power)?.deviance(predicted)
}
/// Nonzero weights must share one sign and their sum must be finite and nonzero.
pub fn mean_tweedie_deviance_with_sample_weight(
    y: &Vector,
    predicted: &Vector,
    power: f64,
    weight: &Vector,
) -> Result<f64> {
    metric(y, Some(weight), power)?.deviance(predicted)
}
pub fn mean_poisson_deviance(y: &Vector, predicted: &Vector) -> Result<f64> {
    mean_tweedie_deviance(y, predicted, 1.)
}
pub fn mean_gamma_deviance(y: &Vector, predicted: &Vector) -> Result<f64> {
    mean_tweedie_deviance(y, predicted, 2.)
}
/// Fraction of deviance explained relative to always predicting the mean.
/// Undefined for a single observation or a perfect constant baseline.
pub fn d2_tweedie_score(y: &Vector, predicted: &Vector, power: f64) -> Result<f64> {
    metric(y, None, power)?.score(predicted)
}
/// Use the same common-sign weights for the prediction and constant baseline.
pub fn d2_tweedie_score_with_sample_weight(
    y: &Vector,
    predicted: &Vector,
    power: f64,
    weight: &Vector,
) -> Result<f64> {
    metric(y, Some(weight), power)?.score(predicted)
}
