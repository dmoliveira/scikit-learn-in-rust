//! Unit deviances shared by regression scores and generalized linear models.
use crate::{
    Result, Vector, array_all,
    reduction::{FoldSum, Products, binary_unit},
    sample_weight::{self, Rules},
};

// r - log1p(r) is second order at zero. For |r| <= 1/64 the
// remainder after degree ten is at most |r|^11 / (11 * (1 - |r|)).
fn log_remainder(r: f64) -> f64 {
    let mut series = 1. / 10.;
    for k in (2..10).rev() {
        series = 1. / f64::from(k) - r * series;
    }
    r * r * series
}

fn positive_mean_half(y: f64, mu: f64, delta: f64, power: f64) -> f64 {
    if delta == 0. {
        return 0.;
    }
    if power == 1.5 {
        let root = mu.sqrt();
        // Adjacent responses may have identical rounded square roots.
        // Divide before squaring so subnormal targets retain their loss.
        let gap = delta / (root + y.sqrt());
        return 2. * (gap / root) * gap;
    }
    if power == 3. {
        let scaled = (delta / mu) / y.sqrt();
        return 0.5 * scaled * scaled;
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
    if power == 1. && r.abs() <= 1. / 64. {
        return y * log_remainder(r);
    }
    if power == 2. && r.abs() <= 1. / 128. {
        return log_remainder(-delta / mu);
    }
    if r.abs() * (1. + power.abs()) < 1e-4 {
        // Integrate (t-y)/t^power near the minimum; avoids subtracting
        // first-order terms to get a second-order quantity.
        return r * r * y.powf(a) * (0.5 - r * power * (1. / 3. - r * (power + 1.) / 8.));
    }
    let log_ratio = || {
        if r.abs() < 0.5 {
            r.ln_1p()
        } else if (mu / y).is_normal() {
            (mu / y).ln()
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

/// Apply the exposure before an out-of-range relative residual is
/// rounded. In this branch |delta| / mu exceeds MAX. If weight * delta
/// is tiny, dividing the weight by mu first instead is safe.
#[inline]
pub(crate) fn relative_slope(delta: f64, mu: f64, weight: f64) -> f64 {
    let ratio = delta / mu;
    if ratio.is_finite() {
        return ratio * weight;
    }
    let numerator = weight * delta;
    if numerator.is_normal() {
        numerator / mu
    } else {
        (weight / mu) * delta
    }
}

/// The average can be representable even when an individual row's
/// unweighted loss is not. All callers skip zero normalized weights.
#[inline]
pub(crate) fn weighted_half(y: f64, mu: f64, power: f64, weight: f64) -> f64 {
    weighted_delta(y, mu, mu - y, power, weight)
}

// A constant predictor can have a mean between adjacent floats. Accept
// its residual separately so rounding the mean need not erase the gap.
#[inline]
fn weighted_delta(y: f64, mu: f64, delta: f64, power: f64, weight: f64) -> f64 {
    if power == 0. {
        return weight * (0.5 * delta * delta);
    }
    let loss = positive_mean_half(y, mu, delta, power);
    if loss.is_finite() {
        return weight * loss;
    }
    if power == 1. {
        return weight * delta - (weight * y) * (mu.ln() - y.ln());
    }
    if power == 2. {
        return weight * (mu.ln() - y.ln()) - relative_slope(delta, mu, weight);
    }
    weight * loss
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
    pub fn weight(&self, i: usize) -> f64 {
        self.weights.map_or(1., |w| w[i]) / self.mass
    }
    pub fn mean(&self) -> f64 {
        self.mean_offset(0.)
    }
    fn mean_offset(&self, origin: f64) -> f64 {
        if self.weights.is_none() {
            let mut total = FoldSum::ZERO;
            for &y in self.y {
                total.add(y - origin);
            }
            return total.mean(self.y.len());
        }
        // A large final share can round to one and erase the entire
        // previous mean in an online update. Sum products before rounding,
        // even if individual contributions are below the smallest double.
        let mut numerator = Products::ZERO;
        let mut mass = FoldSum::ZERO;
        let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
        for (i, &y) in self.y.iter().enumerate() {
            let w = self.weight(i);
            if w == 0. {
                continue;
            }
            let offset = y - origin;
            numerator.add(w, offset);
            mass.add(w);
            lo = lo.min(offset);
            hi = hi.max(offset);
        }
        // The rounded shares may sum to slightly more than one.
        (numerator.rounded() / mass.mean(1)).clamp(lo, hi)
    }
    fn validate(&self, predicted: &Vector) -> Result<()> {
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
        self.validate(predicted)?;
        let result = 2. * self.half_loss(predicted);
        if !result.is_finite() {
            return Err("deviance overflow; rescale targets");
        }
        Ok(result)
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
                // Division can itself round to zero. Skip the residual
                // then too: even finite inputs can overflow on subtraction.
                let w = raw / self.mass;
                if w > 0. {
                    loss += weighted_half(target, prediction, 0., w);
                }
            }
            return loss;
        }
        for i in 0..self.y.len() {
            let w = self.weight(i);
            if w > 0. {
                loss += weighted_half(self.y[i], predicted[i], self.power, w);
            }
        }
        loss
    }
    pub fn score(&self, predicted: &Vector) -> Result<f64> {
        self.validate(predicted)?;
        if self.y.len() < 2 {
            return Ok(f64::NAN);
        }
        let mut active = (0..self.y.len()).filter(|&i| self.weight(i) > 0.);
        let (lo, hi) = active
            .clone()
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), i| {
                (lo.min(self.y[i]), hi.max(self.y[i]))
            });
        let peak = lo.abs().max(hi.abs());
        // Within a factor of two the subtraction of the origin is exact.
        // Otherwise it can erase small positive rates, so keep zero.
        let origin = if hi - lo <= peak / 2. { lo } else { 0. };
        // A unit change multiplies both losses by unit^(power-2). For
        // powers 0..3 allow room for one-ulp squares and opposite signs.
        let ordinary = f64::MIN_POSITIVE.sqrt() / f64::EPSILON..=f64::MAX.sqrt() / 2.;
        if (0. ..=3.).contains(&self.power) && peak > 0. && !ordinary.contains(&peak) {
            let unit = binary_unit(peak);
            let exact = |v: f64| v / unit * unit == v;
            if active.all(|i| exact(self.y[i]) && exact(predicted[i])) {
                let y = self.y / unit;
                let scaled = Targets { y: &y, ..*self };
                return scaled.ratio(&(predicted / unit), origin / unit);
            }
        }
        self.ratio(predicted, origin)
    }
    fn ratio(&self, predicted: &Vector, origin: f64) -> Result<f64> {
        let loss = self.half_loss(predicted);
        if !loss.is_finite() {
            return Err("deviance overflow; rescale targets");
        }
        let offset = self.mean_offset(origin);
        let mean = origin + offset;
        if self.power != 0. && mean <= 0. {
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
                baseline += weighted_delta(y, mean, offset - (y - origin), self.power, w);
            }
        }
        Ok(1. - loss / baseline)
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
