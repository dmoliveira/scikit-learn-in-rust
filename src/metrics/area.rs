use crate::{
    Result, Vector,
    binary_units::{common_unit, integer, scaled},
    reduction::roundoff,
};
use num_bigint::BigInt;

/// Trapezoidal area through finite points in increasing or decreasing x
/// order. Heights may have either sign. Vertical steps add zero area.
/// This interpolates between points; average precision uses steps instead.
///
/// Ordinary one-sign curves take a single pass. Mixed signs or extreme
/// segment scales can require a second pass with exact integer arithmetic.
///
/// ```
/// use sklearn_rust::{array, metrics::auc};
/// let area = auc(&array![1., 0.5, 0.5, 0.], &array![1., 1., 0., 0.])?;
/// assert_eq!(area, 0.5);
/// # Ok::<_, sklearn_rust::Error>(())
/// ```
pub fn auc(x: &Vector, y: &Vector) -> Result<f64> {
    if x.len() < 2 || x.len() != y.len() {
        return Err("expected at least two matching curve points");
    }
    let (mut increasing, mut decreasing) = (false, false);
    let (mut positive, mut negative, mut rescale) = (false, false, false);
    let (mut total, mut tail) = (0., 0.);
    for i in 0..x.len() {
        if !x[i].is_finite() || !y[i].is_finite() {
            return Err("expected finite curve points");
        }
        if i == 0 || x[i] == x[i - 1] {
            continue;
        }
        increasing |= x[i] > x[i - 1];
        decreasing |= x[i] < x[i - 1];
        if increasing && decreasing {
            return Err("x is neither increasing nor decreasing");
        }
        let width = (x[i] - x[i - 1]).abs();
        let height = y[i] + y[i - 1];
        positive |= height > 0.;
        negative |= height < 0.;
        let area = width * (0.5 * height);
        rescale |= height != 0. && (height.is_subnormal() || !area.is_normal());
        let next = total + area;
        tail += roundoff(total, area, next);
        total = next;
    }
    let result = total + tail;
    if !(positive && negative) && !rescale && result.is_finite() {
        return Ok(result);
    }
    // Sum twice the oriented area in common binary units. Applying the
    // direction and the factor of 1/2 once also handles overflowing widths.
    let u = common_unit(x.iter().copied()).unwrap();
    let v = common_unit(y.iter().copied()).unwrap();
    let mut twice = BigInt::default();
    for i in 1..x.len() {
        if x[i] != x[i - 1] {
            twice += (integer(x[i], u) - integer(x[i - 1], u))
                * (integer(y[i], v) + integer(y[i - 1], v));
        }
    }
    if decreasing {
        twice = -twice;
    }
    Ok(scaled(&twice, u + v - 1))
}
