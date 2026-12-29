//! Exact signed sums of finite inputs for grouped fits and paired metrics.
use libm::{frexp, scalbn};
use num_bigint::{BigInt, Sign};

// Each finite input is an integer times a power of two. Discard trailing
// zeros so ordinary small integers need only small accumulators.
fn parts(x: f64) -> (i64, i32) {
    let (fraction, exponent) = frexp(x);
    let m = (fraction * (1_u64 << 53) as f64) as i64;
    let zeros = m.trailing_zeros().min(53);
    (m >> zeros, exponent - 53 + zeros as i32)
}

/// Smallest binary unit needed to express both the data and f64::MAX.
pub(super) fn common_unit(values: impl IntoIterator<Item = f64>) -> Option<i32> {
    let mut unit = 971; // MAX = (2^53 - 1) * 2^971
    for x in values {
        if !x.is_finite() {
            return None;
        }
        if x != 0. {
            unit = unit.min(parts(x).1);
        }
    }
    Some(unit)
}

pub(super) fn integer(x: f64, unit: i32) -> BigInt {
    let (m, e) = parts(x);
    BigInt::from(m) << (e - unit).max(0) as usize
}

// Scale only the high bits for conversion to f64. The integer itself may
// be far outside the floating-point range, even for an ordinary mean.
pub(super) fn scaled(x: &BigInt, exponent: i32) -> f64 {
    let shift = x.bits().saturating_sub(63) as usize;
    let high = u64::try_from(x.magnitude() >> shift).unwrap();
    let value = scalbn(high as f64, exponent + shift as i32);
    if x.sign() == Sign::Minus {
        -value
    } else {
        value
    }
}

pub(super) fn mean(total: &BigInt, unit: i32, count: usize) -> f64 {
    let bits = total.bits() as i32;
    scalbn(scaled(total, -bits) / count as f64, unit + bits)
}

/// Round numerator * 2^unit / denominator once, including for subnormals.
/// The denominator must be positive. The difference in bit lengths gives
/// the binary exponent to within one.
pub(super) fn rounded_ratio(numerator: BigInt, denominator: BigInt, unit: i32) -> Option<f64> {
    if numerator.sign() == Sign::NoSign {
        return Some(0.);
    }
    let bits = numerator.bits() as i32 - denominator.bits() as i32;
    let mut shift = (bits - 53).max(-1074 - unit);
    let n = numerator.magnitude() << (-shift).max(0) as usize;
    let mut d = denominator.magnitude() << shift.max(0) as usize;
    if n >= &d << 53 {
        d <<= 1;
        shift += 1;
    }
    let mut q = u64::try_from(&n / &d).unwrap();
    let twice = (n - &d * q) << 1;
    if twice > d || (twice == d && q & 1 != 0) {
        q += 1;
    }
    let value = scalbn(q as f64, unit + shift);
    value
        .is_finite()
        .then_some(if numerator.sign() == Sign::Minus {
            -value
        } else {
            value
        })
}

/// Retry an overflowing affine expression. Each product has at most 106
/// significant bits, and even two smallest subnormals are whole multiples
/// of 2^-2148. Include the intercept before rounding back to f64.
#[cold]
pub(super) fn affine(terms: impl Iterator<Item = (f64, f64)>, bias: f64) -> crate::Result<f64> {
    const UNIT: i32 = -2148;
    if !bias.is_finite() {
        return Err("nonfinite linear model");
    }
    let mut sum = integer(bias, UNIT);
    for (x, w) in terms {
        if !w.is_finite() {
            return Err("nonfinite linear model");
        }
        if x != 0. && w != 0. {
            let (a, i) = parts(x);
            let (b, j) = parts(w);
            sum += BigInt::from(i128::from(a) * i128::from(b)) << (i + j - UNIT) as usize;
        }
    }
    rounded_ratio(sum, BigInt::from(1), UNIT).ok_or("prediction overflow; rescale features")
}
