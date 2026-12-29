//! Centered means and quadratic sums that may fall outside the range of `f64`.
//! Keep the existing multiply/add order and overflow checks in the normal
//! range. Only split exponents when an intermediate would lose precision.
use libm::{frexp, scalbn};

#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub(crate) struct Scaled {
    // value * 2^shift. A nonzero shift implies a normalized fraction.
    value: f64,
    shift: i32,
}

pub(crate) type Squares = Scaled;

impl Scaled {
    pub const TINY_BITS: i32 = 600;
    // With unit weights and a total below 2^-900, this scale leaves room
    // for every term. Even (2^-1074 * 2^600)^2 is normal.
    pub const TINY_SCALE: f64 = f64::from_bits((1023 + Self::TINY_BITS as u64) << 52);

    pub fn tiny_sum(sum: f64) -> Self {
        Self::from_parts(sum, -2 * Self::TINY_BITS)
    }

    // A fractional mean of subnormal observations may itself need more
    // precision than a scalar offset, even if every observation is exact.
    pub fn offset(value: f64, bits: i32) -> Self {
        if bits == 0 {
            Self::plain(value)
        } else {
            Self::from_parts(value, -bits)
        }
    }

    pub fn in_units(self, bits: i32) -> f64 {
        if self.shift + bits == 0 {
            self.value
        } else {
            scalbn(self.value, self.shift + bits)
        }
    }

    pub fn valid_offset(self) -> bool {
        if self.shift == 0 {
            self.value.is_finite()
        } else {
            // The smallest nonzero offset in scaled units is 2^-1074.
            (-1073 - Self::TINY_BITS..=-1022).contains(&self.shift)
                && (0.5..1.).contains(&self.value.abs())
        }
    }

    pub fn plain(value: f64) -> Self {
        Self { value, shift: 0 }
    }

    // Absolute and relative errors can have a subnormal weighted total
    // even when both the weight and the final score are normal. Retain
    // the exponent until normalization. Keep the usual overflow checks.
    #[inline]
    pub fn times(self, factor: f64) -> Self {
        let product = self.value * factor;
        if self.is_zero() || factor == 0. || (self.shift == 0 && product >= f64::MIN_POSITIVE) {
            return Self::plain(product);
        }
        let (a, i) = self.parts();
        let (b, j) = frexp(factor);
        Self::from_parts(a * b, i + j)
    }

    #[inline]
    pub fn divided_by(self, divisor: f64) -> Self {
        let ratio = self.value / divisor;
        if self.is_zero() || (self.shift == 0 && ratio >= f64::MIN_POSITIVE) {
            return Self::plain(ratio);
        }
        let (a, i) = self.parts();
        let (b, j) = frexp(divisor);
        Self::from_parts(a / b, i - j)
    }

    pub fn is_zero(self) -> bool {
        self.value == 0.
    }

    pub fn small(self) -> bool {
        // There can be at most usize::MAX nonnegative subnormal terms.
        self.shift != 0 || self.value.abs() < f64::from_bits((1023 - 900) << 52)
    }

    #[inline]
    pub fn plain_sum(self, term: f64) -> Self {
        debug_assert_eq!(self.shift, 0);
        Self::plain(self.value + term)
    }

    #[inline]
    pub fn unscaled(self) -> f64 {
        debug_assert_eq!(self.shift, 0);
        self.value
    }

    pub fn valid(self) -> bool {
        if self.shift == 0 {
            self.value.is_finite() && self.value >= 0.
        } else {
            // A weight and two differences can each be as small as 2^-1074.
            (-3222..=-1022).contains(&self.shift) && (0.5..1.).contains(&self.value)
        }
    }

    // A finite log1p difference has magnitude below 2^10. Unlike ordinary
    // regression, a sum above MAX can therefore still give a bounded mean.
    #[cfg(feature = "serde")]
    pub fn valid_log_sum(self) -> bool {
        self.valid() || ((1025..=1044).contains(&self.shift) && (0.5..1.).contains(&self.value))
    }

    fn parts(self) -> (f64, i32) {
        let (m, e) = frexp(self.value);
        (m, e + self.shift)
    }

    fn from_parts(m: f64, e: i32) -> Self {
        if m == 0. {
            return Self::default();
        }
        let (value, adjust) = frexp(m);
        let shift = e + adjust;
        if (-1021..=1024).contains(&shift) {
            Self::plain(scalbn(value, shift))
        } else {
            Self { value, shift }
        }
    }

    #[inline]
    pub fn weighted(weight: f64, delta: f64) -> Self {
        let square = weight * delta * delta;
        if (square < f64::MIN_POSITIVE || weight < f64::MIN_POSITIVE) && delta != 0. && weight > 0.
        {
            Self::split_product(weight, delta)
        } else {
            Self::plain(square)
        }
    }

    // a*b/(a+b) may be less than the smallest representable weight.
    // Keep the factor in [1/2, 1] separate in that case.
    pub fn correction(a: f64, b: f64, fraction: f64, delta: f64, bits: i32) -> Self {
        let w = a * fraction;
        if bits == 0 && fraction >= f64::MIN_POSITIVE && w >= f64::MIN_POSITIVE {
            return Self::weighted(w, delta);
        }
        if delta == 0. {
            return Self::default();
        }
        let (m, i) = frexp(a.min(b));
        let (d, j) = frexp(delta);
        Self::from_parts(m * (a.max(b) / (a + b)) * d * d, i + (j - bits) * 2)
    }

    #[cold]
    fn split_product(weight: f64, delta: f64) -> Self {
        let (w, i) = frexp(weight);
        let (d, j) = frexp(delta);
        Self::from_parts(w * d * d, i + j * 2)
    }

    pub fn log_term(weight: f64, delta: f64) -> Self {
        if weight > f64::MAX / (1024. * 1024.) && delta != 0. {
            Self::split_product(weight, delta)
        } else {
            Self::weighted(weight, delta)
        }
    }

    pub fn add_log_sum(self, other: Self) -> Self {
        let sum = self.plus(other);
        if sum.value.is_finite() {
            sum
        } else {
            self.align_and_add(other)
        }
    }

    #[inline]
    pub fn plus(self, other: Self) -> Self {
        if self.shift | other.shift == 0 {
            Self::plain(self.value + other.value)
        } else {
            self.align_and_add(other)
        }
    }

    #[cold]
    fn align_and_add(self, other: Self) -> Self {
        if self.is_zero() || !other.value.is_finite() {
            return other;
        }
        if other.is_zero() || !self.value.is_finite() {
            return self;
        }
        let (a, i) = self.parts();
        let (b, j) = other.parts();
        let e = i.max(j);
        Self::from_parts(scalbn(a, i - e) + scalbn(b, j - e), e)
    }

    pub fn ratio(self, denominator: Self) -> f64 {
        if self.shift | denominator.shift == 0 || self.is_zero() || denominator.is_zero() {
            return self.value / denominator.value;
        }
        let (a, i) = self.parts();
        let (b, j) = denominator.parts();
        scalbn(a / b, i - j)
    }

    pub fn rms(self, mass: f64) -> f64 {
        let mean = self.value / mass;
        if self.is_zero() || (self.shift == 0 && mean.is_normal()) {
            return mean.sqrt();
        }
        let (m, e) = self.parts();
        let (w, i) = frexp(mass);
        let k = e - i;
        scalbn((scalbn(m, k.rem_euclid(2)) / w).sqrt(), k.div_euclid(2))
    }
}

// Ordinary JSON checkpoints keep their scalar fields. Use both slots in
// positional formats: skipping a field can consume the next column on load.
#[cfg(feature = "serde")]
mod checkpoint {
    use super::Scaled;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    #[derive(Serialize, Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Record {
        value: f64,
        shift: i32,
    }

    impl Serialize for Scaled {
        fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
            if s.is_human_readable() && self.shift == 0 {
                return s.serialize_f64(self.value);
            }
            Record {
                value: self.value,
                shift: self.shift,
            }
            .serialize(s)
        }
    }

    impl<'de> Deserialize<'de> for Scaled {
        fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
            #[derive(Deserialize)]
            #[serde(untagged)]
            enum Number {
                Plain(f64),
                Extended(Record),
            }
            let scaled = if d.is_human_readable() {
                match Number::deserialize(d)? {
                    Number::Plain(v) => return Ok(Self::plain(v)),
                    Number::Extended(s) => s,
                }
            } else {
                Record::deserialize(d)?
            };
            Ok(Self {
                value: scaled.value,
                shift: scaled.shift,
            })
        }
    }
}
