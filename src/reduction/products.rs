//! Exact sums of products for rare comparisons at the limits of binary64.
//! A product is an integer multiple of 2^-2148. Each signed coefficient
//! (including 2ab) needs at most 107 bits, and alignment adds at most 19.
//! Split before adding: even four contributions per coordinate for 2^64
//! coordinates fit comfortably in each i128 digit.
use std::cmp::Ordering;

const BITS: usize = 20;
const BASE: i128 = 1 << BITS;
const UNIT: usize = 1074;
const PRODUCT: usize = (2 * 2045 + 107_usize).div_ceil(BITS);

// Finite binary64 in units of 2^-1074: m * 2^e, |m| < 2^53, e <= 2045.
fn parts(value: f64) -> (i128, usize) {
    debug_assert!(value.is_finite());
    let bits = value.abs().to_bits();
    let exponent = (bits >> 52) as usize;
    let fraction = bits & ((1 << 52) - 1);
    let m = i128::from(fraction | (u64::from(exponent != 0) << 52));
    (
        if value.is_sign_negative() { -m } else { m },
        exponent.saturating_sub(1),
    )
}

pub(crate) struct Digits<const N: usize>([i128; N]);
pub(crate) type Products = Digits<PRODUCT>;

impl Products {
    fn accumulate(&mut self, a: f64, b: f64, factor: i128) {
        let (x, i) = parts(a);
        let (y, j) = parts(b);
        self.insert(factor * x * y, i + j);
    }

    pub(crate) fn add(&mut self, a: f64, b: f64) {
        self.accumulate(a, b, 1);
    }

    pub(crate) fn add_twice(&mut self, a: f64, b: f64) {
        self.accumulate(a, b, 2);
    }

    fn sign(mut self) -> Ordering {
        self.carry();
        self.0.iter().rev().find(|&&d| d != 0).unwrap_or(&0).cmp(&0)
    }

    pub(crate) fn positive(self) -> bool {
        self.sign().is_gt()
    }

    pub(crate) fn rounded(self) -> f64 {
        self.round(2 * UNIT)
    }
}

impl<const N: usize> Digits<N> {
    pub(crate) const ZERO: Self = Self([0; N]);

    fn insert(&mut self, value: i128, shift: usize) {
        let mut coefficient = value << (shift % BITS);
        let mut pos = shift / BITS;
        while coefficient != 0 {
            self.0[pos] += coefficient % BASE;
            coefficient /= BASE;
            pos += 1;
        }
    }

    // Leave the top digit signed and unbounded by BASE. After this pass
    // its sign bit is the sign of the sum, even after cancellation.
    fn carry(&mut self) {
        for i in 0..N - 1 {
            let value = self.0[i];
            self.0[i] = value.rem_euclid(BASE);
            self.0[i + 1] += value.div_euclid(BASE);
        }
    }

    // Also carry before multiplying a partial sum by another weight.
    // Truncating division keeps either sign sparse and every factor
    // below BASE in magnitude. Intermediate arrays include carry space.
    fn compact(&mut self) {
        for i in 0..N - 1 {
            self.0[i + 1] += self.0[i] / BASE;
            self.0[i] %= BASE;
        }
        debug_assert!(self.0[N - 1].abs() < BASE);
    }

    fn add_scaled<const M: usize>(&mut self, other: &Digits<M>, weight: f64) {
        let (w, shift) = parts(weight);
        for (i, &d) in other.0.iter().enumerate() {
            if d != 0 {
                self.insert(d * w, i * BITS + shift);
            }
        }
    }

    // Normalize once. Keep the sign, last occupied digit and highest
    // set bit so two totals can choose common units before either rounds.
    fn magnitude(&mut self) -> Option<(f64, usize, usize)> {
        self.carry();
        let negative = self.0[N - 1] < 0;
        if negative {
            for d in &mut self.0 {
                *d = -*d;
            }
            self.carry();
        }
        let sign = if negative { -1. } else { 1. };
        let last = self.0.iter().rposition(|&d| d != 0)?;
        let high = last * BITS + self.0[last].ilog2() as usize;
        Some((sign, last, high))
    }

    /// Round once, ties to even, after the entire cancellation. A nonzero
    /// sum outside the floating-point range can round to zero or infinity.
    fn round(mut self, unit: usize) -> f64 {
        match self.magnitude() {
            Some(top) => self.read(top, unit),
            None => 0.,
        }
    }

    fn read(&self, (sign, last, high): (f64, usize, usize), unit: usize) -> f64 {
        debug_assert!(unit >= UNIT + 53);
        let subnormal = unit - UNIT;
        if high >= unit + 1024 {
            return sign * f64::INFINITY;
        }
        if high < subnormal - 1 {
            return sign * 0.;
        }

        // Keep 53 significant bits, or the integral subnormal units.
        // Include the digit containing the first discarded bit (at most
        // 73 bits in the window). Earlier digits only break exact ties.
        let cut = (high - 52).max(subnormal);
        let first = (cut - 1) / BITS;
        let shift = cut - first * BITS;
        let mut window = 0_u128;
        for &digit in self.0[first..=last].iter().rev() {
            window = (window << BITS) | digit as u128;
        }
        let mut mantissa = (window >> shift) as u64;
        let half = 1 << (shift - 1);
        let tail = window & (2 * half - 1);
        if tail > half
            || (tail == half && (mantissa & 1 != 0 || self.0[..first].iter().any(|&d| d != 0)))
        {
            mantissa += 1;
        }
        // The leading bit of a normal significand supplies the last unit
        // of biased exponent. A rounding carry also advances the exponent.
        let bits = (((cut - subnormal) as u64) << 52) + mantissa;
        sign * f64::from_bits(bits)
    }
}

/// Finite scores with nonnegative weights after grouping equal scores
/// and positive total weight. A distance may be supplied as two terms.
/// Use original products when normalized weights would vanish, products
/// overflow, or opposite scores can cancel. Round only after summation.
#[cold]
pub(crate) fn weighted_mean(pairs: impl Iterator<Item = (f64, f64)>) -> f64 {
    // Pad the low end so even a mass of 2^-1074 can be shifted up by
    // 128 bits and still leave the rounding window and half bit in bounds.
    const PAD: usize = 256;
    const WIDE: usize = (2 * UNIT + PAD + 2048 + 64).div_ceil(BITS);
    let mut dot = Digits::<WIDE>::ZERO;
    let mut mass = Digits::<WIDE>::ZERO;
    for (value, weight) in pairs {
        let (v, i) = parts(value);
        let (w, j) = parts(weight);
        dot.insert(v * w, PAD + i + j);
        mass.insert(w, PAD + UNIT + j);
    }
    let Some(x) = dot.magnitude() else {
        return 0.;
    };
    let w = mass.magnitude().expect("positive output mass");
    // Give the divisor exponent 128, unless that pushes the numerator
    // above exponent 900. In the latter case the mean fits between the
    // input scores, so the divisor exponent is still at least -124.
    let unit = (w.2 - 128).max(x.2.saturating_sub(900));
    dot.read(x, unit) / mass.read(w, unit)
}

/// Round a short convex combination once, even when the scaled numerator
/// and denominator of `weighted_mean` both round before division. The
/// estimate locates the neighbors; exact cross products decide between them.
#[cold]
pub(crate) fn rounded_mean(pairs: &[(f64, f64)]) -> f64 {
    let mut y = weighted_mean(pairs.iter().copied()).clamp(-f64::MAX, f64::MAX);
    loop {
        // Is the true quotient beyond the midpoint toward z? Neither the
        // midpoint nor a difference of two input coordinates needs to fit.
        let prefer = |z: f64| {
            if !z.is_finite() {
                return false;
            }
            let mut gap = Products::ZERO;
            for &(v, w) in pairs {
                gap.add_twice(v, w);
                gap.add(-y, w);
                gap.add(-z, w);
            }
            match gap.sign() {
                Ordering::Less => z < y,
                Ordering::Greater => z > y,
                Ordering::Equal => y.to_bits() & 1 != 0,
            }
        };
        if prefer(y.next_up()) {
            y = y.next_up();
        } else if prefer(y.next_down()) {
            y = y.next_down();
        } else {
            return y;
        }
    }
}

// A difference of weighted cross moments. For D_j=(x-x_j)(z-z_j),
// return scale * Σ_left Σ_right w_j w_k (D_j - D_k). Factor the two
// sums instead of enumerating the Cartesian product. Rounding even one
// class total first can turn a common 10^300 term into a false gradient.
//
// Each extra weight adds UNIT low bits. Two finite coordinate differences
// need < 2^2050, each group of weights in [0,1] sums to < 2^64, and the
// final scale is at most two. Leave a spare digit between multiplications.
pub(crate) fn weighted_contrast(
    left: &[(usize, f64)],
    right: &[(usize, f64)],
    (x, z): (f64, f64),
    point: impl Fn(usize) -> (f64, f64),
    scale: f64,
) -> f64 {
    const MOMENT: usize = (3 * UNIT + 2050 + 64).div_ceil(BITS) + 1;
    const PAIRS: usize = (4 * UNIT + 2051 + 128).div_ceil(BITS) + 1;
    const RESULT: usize = (5 * UNIT + 2052 + 128).div_ceil(BITS) + 1;
    debug_assert!((0. ..=2.).contains(&scale));
    if left.iter().chain(right).all(|&(j, _)| {
        let (v, u) = point(j);
        v == x || u == z
    }) {
        return 0.;
    }
    let mut pairs = Digits::<PAIRS>::ZERO;
    for (group, other, sign) in [(left, right, 1.), (right, left, -1.)] {
        let mut moment = Digits::<MOMENT>::ZERO;
        for &(j, weight) in group {
            debug_assert!((0. ..=1.).contains(&weight));
            let (v, u) = point(j);
            if v == x || u == z {
                continue;
            }
            // Split a product at 53 bits before the third multiplication.
            let (w, shift) = parts(weight * sign);
            for (a, b) in [(x, z), (-v, z), (-x, u), (v, u)] {
                let (a, i) = parts(a);
                let (b, k) = parts(b);
                let p = a * b;
                moment.insert((p % (1 << 53)) * w, i + k + shift);
                moment.insert((p / (1 << 53)) * w, i + k + shift + 53);
            }
        }
        moment.compact();
        for &(_, weight) in other {
            pairs.add_scaled(&moment, weight);
        }
    }
    pairs.compact();
    let mut result = Digits::<RESULT>::ZERO;
    result.add_scaled(&pairs, scale);
    result.round(5 * UNIT)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn opposite_ranges_cancel_before_weighting_or_squaring() {
        let a = 2_f64.powi(800);
        let w = 2_f64.powi(-900);
        let point = |j| if j == 0 { (a, -a) } else { (0., 0.) };
        // w² rounds to zero and a² overflows, but their product is normal.
        let value = weighted_contrast(&[(0, w)], &[(1, w)], (0., 0.), point, 2.);
        assert_eq!(value, -2_f64.powi(-199));
    }

    #[test]
    fn large_terms_cancel_before_rounding_the_remaining_product() {
        for exponent in 0..=2046_u64 {
            let a = f64::from_bits((exponent << 52) | 0x000c_afef_00d9_8765);
            for b in [0.5, -1., 1.25, -2.] {
                let mut s = Products::ZERO;
                s.add_twice(f64::MAX, f64::MAX);
                s.add(a, b);
                s.add_twice(-f64::MAX, f64::MAX);
                assert_eq!(s.rounded().to_bits(), (a * b).to_bits());
            }
        }
    }

    #[test]
    fn a_single_low_bit_can_break_an_even_tie() {
        let tiny = f64::from_bits(1);
        for (v, a, b) in [(0., tiny, 0.5), (1., 1., 2_f64.powi(-53))] {
            let mut s = Products::ZERO;
            s.add(v, 1.);
            s.add(a, b);
            s.add(tiny, tiny);
            assert_eq!(s.rounded(), v.next_up());
        }
    }

    #[test]
    fn quotient_rounds_at_the_true_midpoint_after_cancellation() {
        let tiny = f64::from_bits(1);
        for a in [0., tiny, 0.5, 1., 1_f64.next_up(), f64::MAX.next_down()] {
            let b = a.next_up();
            let tie = if a.to_bits() & 1 == 0 { a } else { b };
            for sign in [1., -1.] {
                let mean =
                    |extra| rounded_mean(&[(sign * a, 1.), (sign * b, 1.), (sign * extra, tiny)]);
                assert_eq!(mean(a), sign * a);
                assert_eq!(mean(b), sign * b);
                assert_eq!(rounded_mean(&[(sign * a, 1.), (sign * b, 1.)]), sign * tie);
            }
        }
    }
}
