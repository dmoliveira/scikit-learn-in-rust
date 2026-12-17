//! Nonnegative squared distances and weighted sums. Only the public score
//! should round a positive loss to zero: a restart or a leaf can still win.
use crate::Result;
use std::cmp::Ordering;

// One shift enlarges a length by 2^640 and its square by 2^1280.
// Even (2^-1074)^2 * 2^-1074 is normal after two such shifts.
pub const SCALE: f64 = f64::from_bits((1023 + 640) << 52);
const BOUNDARY: f64 = f64::MIN_POSITIVE * SCALE * SCALE;

// A single squared length needs at most one shift. Its sign bit is free,
// so keep the scale tag here rather than enlarging every row of a batch.
#[derive(Clone, Copy, Default)]
pub struct Squared(f64);

impl Squared {
    pub fn ordinary(value: f64) -> Self {
        Self(value)
    }

    pub fn enlarged(value: f64) -> Self {
        if value >= BOUNDARY {
            Self((value / SCALE) / SCALE)
        } else {
            Self(-value)
        }
    }

    pub fn positive(self) -> bool {
        self.0 != 0.
    }

    pub fn minimum(self, square: f64, enlarge: impl FnOnce() -> f64) -> Self {
        if square >= f64::MIN_POSITIVE {
            // A negative tag always wins against an ordinary positive square.
            return Self(self.0.min(square));
        }
        let next = Self::enlarged(enlarge());
        if next.loss().compare(self.loss()).is_lt() {
            next
        } else {
            self
        }
    }

    pub fn loss(self) -> Loss {
        Loss {
            value: self.0.abs(),
            shifts: usize::from(self.0 < 0.),
        }
    }
}

// K-means++ draws use a common unit for all prefixes. Compare trials by
// range first: a new center may remove the only large contribution.
pub fn potential(
    distances: &[Squared],
    weights: &[f64],
    mut prefix: impl FnMut(usize, f64),
) -> Result<(i8, f64)> {
    let pairs = distances.iter().zip(weights).enumerate();
    let mut sum = LossSum::default();
    for (i, (&d, &w)) in pairs.clone() {
        sum.push(d, w);
        prefix(i, sum.total);
    }
    if !sum.total.is_finite() {
        // Overflow is allowed only for a temporary sampling mass. After
        // division by 2^1280 even 2^64 maximal products fit, and a tagged
        // square times any weight is smaller than the least subnormal.
        let mut total = 0.;
        for (i, (&d, &w)) in pairs {
            if !d.0.is_finite() {
                return Err("expected finite squared distances for k-means++");
            }
            total += (d.0.max(0.) / SCALE) * (w / SCALE);
            prefix(i, total);
        }
        return Ok((1, total));
    }
    if sum.tiny == 0. && sum.smallest == 0. {
        // An exact fit ranks ahead of every positive trial.
        return Ok((if sum.total == 0. { i8::MIN } else { 0 }, sum.total));
    }
    let cost = sum.finish();
    if cost.value < 1. || cost.shifts != 0 {
        // Rebuild only a draw that can depend on the smaller terms. Put
        // the prefixes halfway between two adjacent ranges so multiplying
        // by the uniform variate preserves precision on either side.
        let mut total = 0.;
        for (i, (&d, &w)) in pairs {
            let term = d.loss().weighted(w);
            total += if term.shifts == cost.shifts {
                term.value * SCALE
            } else if term.shifts == cost.shifts + 1 {
                term.value / SCALE
            } else {
                0.
            };
            prefix(i, total);
        }
    }
    Ok((-(cost.shifts as i8), cost.value))
}

#[derive(Clone, Copy, Default)]
pub struct Loss {
    value: f64,
    shifts: usize,
}

// Weighting can require a second shift. Sum each range before rounding
// into the next: several subnormal terms can add up to an ULP.
#[derive(Default)]
pub struct LossSum {
    total: f64,
    tiny: f64,
    smallest: f64,
}

impl LossSum {
    #[inline]
    pub fn push_unit(&mut self, square: Squared) {
        if square.0 < 0. {
            self.tiny -= square.0;
        } else {
            self.total += square.0;
        }
    }

    #[inline]
    pub fn push(&mut self, square: Squared, weight: f64) {
        let product = square.0 * weight;
        if (product < f64::MIN_POSITIVE) & square.positive() & (weight != 0.) {
            // Either the square is tagged or the product itself is tiny.
            let term = square.loss().weighted(weight);
            match term.shifts {
                0 => self.total += term.value,
                1 => self.tiny += term.value,
                _ => self.smallest += term.value,
            }
        } else {
            self.total += product;
        }
    }

    pub fn finish(self) -> Loss {
        let sum = Loss::ordinary(self.total);
        if self.tiny == 0. && self.smallest == 0. {
            return sum;
        }
        sum.add(Loss::normalize(self.tiny, 1).add(Loss::normalize(self.smallest, 2)))
    }
}

impl Loss {
    pub const fn ordinary(value: f64) -> Self {
        Self { value, shifts: 0 }
    }

    // Keep disjoint ranges: a shifted positive value always ranks below
    // every positive value with fewer shifts. Zero needs no shift.
    fn normalize(value: f64, shifts: usize) -> Self {
        if value == 0. {
            return Self::default();
        }
        if shifts > 0 && value >= BOUNDARY {
            return Self {
                value: (value / SCALE) / SCALE,
                shifts: shifts - 1,
            };
        }
        Self { value, shifts }
    }

    pub fn weighted(self, weight: f64) -> Self {
        let product = self.value * weight;
        if product < f64::MIN_POSITIVE && self.value != 0. && weight != 0. {
            // Each factor is at most 2^52 when the product is this small.
            let value = (self.value * SCALE) * (weight * SCALE);
            return Self::normalize(value, self.shifts + 1);
        }
        if self.shifts == 0 {
            return Self::ordinary(product);
        }
        if product.is_infinite() {
            // A large weight can overflow only the enlarged product.
            let value = (self.value / SCALE) * (weight / SCALE);
            return Self::normalize(value, self.shifts - 1);
        }
        Self::normalize(product, self.shifts)
    }

    pub fn mean(self, count: usize) -> Self {
        let value = self.value / count as f64;
        if value < f64::MIN_POSITIVE && self.value != 0. {
            let value = ((self.value * SCALE) * SCALE) / count as f64;
            Self::normalize(value, self.shifts + 1)
        } else {
            Self { value, ..self }
        }
    }

    pub fn add(self, other: Self) -> Self {
        if self.shifts == other.shifts {
            return Self::normalize(self.value + other.value, self.shifts);
        }
        let (large, small) = if self.shifts < other.shifts {
            (self, other)
        } else {
            (other, self)
        };
        if large.value == 0. {
            return small;
        }
        // Two ranges overlap in precision only within 54 bits of their
        // boundary. Align in the smaller units to avoid a subnormal addend.
        if small.shifts - large.shifts > 1 || large.value >= f64::MIN_POSITIVE * 2_f64.powi(54) {
            return large;
        }
        Self::normalize(large.value * SCALE * SCALE + small.value, small.shifts)
    }

    pub fn rounded(self) -> f64 {
        match self.shifts {
            0 => self.value,
            1 => (self.value / SCALE) / SCALE,
            _ => 0.,
        }
    }

    pub fn compare(self, other: Self) -> Ordering {
        if self.value == 0. || other.value == 0. {
            return self.value.total_cmp(&other.value);
        }
        other
            .shifts
            .cmp(&self.shifts)
            .then_with(|| self.value.total_cmp(&other.value))
    }
}
