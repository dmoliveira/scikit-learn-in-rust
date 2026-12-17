//! Compensation for scalar sums and NumPy-compatible fast-axis reductions.
//! StandardTargetScaler and the fast-axis path of VarianceThreshold
//! need the same addition order for a packed or strided logical column.
use ndarray::ArrayView1;
use std::array;

mod products;
pub(crate) use products::{Products, rounded_mean, weighted_contrast, weighted_mean};

/// Power-of-two divisor for a finite, nonnegative maximum. Keep the
/// smallest normal divisor for an all-zero or subnormal input.
pub(crate) fn binary_unit(peak: f64) -> f64 {
    f64::from_bits(peak.to_bits() & (0x7ff << 52)).max(f64::MIN_POSITIVE)
}

/// Neumaier's correction for a rounded `sum = a + b` (also for `a + (-b)`).
pub(crate) fn roundoff(a: f64, b: f64, sum: f64) -> f64 {
    if a.abs() >= b.abs() {
        (a - sum) + b
    } else {
        (b - sum) + a
    }
}

/// Sum nonnegative contributions after row rescaling. Their total is
/// bounded by the row width times the largest rescaled term. Keep the
/// low part: a whole tail of individually invisible terms can change a norm.
pub(crate) fn row_mass(terms: impl Iterator<Item = f64>) -> f64 {
    let mut tail = 0.;
    let sum = terms.fold(0., |sum, term| {
        let next = sum + term;
        tail += roundoff(sum, term, next);
        next
    });
    sum + tail
}

/// Compensated fold totals, including those accumulated while discarding
/// individual models. Divide once: scaling every input by 1/n can lose a
/// small fold before cancellation, or even change n identical winners.
#[derive(Clone, Copy)]
pub(crate) struct FoldSum {
    sum: f64,
    tail: f64,
    scale: f64,
}

impl FoldSum {
    pub const ZERO: Self = Self {
        sum: 0.,
        tail: 0.,
        scale: 1.,
    };

    // Two finite terms always fit after one halving. Keep future terms
    // and the accumulated low part in the same power-of-two units.
    fn halve(&mut self) {
        self.sum *= 0.5;
        self.tail *= 0.5;
        self.scale *= 0.5;
    }

    pub fn add(&mut self, value: f64) {
        let mut term = value * self.scale;
        let mut next = self.sum + term;
        if next.is_infinite() {
            self.halve();
            term *= 0.5;
            next = self.sum + term;
        }
        self.tail += roundoff(self.sum, term, next);
        self.sum = next;
    }

    pub fn mean(self, count: usize) -> f64 {
        self.divided_by(count as f64)
    }

    /// Divide by a positive count or a scaled weight mass of at least one.
    pub fn divided_by(mut self, n: f64) -> f64 {
        let mut total = self.sum + self.tail;
        if total.is_infinite() {
            self.halve();
            total = self.sum + self.tail;
        }
        let low = roundoff(self.sum, self.tail, total);
        let mean = total / n;
        (mean + ((-mean).mul_add(n, total) + low) / n) / self.scale
    }
}

pub(crate) fn fold_mean(scores: ArrayView1<'_, f64>) -> f64 {
    let mut total = FoldSum::ZERO;
    for &score in scores {
        total.add(score);
    }
    total.mean(scores.len())
}

fn add<const N: usize>(a: [f64; N], b: [f64; N]) -> [f64; N] {
    array::from_fn(|i| a[i] + b[i])
}

// NumPy 2.3 reduces blocks of at most 128 values in eight lanes and
// bisects longer spans at a multiple of eight. Include any tail *after*
// combining the lanes. These details affect decisions near a cutoff.
fn pairwise<const N: usize>(
    start: usize,
    len: usize,
    read: &impl Fn(usize) -> [f64; N],
) -> [f64; N] {
    if len > 128 {
        let left = (len / 2) & !7;
        return add(
            pairwise(start, left, read),
            pairwise(start + left, len - left, read),
        );
    }
    let end = start + len;
    let mut i = start;
    let mut sum = [-0.; N];
    if len >= 8 {
        let mut lanes: [_; 8] = array::from_fn(|k| read(i + k));
        i += 8;
        while i + 8 <= end {
            for (k, lane) in lanes.iter_mut().enumerate() {
                *lane = add(*lane, read(i + k));
            }
            i += 8;
        }
        let [a, b, c, d, e, f, g, h] = lanes;
        sum = add(add(add(a, b), add(c, d)), add(add(e, f), add(g, h)));
    }
    for j in i..end {
        sum = add(sum, read(j));
    }
    sum
}

/// Accumulate one or more statistics per observation without storing
/// intermediate columns. One reduction spans the whole logical column;
/// restarting at a buffer boundary can move a high-offset mean by an ULP.
pub(crate) fn column_sums<const N: usize>(
    x: ArrayView1<'_, f64>,
    terms: impl Fn(f64) -> [f64; N],
) -> [f64; N] {
    add([0.; N], pairwise(0, x.len(), &|i| terms(x[i])))
}
