//! Resolve equal rounded lengths from the original coordinates. For example,
//! 2^60 is closer to 1 than to 0, but both subtractions give the same f64.
use super::{Batch, Distances, Squared};
use crate::{csr::Features, reduction::roundoff};
use std::sync::OnceLock;

// Only centers involved in a tie need an exact norm. Store its occupied
// words once so a sparse query need only visit its own nonzero coordinates.
#[derive(Default)]
pub(super) struct Norms {
    integral: OnceLock<bool>,
    exact: OnceLock<Vec<OnceLock<Norm>>>,
}

#[derive(PartialEq)]
struct Norm {
    offset: usize,
    words: Box<[u64]>,
}

impl Distances<'_> {
    #[cold]
    pub(super) fn resolve(
        &self,
        i: usize,
        mut first: usize,
        last: usize,
        best: f64,
        distances: impl Iterator<Item = f64>,
    ) -> usize {
        // On integer data, every term of a small sum of squares is exact.
        // For CSR this must hold for the cached norms as well. Check just
        // once per set of centers and once per tied row, e.g. one-hot data.
        const LIMIT: f64 = (1_u64 << 53) as f64;
        if best < LIMIT
            && *self.norms.integral.get_or_init(|| {
                self.energy.iter().all(|z| z.sum < LIMIT)
                    && self.centers.iter().all(|v| v.trunc() == *v)
            })
        {
            let mut integral = true;
            self.x.visit(i, |_, v| integral &= v.trunc() == v);
            if integral {
                return first;
            }
        }
        if last > first + 1 {
            for (j, d) in distances.enumerate().take(last).skip(first + 1) {
                if d == best && self.closer(i, j, first) {
                    first = j;
                }
            }
        }
        if self.closer(i, last, first) {
            last
        } else {
            first
        }
    }

    fn norm(&self, j: usize) -> &Norm {
        let cache = self
            .norms
            .exact
            .get_or_init(|| (0..self.centers.nrows()).map(|_| OnceLock::new()).collect());
        cache[j].get_or_init(|| {
            let mut sum = Gap([0; 67]);
            for &z in self.centers.row(j) {
                if z != 0. {
                    sum.product(z, z, 0);
                }
            }
            let words = sum.words();
            let offset = words.iter().position(|&w| w != 0).unwrap_or(0);
            let end = words.iter().rposition(|&w| w != 0).map_or(0, |i| i + 1);
            Norm {
                offset,
                words: words[offset..end].into(),
            }
        })
    }

    #[cold]
    pub(super) fn closer(&self, i: usize, j: usize, k: usize) -> bool {
        let (a, b) = (self.centers.row(j), self.centers.row(k));
        if a.len() == 1 {
            let q = match self.x {
                Features::Dense(x) => x[[i, 0]],
                Features::Sparse(x) => x.value(i, 0),
            };
            // Compare signed distances to the two endpoints, including the
            // residual when the query is almost exactly their midpoint.
            let (left, right) = (q - a[0], b[0] - q);
            let order = if left == right {
                roundoff(q, -a[0], left) - roundoff(b[0], -q, right)
            } else {
                left - right
            };
            return (a[0] < b[0] && order < 0.) || (a[0] > b[0] && order > 0.);
        }

        // Cancel q² on each axis. Keep the remaining products exact: even a
        // square below the subnormal range can decide after other axes cancel.
        let (left, right) = (self.norm(j), self.norm(k));
        let mut gap = Gap([0; 67]);
        let mut shared = true;
        self.x.visit(i, |c, q| {
            if q != 0. && a[c] != b[c] {
                shared = false;
                gap.product(-q, a[c], 1);
                gap.product(q, b[c], 1);
            }
        });
        if shared && left == right {
            return false;
        }
        for (norm, sign) in [(left, 1), (right, -1)] {
            for (digit, &word) in gap.0[norm.offset..].iter_mut().zip(&norm.words) {
                *digit += sign * i128::from(word);
            }
        }
        gap.negative()
    }
}

impl Batch<'_> {
    // Symmetric data (e.g. one-hot rows) can tie at every draw. If the
    // coordinates and weights are multiples of x and w, all exact costs
    // lie on a grid of step x²w. A binary remainder is exact, so Euclid's
    // algorithm finds a shared step even for a non-integer row scale.
    #[cold]
    pub(super) fn trial_limit(self) -> f64 {
        fn step(mut a: f64, v: f64) -> f64 {
            let mut b = v.abs();
            if a == b || b == 0. {
                return a;
            }
            while a != 0. {
                (a, b) = (b % a, a);
            }
            b
        }
        let (mut x, mut w) = (0., 0.);
        for i in 0..self.len() {
            self.x.visit(self.row(i), |_, v| x = step(x, v));
            w = step(w, self.weight(i));
        }
        // With normal terms each summand incurs at most p+n+4 rounding
        // factors (including two for the squared subtraction). Minima and
        // positive sums preserve relative bounds. Below this limit the two
        // errors together are less than one step, proving an exact tie.
        let error = f64::EPSILON * (self.x.shape().1 + self.len() + 4) as f64;
        let unit = x * x * w;
        if error >= 0.125 || x * x < 2. * f64::MIN_POSITIVE || !unit.is_normal() {
            return 0.;
        }
        unit / (8. * error)
    }

    // Compare the two possible extensions of the same set of seeds. A
    // rounded minimum doesn't identify which seed was really closest, so
    // revisit the selected rows only on a tie. Keep no exact per-row state.
    #[cold]
    pub(super) fn better_trial(
        self,
        seeds: &[usize],
        next: usize,
        best: usize,
        closest: &[Squared],
    ) -> bool {
        // A weighted square has three binary64 factors. In units of
        // 2^-3222, 101 words also cover both row and column counts.
        let mut gap = Gap([0; 101]);
        for (i, &old) in closest.iter().enumerate() {
            let w = self.weight(i);
            if !old.positive() || w == 0. {
                continue;
            }
            let row = self.row(i);
            let mut norm = Gap([0; 67]);
            self.x.visit(row, |_, q| {
                if q != 0. {
                    norm.product(q, q, 0);
                }
            });
            let square = |center| {
                let mut sum = norm;
                self.x.visit(center, |c, z| {
                    if z != 0. {
                        let q = match self.x {
                            Features::Dense(x) => x[[row, c]],
                            Features::Sparse(x) => x.value(row, c),
                        };
                        sum.product(z, z, 0);
                        if q != 0. {
                            sum.product(-q, z, 1);
                        }
                    }
                });
                // Most significant first for lexicographic comparison.
                let mut words = sum.words();
                words.reverse();
                words
            };
            let a = square(self.row(next));
            let b = square(self.row(best));
            if a == b {
                continue;
            }
            let prior = seeds.iter().copied().map(square).min().unwrap();
            let (m, shift) = parts(w);
            for (j, (a, b)) in a.min(prior).iter().zip(b.min(prior)).rev().enumerate() {
                if *a != b {
                    gap.add((i128::from(*a) - i128::from(b)) * m, shift + 64 * j);
                }
            }
        }
        gap.negative()
    }
}

// Each binary64 value is a signed 53-bit integer times 2^(shift - 1074).
// Products occupy at most 4196 bits in units of 2^-2148. Another 67 bits
// suffice for doubling and summing four terms per coordinate.
#[derive(Clone, Copy)]
struct Gap<const N: usize>([i128; N]);

fn parts(x: f64) -> (i128, usize) {
    let bits = x.abs().to_bits();
    let exp = (bits >> 52) as usize;
    let mantissa = (bits & ((1 << 52) - 1)) | (u64::from(exp != 0) << 52);
    let m = i128::from(mantissa);
    (if x < 0. { -m } else { m }, exp.saturating_sub(1))
}

impl<const N: usize> Gap<N> {
    fn product(&mut self, a: f64, b: f64, double: usize) {
        let (a, i) = parts(a);
        let (b, j) = parts(b);
        self.add(a * b, i + j + double);
    }

    fn add(&mut self, p: i128, bit: usize) {
        let (word, shift) = (bit / 64, bit % 64);
        // Split into base-2^64 digits with a signed top digit. There
        // are fewer than 2^60 rows or columns and at most three weighted
        // digits per row in a bin, so no i128 bin can overflow.
        let high = p >> (64 - shift);
        self.0[word] += i128::from((p << shift) as u64);
        self.0[word + 1] += i128::from(high as u64);
        self.0[word + 2] += high >> 64;
    }

    fn words(self) -> [u64; N] {
        let mut carry = 0;
        self.0.map(|v| {
            let total = carry + v;
            carry = total >> 64;
            total as u64
        })
    }

    fn negative(&self) -> bool {
        // Arithmetic shifts propagate borrows. A zero gap is a true tie.
        self.0.iter().fold(0, |carry, digit| (carry + digit) >> 64) < 0
    }
}
