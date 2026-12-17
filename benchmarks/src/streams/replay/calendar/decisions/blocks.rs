//! Keep the recorded losses exact through the inclusive 2.5% and 97.5%
//! order statistics. Only the reported contrasts and endpoints are rounded.
use super::{MIN_DAYS, pcg::Pcg64};
use num_bigint::BigInt;
use num_integer::Integer;
use num_rational::BigRational as Exact;
use num_traits::{ToPrimitive, Zero};
use std::collections::BTreeMap;

pub(super) type Bounds = BTreeMap<usize, [f64; 2]>;

pub(super) fn beats(bounds: &Bounds, threshold: f64) -> bool {
    [1, 2, 4]
        .iter()
        .all(|b| bounds.get(b).is_some_and(|ends| ends[1] < -threshold))
}

// Even a correctly rounded (residual - last) can lose a small term.
// Count units of 2^-1074; normal numbers have an implicit leading bit,
// and the least normal and the subnormals share the same unit.
fn units(loss: f64) -> BigInt {
    debug_assert!(loss.is_finite() && loss >= 0.);
    let bits = loss.to_bits();
    let exponent = ((bits >> 52) & 2047) as usize;
    let mantissa = bits & ((1 << 52) - 1);
    if exponent == 0 {
        BigInt::from(mantissa)
    } else {
        BigInt::from(mantissa | (1 << 52)) << (exponent - 1)
    }
}

#[derive(Default)]
pub(super) struct Difference {
    sum: BigInt,
    count: usize,
}

impl Difference {
    pub fn add(&mut self, residual: f64, last: f64) {
        self.sum += units(residual);
        self.sum -= units(last);
        self.count += 1;
    }

    pub fn mean(self) -> Option<Exact> {
        (self.count > 0).then(|| Exact::new(self.sum, BigInt::from(self.count) << 1074))
    }
}

pub(super) fn rounded(x: &Exact) -> f64 {
    x.to_f64().expect("mean of finite bounded errors")
}

pub(super) fn mean(days: &[Option<Exact>]) -> Option<f64> {
    let n = days.iter().flatten().count();
    (n > 0).then(|| rounded(&(days.iter().flatten().sum::<Exact>() / BigInt::from(n))))
}

// Sum each draw in common integer units. Keep the number of included
// dates separate: a missing day is neither a zero loss nor a shorter block.
struct Draw {
    sum: BigInt,
    count: usize,
}

fn percentile(draws: &mut [Draw], scale: &BigInt, k: usize) -> f64 {
    // The common scale cancels. With no missing dates the counts cancel too.
    let cmp = |a: &Draw, b: &Draw| {
        if a.count == b.count {
            a.sum.cmp(&b.sum)
        } else {
            (&a.sum * b.count).cmp(&(&b.sum * a.count))
        }
    };
    let exact = |d: &Draw| Exact::new(d.sum.clone(), scale * d.count);
    let rank = (draws.len() - 1) * k;
    // Only the two neighbors of the percentile matter. Selecting the upper
    // neighbor puts its predecessor at the maximum of the lower partition.
    let (lower, upper, _) = draws.select_nth_unstable_by(rank.div_ceil(40), cmp);
    let hi = exact(upper);
    let fraction = rank % 40;
    if fraction == 0 {
        return rounded(&hi);
    }
    let lo = exact(lower.iter().max_by(|a, b| cmp(a, b)).unwrap());
    rounded(&((lo * BigInt::from(40 - fraction) + hi * BigInt::from(fraction)) / BigInt::from(40)))
}

pub(super) fn intervals(days: &[Option<Exact>]) -> Bounds {
    if days.iter().flatten().count() < MIN_DAYS {
        return Bounds::new();
    }
    let scale = days
        .iter()
        .flatten()
        .fold(BigInt::from(1), |lcm, x| lcm.lcm(x.denom()));
    let values: Vec<_> = days
        .iter()
        .map(|d| d.as_ref().map(|x| x.numer() * (&scale / x.denom())))
        .collect();
    let mut result = Bounds::new();
    let mut rng = Pcg64::new(42);
    let n = days.len();
    for block in [1, 2, 4] {
        let mut draws = Vec::with_capacity(2000);
        for _ in 0..2000 {
            let mut sum = BigInt::zero();
            let mut count = 0;
            for offset in (0..n).step_by(block) {
                let start = rng.index(n - block);
                let take = block.min(n - offset);
                for x in values[start..start + take].iter().flatten() {
                    sum += x;
                    count += 1;
                }
            }
            if count != 0 {
                draws.push(Draw { sum, count });
            }
        }
        if draws.is_empty() {
            return Bounds::new();
        }
        result.insert(block, [1, 39].map(|k| percentile(&mut draws, &scale, k)));
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cancellation_before_average_and_subnormal_rounding() {
        let mut d = Difference::default();
        d.add(2_f64.powi(-46), 1000.);
        d.add(1000., 0.);
        assert_eq!(rounded(&d.mean().unwrap()), 2_f64.powi(-47));
        let mut d = Difference::default();
        d.add(f64::from_bits(3), 0.);
        d.add(0., 0.);
        assert_eq!(rounded(&d.mean().unwrap()).to_bits(), 2);
    }

    #[test]
    fn a_four_day_block_can_miss_every_strong_day() {
        let day = |saved: i32, n: i32| Some(Exact::new(BigInt::from(-saved), BigInt::from(n)));
        let mut days = vec![day(13, 100); 6];
        days.extend(vec![day(1, 20); 8]);
        assert_eq!(mean(&days), Some(-59. / 700.));
        let bounds = intervals(&days);
        assert_eq!(
            [1, 2, 4].map(|b| bounds[&b][1]),
            [-43. / 700., -39. / 700., -1. / 20.]
        );
        assert!(!beats(&bounds, 0.05));
    }

    #[test]
    fn a_daily_gain_of_exactly_one_bike_in_twenty_is_not_a_win() {
        for (gain, win) in [
            (1_f64.next_down(), false),
            (1., false),
            (1_f64.next_up(), true),
        ] {
            let mut day = Difference::default();
            day.add(0., gain);
            for _ in 1..20 {
                day.add(0., 0.);
            }
            let bounds = intervals(&vec![day.mean(); 14]);
            assert_eq!(bounds.len(), 3);
            assert!(bounds.values().all(|ends| *ends == [-gain / 20.; 2]));
            assert_eq!(beats(&bounds, 0.05), win);
        }
    }
}
