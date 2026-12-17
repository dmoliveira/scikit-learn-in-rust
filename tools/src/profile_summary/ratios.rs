//! One time ratio per round. A seeded run randomizes which build goes first
//! in each two-round block, so the smallest resampling unit is a whole block.
use super::{median, median_in_place};
use anyhow::{Result, ensure};

// Check the explicit launch log, not the order of keys in a JSON object.
pub(super) fn check_orders<const N: usize>(
    orders: &[[String; N]],
    names: [&str; N],
    balanced: bool,
) -> Result<()> {
    for order in orders {
        ensure!(
            names.iter().all(|name| order.iter().any(|s| s == name)),
            "invalid engine order"
        );
    }
    if balanced {
        ensure!(
            orders.len() >= 4 && orders.len().is_multiple_of(2),
            "incomplete blocks"
        );
        for [first, second] in orders.as_chunks::<2>().0 {
            ensure!(
                first.iter().eq(second.iter().rev()),
                "engine order not reversed"
            );
        }
    }
    Ok(())
}

pub(super) fn describe(
    before: &[f64],
    after: &[f64],
    order: Option<&[(u64, usize)]>,
) -> Result<String> {
    let ratios: Vec<_> = before.iter().zip(after).map(|(a, b)| a / b).collect();
    ensure!(
        ratios.iter().all(|r| r.is_finite() && *r > 0.),
        "time ratio out of range"
    );
    // Keep per-round ratios in chronological order until after resampling.
    // Five blocks give 3,125 resamples; six give 46,656. Avoid unbounded
    // enumeration for longer runs and intervals based on very few blocks.
    let Some(order) = order.filter(|_| matches!(ratios.len(), 10 | 12)) else {
        return Ok(format!("{:.4}", median(ratios)));
    };
    if !balanced(order, ratios.len()) {
        return Ok(format!("{:.4} (order not verified)", median(ratios)));
    }
    let (lo, hi) = interval(&ratios);
    Ok(format!("{:.4} [{lo:.4}, {hi:.4}]", median(ratios)))
}

pub(super) fn balanced(order: &[(u64, usize)], rounds: usize) -> bool {
    rounds > 0
        && rounds.is_multiple_of(2)
        && order.len() == rounds * 2
        && order
            .as_chunks::<4>()
            .0
            .iter()
            .enumerate()
            .all(|(i, block)| {
                let r = 2 * i as u64 + 1;
                let a = block[0].1;
                let b = 1 - a;
                *block == [(r, a), (r, b), (r + 1, b), (r + 1, a)]
            })
}

#[derive(Debug, PartialEq)]
pub(super) struct Launch {
    pub baseline_first: f64,
    pub current_first: f64,
    pub first_over_second: f64,
}

// The split ratios keep baseline in the numerator. Only the last column
// swaps numerator with launch position, which can mask a build effect.
pub(super) fn by_position(before: &[f64], after: &[f64], order: &[(u64, usize)]) -> Option<Launch> {
    if before.len() != after.len() || !balanced(order, before.len()) {
        return None;
    }
    let mut split = [Vec::new(), Vec::new()];
    let mut mixed = Vec::with_capacity(before.len());
    for ((a, b), pair) in before.iter().zip(after).zip(order.as_chunks::<2>().0) {
        let first = pair[0].1;
        let ratio = a / b;
        let position = if first == 0 { ratio } else { b / a };
        if !ratio.is_finite() || ratio <= 0. || !position.is_finite() || position <= 0. {
            return None;
        }
        split[first].push(ratio);
        mixed.push(position);
    }
    let [a, b] = split;
    Some(Launch {
        baseline_first: median(a),
        current_first: median(b),
        first_over_second: median(mixed),
    })
}

// Leave the block order intact in the input. The statistic may sort its
// temporary sample: all slots are overwritten on the next draw.
pub(super) fn resamples<T: Copy, U>(
    data: &[T],
    mut statistic: impl FnMut(&mut [T]) -> U,
) -> Vec<U> {
    let pairs = data.as_chunks::<2>().0;
    let blocks = pairs.len();
    let draws = blocks.pow(blocks as u32);
    let mut sample = data.to_vec();
    let mut results = Vec::with_capacity(draws);
    // Each base-B digit chooses one of B blocks, with replacement.
    for mut code in 0..draws {
        for slot in sample.as_chunks_mut::<2>().0 {
            *slot = pairs[code % blocks];
            code /= blocks;
        }
        results.push(statistic(&mut sample));
    }
    results
}

pub(super) fn interval(ratios: &[f64]) -> (f64, f64) {
    let mut medians = resamples(ratios, median_in_place);
    medians.sort_unstable_by(f64::total_cmp);
    let percentile = |p: f64| {
        let rank = p * (medians.len() - 1) as f64;
        let low = medians[rank.floor() as usize];
        let high = medians[rank.ceil() as usize];
        low + (high - low) * rank.fract()
    };
    (percentile(0.025), percentile(0.975))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn percentiles_interpolate_between_block_medians() {
        // AA, AB, BA, BB have medians 1, 3, 3, 5.
        let (lo, hi) = interval(&[1., 1., 5., 5.]);
        assert!((lo - 1.15).abs() < 1e-12 && (hi - 4.85).abs() < 1e-12);
    }

    #[test]
    fn a_constant_speedup_does_not_imply_a_launch_penalty() {
        let order = [(1, 1), (1, 0), (2, 0), (2, 1)];
        let launch = by_position(&[4., 4.], &[1., 1.], &order).unwrap();
        assert_eq!(launch.baseline_first, 4.);
        assert_eq!(launch.current_first, 4.);
        assert_eq!(launch.first_over_second, 2.125);
    }

    #[test]
    fn block_resampling_preserves_a_first_worker_penalty() -> Result<()> {
        // The first build costs twice as much. Every complete block gives
        // a 2 and a 1/2, even when the same build starts successive blocks.
        let mut order = Vec::new();
        let mut times = [Vec::new(), Vec::new()];
        for (i, first) in [0, 1, 1, 0, 0, 1, 0].into_iter().enumerate() {
            for (j, side) in [first, 1 - first].into_iter().enumerate() {
                let round = (2 * i + j + 1) as u64;
                order.extend([(round, side), (round, 1 - side)]);
                times[side].push(2.);
                times[1 - side].push(1.);
            }
            let value = describe(&times[0], &times[1], Some(&order))?;
            if matches!(i, 4 | 5) {
                assert_eq!(value, "1.2500 [1.2500, 1.2500]");
            } else {
                assert_eq!(value, "1.2500");
            }
        }
        let (a, b) = (&times[0][..10], &times[1][..10]);
        assert_eq!(describe(a, b, None)?, "1.2500");
        let launch = by_position(a, b, &order[..20]).unwrap();
        assert_eq!(launch.baseline_first, 2.);
        assert_eq!(launch.current_first, 0.5);
        assert_eq!(launch.first_over_second, 2.);
        order.swap(2, 3);
        assert_eq!(by_position(a, b, &order[..20]), None);
        assert_eq!(
            describe(a, b, Some(&order[..20]))?,
            "1.2500 (order not verified)"
        );
        Ok(())
    }
}
