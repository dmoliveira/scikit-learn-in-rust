use super::{Bin, BinaryCalibration, Sum};
use std::process::Command;

// Exhaust every forecast in a five-point grid, without optimizing over
// the two labels separately. Endpoints are closed here: the uniform-edge
// successor and the rounding of compensated sums are checked separately.
#[test]
#[ignore = "requires cargo xtask proofs and the pinned Lake toolchain"]
fn lean_brier_extrema_match_integer_losses_and_both_equality_cases() {
    let output = Command::new("lake")
        .args(["env", "lean", "--run", "benchmarks/check_brier_bin.lean"])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    type Trace = (usize, usize, usize, usize, Vec<[usize; 3]>);
    let (mut summaries, mut assignments, mut off_grid, mut reloads) = (0, 0, 0, 0);
    let mut worst = 0_f64;
    for line in std::str::from_utf8(&output.stdout).unwrap().lines() {
        let (lo, hi, n, pos, frames): Trace = serde_json::from_str(line).unwrap();
        let neg = n - pos;
        let width = (hi - lo) / 4;
        assert_eq!(frames.len(), 4 * n + 1);
        let mut reached = vec![[false; 2]; frames.len()];
        for mut code in 0..5_usize.pow(n as u32) {
            let mut at = 0;
            let mut loss = 0;
            let mut interior = 0;
            let mut forecasts = [0; 6];
            for (row, p) in forecasts[..n].iter_mut().enumerate() {
                let step = code % 5;
                code /= 5;
                *p = lo + step * width;
                at += step;
                loss += p.abs_diff(if row < neg { 0 } else { 16 }).pow(2);
                interior += usize::from(*p != lo && *p != hi);
            }
            let (a, b) = forecasts[..n].split_at(neg);
            let constant = |rows: &[usize]| rows.windows(2).all(|w| w[0] == w[1]);
            let least = constant(a)
                && constant(b)
                && (a.iter().all(|&p| p == lo) || b.iter().all(|&p| p == hi));
            let greatest =
                interior <= 1 && (a.iter().all(|&p| p == hi) || b.iter().all(|&p| p == lo));
            let [num, den, max] = frames[at];
            assert!(num <= loss * den && loss <= max);
            assert_eq!(num == loss * den, least);
            assert_eq!(loss == max, greatest);
            reached[at][0] |= least;
            reached[at][1] |= greatest;
            assignments += 1;
        }
        for (step, &[num, den, max]) in frames.iter().enumerate() {
            assert!(reached[step][1]);
            off_grid += usize::from(!reached[step][0]);
            let probability = Sum {
                value: (n * lo + step * width) as f64 / 16.,
                correction: 0.,
            };
            let bin = Bin {
                count: n,
                positives: pos,
                probability,
            };
            let min = num as f64 / (256 * den) as f64;
            let max = max as f64 / 256.;
            let (low, high) = bin.loss_bounds(lo as f64 / 16., hi as f64 / 16.).unwrap();
            let error = (min - low).abs().max((max - high).abs());
            assert!(error <= 8. * f64::EPSILON * n as f64, "{line} step={step}");
            worst = worst.max(error);
            summaries += 1;
            if (lo, hi) == (0, 16) {
                // Use the actual public loader for both sharp endpoints
                // and corruptions inside the trivial [0,n] interval.
                for (value, ok) in [
                    (min, true),
                    (max, true),
                    (min - 1e-6, false),
                    (max + 1e-6, false),
                ] {
                    if !(0.0..=n as f64).contains(&value) {
                        continue;
                    }
                    let mut state = BinaryCalibration::new(1).unwrap();
                    state.rows = n;
                    state.bins[0] = bin;
                    state.loss.value = value;
                    let bytes = serde_json::to_vec(&state).unwrap();
                    let load = serde_json::from_slice::<BinaryCalibration>(&bytes);
                    assert_eq!(load.is_ok(), ok, "{state:?}");
                    reloads += 1;
                }
            }
        }
    }
    assert_eq!(summaries, 4760);
    println!(
        "{assignments} grid assignments, {summaries} summaries, {off_grid} off-grid minima, \
         {reloads} reloads, max absolute error {worst:e}"
    );
}

#[test]
fn reachable_bins_and_one_step_support_violations() {
    let mut checked = 0;
    let mut wrong_bin = 0;
    let mut doubled = 0;
    for bins in [1, 2, 3, 7, 10, 17, 31] {
        let empty = BinaryCalibration::new(bins).unwrap();
        let mut lo = 0_f64;
        for i in 0..bins {
            let hi = empty.edges.get(i).copied().unwrap_or(1.);
            let points = [lo, lo.next_up(), lo.midpoint(hi), hi.next_down(), hi];
            for n in [1, 2, 3, 7, 17] {
                for pos in 0..=n {
                    for a in points {
                        for b in points {
                            let mut state = empty.clone();
                            for j in 0..n {
                                let y = usize::from(j < pos);
                                state.partial_fit_one(y, [a, b][y]).unwrap();
                            }
                            assert_eq!(state.bins[i].count, n);
                            state
                                .validate()
                                .unwrap_or_else(|e| panic!("{e}: {state:?}"));
                            checked += 1;
                        }
                    }
                }
                for (p, adjacent) in [
                    (lo, i.checked_sub(1)),
                    (hi, (i + 1 < bins).then_some(i + 1)),
                ] {
                    if let Some(other) = adjacent {
                        let mut moved = empty.clone();
                        for _ in 0..n {
                            moved.partial_fit_one(0, p).unwrap();
                        }
                        // All forecasts miss the adjacent interval by one
                        // binary64 step even if their rounded mean does not.
                        moved.bins.swap(i, other);
                        assert!(moved.validate().is_err());
                        wrong_bin += 1;
                    }
                }
            }
            for p in points {
                for y in [0, 1] {
                    let mut state = empty.clone();
                    for _ in 1..usize::BITS {
                        state.partial_fit_one(y, p).unwrap();
                        state.merge(&state.clone()).unwrap();
                        state
                            .validate()
                            .unwrap_or_else(|e| panic!("{e}: {state:?}"));
                        doubled += 1;
                    }
                }
            }
            lo = hi.next_up();
        }
    }
    println!("{checked} small bins, {wrong_bin} displaced bins, {doubled} doubled shards");
}

#[test]
fn singleton_losses_and_near_perfect_merges_across_underflow() {
    let (mut exact, mut rejected, mut merged) = (0, 0, 0);
    for exponent in 0..=1023_u64 {
        let center = f64::from_bits(exponent << 52);
        for p in [center.next_down(), center, center.next_up()] {
            if !(0.0..=1.0).contains(&p) {
                continue;
            }
            for bins in [1, 2, 7] {
                for y in [0, 1] {
                    let mut state = BinaryCalibration::new(bins).unwrap();
                    state.partial_fit_one(y, p).unwrap();
                    let d = p - y as f64;
                    let loss = d * d;
                    assert_eq!(state.loss.value, loss);
                    state.validate().unwrap();
                    exact += 1;
                    state.loss.value = if loss == 0. {
                        f64::from_bits(1)
                    } else {
                        loss.next_down()
                    };
                    assert!(state.validate().is_err());
                    rejected += 1;
                    state.loss.value = loss;
                    let mut other = BinaryCalibration::new(bins).unwrap();
                    for (label, forecast) in [(0, p / 2.), (1, 1.), (1, 1_f64.next_down())] {
                        other.partial_fit_one(label, forecast).unwrap();
                        let mut pair = state.clone();
                        pair.merge(&other).unwrap();
                        pair.validate().unwrap_or_else(|e| panic!("{e}: {pair:?}"));
                        merged += 1;
                    }
                }
            }
        }
    }
    println!("{exact} singletons, {rejected} adjacent losses rejected, {merged} merges");
}
