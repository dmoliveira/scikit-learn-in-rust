use super::{Heaps, Index, RollingErrorRank};
use std::{collections::BTreeSet, process::Command};

// Run the real guards on each attempted input, including invalid words
// after count overflow. The Lean trace gives the exact chronological
// suffix, so a rejected write cannot hide behind an unchanged rank.
#[test]
#[ignore = "requires cargo xtask proofs and the pinned Lake toolchain"]
fn lean_rank_guards_match_rejected_and_accepted_receipts() {
    let output = Command::new("lake")
        .args(["env", "lean", "--run", "benchmarks/check_rank_guard.lean"])
        .arg(usize::BITS.to_string())
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    type Frame = (u64, bool, u8, usize, Option<u64>, Vec<u64>);
    type Case = (usize, usize, Vec<u64>, Vec<Frame>);
    let mut seen = BTreeSet::new();
    let mut counts = [0; 3];
    let mut precedence = 0;
    for line in std::str::from_utf8(&output.stdout).unwrap().lines() {
        let (rank, initial, raw, frames): Case = serde_json::from_str(line).unwrap();
        assert_eq!(frames.len(), 19);
        assert_eq!(raw.len(), initial.min(4));
        let mut small = RollingErrorRank::new(4, rank).unwrap();
        let mut large = small.clone();
        large.index = Index::Heaps(Heaps::new(4));
        for state in [&mut small, &mut large] {
            for &word in &raw {
                state.partial_fit_one(f64::from_bits(word)).unwrap();
            }
            state.count = initial;
        }
        let mut previous = -0.0_f64;
        for (word, before, outcome, count, answer, tail) in frames {
            let x = f64::from_bits(word);
            assert_eq!(previous.total_cmp(&x).is_le(), before);
            previous = x;
            seen.insert((initial != 0, word));
            counts[outcome as usize] += 1;
            precedence += usize::from(outcome == 1 && small.count() == usize::MAX);
            let expected = match outcome {
                0 => Ok(()),
                1 => Err("expected a finite nonnegative absolute error"),
                2 => Err("sample count overflow"),
                _ => unreachable!(),
            };
            for state in [&mut small, &mut large] {
                assert_eq!(state.partial_fit_one(x), expected, "{word:#x}");
                assert_eq!(state.count(), count);
                assert!(state.errors().map(f64::to_bits).eq(tail.iter().copied()));
                assert_eq!(state.value().map(f64::to_bits), answer);
            }
        }
    }
    for exponent in 0..2048 {
        for sign in [0, 1_u64 << 63] {
            for fraction in [0, 1, (1 << 51) - 1, 1 << 51, (1 << 52) - 1] {
                let word = sign | (exponent << 52) | fraction;
                assert!(seen.contains(&(false, word)) && seen.contains(&(true, word)));
            }
        }
    }
    assert_eq!(counts.iter().sum::<usize>(), 2048 * 2 * 19);
    assert!(counts.iter().all(|&n| n > 0) && precedence > 0);
    println!(
        "recorded {} invalid {} overflow {}; invalid at the count limit {precedence}",
        counts[0], counts[1], counts[2]
    );
}
