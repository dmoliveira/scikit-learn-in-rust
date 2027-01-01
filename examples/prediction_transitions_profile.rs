//! Run with `cargo run --release --example prediction_transitions_profile`.
//! Compare one pass over aligned rows with a direct loop using the same
//! sparse label storage. Generate inputs and check counts outside timing.
use sklearn_rust::metrics::prediction_transitions;
use std::{collections::BTreeMap, hint::black_box, time::Instant};

fn direct(y: &[usize], a: &[usize], b: &[usize]) -> BTreeMap<usize, [usize; 5]> {
    let mut counts = BTreeMap::new();
    for i in 0..y.len() {
        let slot = if a[i] == b[i] {
            usize::from(a[i] != y[i])
        } else if b[i] == y[i] {
            2
        } else if a[i] == y[i] {
            3
        } else {
            4
        };
        counts.entry(y[i]).or_insert([0; 5])[slot] += 1;
    }
    counts
}

fn elapsed<T>(f: impl Fn() -> T) -> u128 {
    let start = Instant::now();
    black_box(f());
    start.elapsed().as_micros()
}

fn main() {
    let mut seed = 1064_u32;
    let mut draw = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed >> 8) as usize
    };
    for classes in [8, 256] {
        let mut y = Vec::new();
        let mut a = Vec::new();
        let mut b = Vec::new();
        for _ in 0..1_000_000 {
            let label = usize::MAX - (draw() % classes) * 1009;
            y.push(label);
            a.push(if draw().is_multiple_of(5) { 0 } else { label });
            b.push(if draw().is_multiple_of(4) {
                draw() % 2
            } else {
                label
            });
        }
        let baseline = || direct(&y, &a, &b);
        let measure = || prediction_transitions(&y, &a, &b).unwrap();
        let report = measure();
        let expected = baseline();
        assert_eq!(expected.len(), report.by_true_label.len());
        for (label, c) in report.by_true_label {
            assert_eq!(
                expected[&label],
                [
                    c.kept_correct,
                    c.same_error,
                    c.fixed,
                    c.broken,
                    c.new_error_label
                ]
            );
        }
        let mut times = [0; 9];
        let mut base = [0; 9];
        for i in 0..times.len() {
            if i.is_multiple_of(2) {
                base[i] = elapsed(baseline);
                times[i] = elapsed(measure);
            } else {
                times[i] = elapsed(measure);
                base[i] = elapsed(baseline);
            }
        }
        base.sort_unstable();
        times.sort_unstable();
        println!(
            "{} rows, {classes} classes: median direct counts {} µs, complete report {} µs",
            y.len(),
            base[4],
            times[4]
        );
    }
}
