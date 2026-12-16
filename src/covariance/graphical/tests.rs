use super::*;
use std::cmp::Reverse;

#[test]
fn stable_refinement_matches_direct_choices_and_adjacent_boundaries() {
    // Each 3-bit digit chooses one of two penalties and a score in
    // {failed, -1, 0, 1}. The first fold identifies the evaluation, so
    // swapping duplicate rows is detectable even when their means match.
    for n in 1..=5 {
        for code in 0..1_usize << (3 * n) {
            let alpha = |i: usize| 1 + ((code >> (3 * i + 2)) & 1);
            let rank = |i: usize| (code >> (3 * i)) & 3;
            let row = |i: usize| {
                let other = if rank(i) == 0 {
                    [f64::NEG_INFINITY, f64::INFINITY, f64::NAN][i % 3]
                } else {
                    2. * (rank(i) as f64 - 2.) - i as f64
                };
                PathRow::new(alpha(i) as f64, crate::array![i as f64, other])
            };
            // Independent of sorting: count all evaluations that precede i.
            let position = |i| {
                (0..n)
                    .filter(|&j| (Reverse(alpha(j)), j) < (Reverse(alpha(i)), i))
                    .count()
            };
            let finite = (0..n).filter(|&i| rank(i) > 0);
            let winner = finite
                .clone()
                .max_by_key(|&i| (rank(i), Reverse(alpha(i)), i));
            let rightmost = finite.clone().map(position).max();
            for cut in 0..n {
                let mut path: Vec<_> = (0..cut).map(row).collect();
                if cut > 0 {
                    let prior = select_path(&mut path);
                    if finite.clone().all(|i| i >= cut) {
                        assert!(prior.is_err());
                        continue;
                    }
                    prior.unwrap();
                }
                path.extend((cut..n).map(row));
                let decision = select_path(&mut path);
                for i in 0..n {
                    let saved = &path[position(i)];
                    assert_eq!(saved.alpha, alpha(i) as f64);
                    assert_eq!(saved.scores[0], i as f64);
                    assert_eq!(saved.mean.is_finite(), rank(i) != 0);
                }
                let Some(w) = winner else {
                    assert!(decision.is_err());
                    continue;
                };
                let (best, last) = decision.unwrap();
                assert_eq!(best, position(w));
                assert_eq!(last, rightmost.unwrap());
                // Only a later finite score permits looking one step back.
                // The next smaller neighbor can itself have failed.
                let later = finite.clone().any(|j| position(j) > best);
                let upper = if later { best.saturating_sub(1) } else { best };
                let lower = if best + 1 < n {
                    path[best + 1].alpha
                } else {
                    0.01 * alpha(w) as f64
                };
                assert_eq!(bracket(&path, best, last), (path[upper].alpha, lower));
            }
        }
    }
}
