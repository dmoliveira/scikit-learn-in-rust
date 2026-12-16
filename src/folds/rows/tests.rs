use crate::{Array1, Labels, Matrix, Result, kfold, stratified_kfold};
use ndarray::s;
use std::cell::Cell;

struct Target<'a> {
    id: usize,
    copies: &'a Cell<usize>,
}

impl Clone for Target<'_> {
    fn clone(&self) -> Self {
        self.copies.set(self.copies.get() + 1);
        Self {
            id: self.id,
            copies: self.copies,
        }
    }
}

// Distinguish logical row/column errors even if a pair of values compares
// equal. These are payloads for the copy routine, not inputs to a learner.
fn reading(i: usize, j: usize) -> f64 {
    let code = (i * 101 + j) as u64;
    match code % 7 {
        0 => -0.,
        1 => 0.,
        2 => f64::from_bits(0x7ff8_0000_0000_0000 | code),
        _ => code as f64,
    }
}

fn check_rows(got: &Matrix, x: &Matrix, rows: &[usize]) {
    assert_eq!(got.dim(), (rows.len(), x.ncols()));
    for (row, &i) in got.rows().into_iter().zip(rows) {
        assert!(
            row.iter()
                .map(|v| v.to_bits())
                .eq(x.row(i).iter().map(|v| v.to_bits()))
        );
    }
}

#[test]
fn rolling_buffers_match_fresh_gathers_and_copy_only_the_replaced_targets() -> Result<()> {
    let mut reused = 0;
    let mut fresh = 0;
    for n in 2..=32 {
        let copies = Cell::new(0);
        let y = Array1::from_shape_fn(n * 3, |i| Target {
            id: usize::MAX - i,
            copies: &copies,
        })
        .slice_move(s![..;-3]);
        for x in [
            Matrix::from_shape_fn((n, 1), |(i, j)| reading(i, j)),
            Matrix::from_shape_fn((n, 5), |(i, j)| reading(i, j)),
            Matrix::from_shape_fn((5, n), |(j, i)| reading(i, j)).reversed_axes(),
            Matrix::from_shape_fn((n * 2, 15), |(i, j)| reading(i, j)).slice_move(s![..;-2, ..;-3]),
        ] {
            for k in 2..=n {
                let (before, baseline) = (reused, fresh);
                let mut start = 0;
                let mut left = k;
                let mut previous = 0;
                copies.set(0);
                kfold(n, k)?.visit(&x, &y, |fold| {
                    // Repeated ceiling division, independent of validation_range.
                    let len = (n - start).div_ceil(left);
                    let range = start..start + len;
                    let test: Vec<_> = range.clone().collect();
                    let train: Vec<_> = (0..n).filter(|i| !range.contains(i)).collect();
                    assert_eq!(fold.indices, test);
                    check_rows(&fold.train, &x, &train);
                    check_rows(&fold.test, &x, &test);
                    let moved = copies.replace(0);
                    assert_eq!(moved, if previous == len { len } else { train.len() });
                    reused += moved;
                    let direct = Array1::from_iter(train.iter().map(|&i| y[i].clone()));
                    fresh += copies.replace(0);
                    assert!(
                        fold.targets
                            .iter()
                            .map(|v| v.id)
                            .eq(direct.iter().map(|v| v.id))
                    );
                    start += len;
                    left -= 1;
                    previous = len;
                    Ok(())
                })?;
                assert_eq!((start, left), (n, 0));
                // Independent whole-pass counts: one complete build, or
                // two when the shorter blocks need different capacities.
                let q = n / k;
                let expected = if n.is_multiple_of(k) {
                    2 * (n - q)
                } else {
                    3 * n - 4 * q - 2
                };
                assert_eq!(reused - before, expected);
                assert_eq!(fresh - baseline, (k - 1) * n);
                assert!(expected <= fresh - baseline);
            }
        }
    }
    eprintln!("Training target copies: {reused} rolling, {fresh} from fresh gathers");
    Ok(())
}

#[test]
fn a_failed_visit_stops_before_copying_the_next_fold() -> Result<()> {
    // Sizes 3, 3, 2, 2, 2: stop before and after both kinds of transition.
    let x = Matrix::zeros((12, 2));
    let copies = Cell::new(0);
    let y = Array1::from_shape_fn(12, |id| Target {
        id,
        copies: &copies,
    });
    let plan = kfold(12, 5)?;
    for (fail, expected) in [9, 12, 22, 24, 26].into_iter().enumerate() {
        copies.set(0);
        let mut calls = 0;
        let result = plan.visit(&x, &y, |_| {
            calls += 1;
            if calls == fail + 1 {
                Err("fit failed")
            } else {
                Ok(())
            }
        });
        assert_eq!(result, Err("fit failed"));
        assert_eq!(calls, fail + 1);
        assert_eq!(copies.get(), expected);
    }
    Ok(())
}

#[test]
fn stratified_buffers_match_a_deal_followed_by_ordered_gathers() -> Result<()> {
    let x = Matrix::from_shape_fn((12, 14), |(j, i)| reading(i, j))
        .slice_move(s![..;-3, ..;2])
        .reversed_axes();
    let targets = Labels::from_shape_fn(14, |i| usize::MAX - i).slice_move(s![..;-2]);
    for code in 0..3_usize.pow(7) {
        let labels = Labels::from_shape_fn(7, |i| code / 3_usize.pow(i as u32) % 3);
        let groups: Vec<Vec<_>> = (0..7)
            .filter(|&i| (0..i).all(|j| labels[j] != labels[i]))
            .map(|i| (0..7).filter(|&j| labels[j] == labels[i]).collect())
            .collect();
        for k in 2..=groups.iter().map(Vec::len).max().unwrap() {
            let mut ids = [usize::MAX; 7];
            let mut cards = (0..7).map(|i| i % k);
            for rows in &groups {
                let mut assigned: Vec<_> = cards.by_ref().take(rows.len()).collect();
                assigned.sort_unstable();
                for (&i, f) in rows.iter().zip(assigned) {
                    ids[i] = f;
                }
            }
            let mut f = 0;
            stratified_kfold(&labels, k)?.visit(&x, &targets, |fold| {
                let (train, test): (Vec<_>, Vec<_>) = (0..7).partition(|&i| ids[i] != f);
                assert_eq!(fold.indices, test);
                check_rows(&fold.test, &x, &test);
                check_rows(&fold.train, &x, &train);
                assert!(
                    fold.targets
                        .iter()
                        .copied()
                        .eq(train.iter().map(|&i| targets[i]))
                );
                f += 1;
                Ok(())
            })?;
            assert_eq!(f, k);
        }
    }
    Ok(())
}
