use super::*;

#[test]
fn largest_remainders_respect_integer_shares_and_capacities() {
    // Compare to exact rational shares. A floating tie may break either
    // way here; the seeded fixtures below additionally pin its outcome.
    for a in 1..=9 {
        for b in 1..=9 {
            for c in 1..=9 {
                let counts = [a, b, c];
                let n = a + b + c;
                for draws in 1..=n {
                    let products = counts.map(|v| v * draws);
                    let sizes = quotas(&counts, draws, &mut Mt19937::new(7));
                    assert_eq!(sizes.iter().sum::<usize>(), draws);
                    for i in 0..3 {
                        assert!(sizes[i] <= counts[i]);
                        assert!((sizes[i] * n).abs_diff(products[i]) < n);
                        if sizes[i] * n > products[i] {
                            for j in 0..3 {
                                if sizes[j] * n < products[j] {
                                    assert!(products[i] % n >= products[j] % n);
                                }
                            }
                        }
                    }
                    let remaining: Vec<_> =
                        counts.iter().zip(sizes).map(|(n, used)| n - used).collect();
                    if draws < n {
                        assert_eq!(
                            quotas(&remaining, n - draws, &mut Mt19937::new(11)),
                            remaining
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn declared_gaps_do_not_change_the_split_or_the_random_stream() {
    // All seven-row labelings, including a sole observed class encoded
    // as 1 or 2. Re-encode observed classes densely as an independent run.
    for code in 0..3_usize.pow(7) {
        let y = Labels::from_shape_fn(7, |i| code / 3_usize.pow(i as u32) % 3);
        let counts = [0, 1, 2].map(|j| y.iter().filter(|&&v| v == j).count());
        let keys: Vec<_> = (0..3).filter(|&j| counts[j] > 0).collect();
        let dense = y.mapv(|v| keys.iter().position(|&j| j == v).unwrap());
        for count in 1..7 {
            let fraction = count as f64 / 7.;
            let valid = !counts.contains(&1) && keys.len() <= count.min(7 - count);
            let mut rng = Mt19937::new(31);
            let mut train: Vec<_> = (0..7).collect();
            let held = split(&mut train, Some((&y, 3)), fraction, &mut rng);
            assert_eq!(held.is_ok(), valid);
            if let Ok(held) = held {
                assert_eq!(held.len(), count);
                let mut all = [train.as_slice(), &held].concat();
                all.sort_unstable();
                assert_eq!(all, [0, 1, 2, 3, 4, 5, 6]);
                let mut other = (0..7).collect();
                let mut stream = Mt19937::new(31);
                let check = split(
                    &mut other,
                    Some((&dense, keys.len())),
                    fraction,
                    &mut stream,
                );
                assert_eq!((train, held), (other, check.unwrap()));
                assert_eq!(rng.uniform(), stream.uniform());
            }
        }
    }
}

#[test]
fn seeded_shuffles_include_ties_initialization_and_the_second_pass() -> Result<()> {
    // scikit-learn 1.10.0 train_test_split(..., stratify=y) with RandomState.
    let mut rng = Mt19937::new(5);
    let mut ids = (0..12).collect();
    let y = Labels::from_shape_fn(12, |i| i % 4);
    let held = split(&mut ids, Some((&y, 4)), 0.5, &mut rng)?;
    assert_eq!(ids, [11, 0, 10, 5, 8, 1]);
    assert_eq!(held, [2, 6, 4, 3, 9, 7]);
    assert_eq!(rng.uniform(), 0.4413092228959531);

    let mut rng = Mt19937::new(3);
    for _ in 0..5 {
        rng.uniform();
    }
    let mut ids = (0..9).collect();
    let y = Labels::from_shape_fn(9, |i| i % 2);
    let held = split(&mut ids, Some((&y, 2)), 1. / 3., &mut rng)?;
    assert_eq!(ids, [1, 2, 8, 3, 7, 0]);
    assert_eq!(held, [4, 6, 5]);
    assert_eq!(rng.uniform(), 0.21557700841491878);

    // 15/44*44 rounds to 14.999999999999998 twice. A shortcut that just
    // takes the remaining counts gives the same sizes but different rows.
    let mut rng = Mt19937::new(13);
    let mut ids = (0..88).collect();
    let y = Labels::from_shape_fn(88, |i| i / 30);
    let held = split(&mut ids, Some((&y, 3)), 0.5, &mut rng)?;
    assert_eq!(&ids[..6], [55, 83, 4, 21, 85, 7]);
    assert_eq!(&held[..6], [50, 51, 25, 57, 37, 49]);
    assert_eq!(rng.uniform(), 0.98839598427672);
    Ok(())
}

#[test]
fn a_valid_split_can_leave_a_class_out_of_either_side() -> Result<()> {
    let y = Labels::from_shape_fn(12, |i| usize::from(i >= 2));
    for count in [2, 10] {
        let mut train = (0..12).collect();
        let held = split(
            &mut train,
            Some((&y, 2)),
            count as f64 / 12.,
            &mut Mt19937::new(42),
        )?;
        assert_eq!(held.len(), count);
        assert_eq!(
            train.iter().filter(|&&i| y[i] == 0).count(),
            2 * usize::from(count == 2)
        );
        assert_eq!(
            held.iter().filter(|&&i| y[i] == 0).count(),
            2 * usize::from(count == 10)
        );
    }
    Ok(())
}
