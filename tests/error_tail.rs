use sklearn_rust::{
    Result,
    metrics::{TailComparison, squared_error_tail},
};

#[test]
fn misses_and_targets_differ_under_permutation_and_scaling() -> Result<()> {
    for order in [[0, 1, 2, 3, 4], [4, 2, 3, 1, 0], [2, 0, 4, 3, 1]] {
        for s in [1., 2_f64.powi(900), 2_f64.powi(-900), f64::from_bits(1)] {
            let y = order.map(|i| [0., 20., 30., 4., 1.][i] * s);
            let p = order.map(|i| [4., 23., 27., 5., 1.][i] * s);
            let result = squared_error_tail(&y, &p, 2, Some(&y))?;
            assert_eq!(result.share, Some(25. / 35.));
            assert_eq!(
                result.comparison,
                Some(TailComparison {
                    share: Some(18. / 35.),
                    overlap: 1.
                })
            );
        }
    }
    Ok(())
}

#[test]
fn perfect_ties_single_outlier_and_full_membership() -> Result<()> {
    let y = [0.; 4];
    let perfect = squared_error_tail(&y, &y, 2, Some(&[-0., 0., 0., 0.]))?;
    assert_eq!(perfect.share, None);
    assert_eq!(
        perfect.comparison,
        Some(TailComparison {
            share: None,
            overlap: 2.
        })
    );
    let p = [0., 0., 0., 7.];
    let result = squared_error_tail(&y, &p, 1, Some(&y))?;
    assert_eq!(result.share, Some(1.));
    assert_eq!(
        result.comparison,
        Some(TailComparison {
            share: Some(0.25),
            overlap: 0.25
        })
    );
    let full = squared_error_tail(&y, &p, 4, Some(&y))?;
    assert_eq!(
        full.comparison,
        Some(TailComparison {
            share: Some(1.),
            overlap: 4.
        })
    );
    let all = squared_error_tail(&y, &[1., -1., 1., -1.], 1, None)?;
    assert_eq!(all.share, Some(0.25));
    assert_eq!(all.comparison, None);
    Ok(())
}

#[test]
fn exact_residuals_before_squaring() -> Result<()> {
    let h = f64::MAX;
    let tail = squared_error_tail(&[h, h], &[-h, 0.], 1, None)?;
    assert_eq!(tail.share, Some(0.8));
    let close = squared_error_tail(&[h, h], &[-1., 0.], 1, Some(&[0., 1.]))?;
    assert_eq!(close.comparison.unwrap().overlap, 0.);
    Ok(())
}

#[test]
fn independently_sorted_integer_slices() -> Result<()> {
    fn weights(v: &[i32], k: usize) -> Vec<f64> {
        let mut sorted = v.to_vec();
        sorted.sort_unstable();
        let edge = sorted[v.len() - k];
        let high = v.iter().filter(|&&x| x > edge).count();
        let equal = v.iter().filter(|&&x| x == edge).count();
        v.iter()
            .map(|&x| {
                if x == edge {
                    (k - high) as f64 / equal as f64
                } else {
                    f64::from(x > edge)
                }
            })
            .collect()
    }
    for n in 1..=32 {
        let residuals: Vec<i32> = (0..n).map(|i| (i * 13 % 11) as i32 - 5).collect();
        let order: Vec<i32> = (0..n).map(|i| (i * 7 % 5) as i32).collect();
        let errors: Vec<_> = residuals.iter().map(|v| v * v).collect();
        let y: Vec<_> = residuals.iter().copied().map(f64::from).collect();
        let sort: Vec<_> = order.iter().copied().map(f64::from).collect();
        let share = |w: &[f64]| {
            w.iter()
                .zip(&errors)
                .map(|(a, &b)| a * f64::from(b))
                .sum::<f64>()
                / f64::from(errors.iter().sum::<i32>())
        };
        for k in 1..=n {
            let a = weights(&errors, k);
            let b = weights(&order, k);
            let result = squared_error_tail(&y, &vec![0.; n], k, Some(&sort))?;
            let cmp = result.comparison.unwrap();
            assert!((result.share.unwrap() - share(&a)).abs() < 1e-14);
            assert!((cmp.share.unwrap() - share(&b)).abs() < 1e-14);
            let overlap = a.iter().zip(&b).map(|(&i, &j)| i.min(j)).sum::<f64>();
            assert!((cmp.overlap - overlap).abs() < 1e-12);
        }
    }
    Ok(())
}

#[test]
fn reject_bad_lengths_counts_and_nonfinite_values() {
    let one = &[1.];
    assert!(squared_error_tail(&[], &[], 0, None).is_err());
    assert!(squared_error_tail(one, one, 0, None).is_err());
    assert!(squared_error_tail(one, one, 2, None).is_err());
    assert!(squared_error_tail(one, &[], 1, None).is_err());
    assert!(squared_error_tail(one, one, 1, Some(&[])).is_err());
    for v in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(squared_error_tail(&[v], one, 1, None).is_err());
        assert!(squared_error_tail(one, &[v], 1, None).is_err());
        assert!(squared_error_tail(one, one, 1, Some(&[v])).is_err());
    }
}
