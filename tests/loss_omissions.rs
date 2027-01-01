use sklearn_rust::{
    Result, Vector, array,
    metrics::{MeanLossComparison, leave_one_group_out_loss},
};
use std::collections::BTreeSet;

// Integer fixtures keep the two slow filtered sums exact.
fn oracle(a: &Vector, b: &Vector, ids: &[usize], drop: Option<usize>) -> MeanLossComparison {
    let keep = || (0..ids.len()).filter(|&i| Some(ids[i]) != drop);
    let rows = keep().count();
    let sum = |x: &Vector| keep().map(|i| x[i]).sum::<f64>();
    let (x, y) = (sum(a), sum(b));
    MeanLossComparison {
        rows,
        reference_mean: x / rows as f64,
        candidate_mean: y / rows as f64,
        gain: (x - y) / rows as f64,
        relative_gain: if x == 0. { None } else { Some((x - y) / x) },
    }
}

#[test]
fn station_reversal_and_building_omissions() -> Result<()> {
    let a = array![10., 10., 2., 2.];
    let b = array![6., 6., 3., 3.];
    let stations = [7, 7, 9, usize::MAX];
    let report = leave_one_group_out_loss(&a, &b, &stations)?;
    assert_eq!(report.full.relative_gain, Some(0.25));
    assert_eq!(report.omissions[0].retained.relative_gain, Some(-0.5));
    assert_eq!(report.omissions[1].retained.gain, 7. / 3.);
    for ids in [stations, [1, 2, 3, 4]] {
        for order in [[0, 1, 2, 3], [3, 1, 0, 2]] {
            let keys = order.map(|i| ids[i]);
            let permute = |v: &Vector| Vector::from_iter(order.map(|i| v[i]));
            for (x, y) in [(&a, &b), (&b, &a), (&a, &a)] {
                let result = leave_one_group_out_loss(&permute(x), &permute(y), &keys)?;
                assert_eq!(result.full, oracle(x, y, &ids, None));
                let unique: BTreeSet<_> = ids.into_iter().collect();
                assert_eq!(result.omissions.len(), unique.len());
                for (item, id) in result.omissions.iter().zip(unique) {
                    assert_eq!(item.excluded_group, id);
                    assert_eq!(item.retained, oracle(x, y, &ids, Some(id)));
                }
            }
        }
    }
    Ok(())
}

#[test]
fn large_group_cannot_erase_tiny_retained_losses() -> Result<()> {
    let tiny = f64::from_bits(1);
    let a = array![f64::MAX, f64::MAX, 4. * tiny, 2. * tiny];
    let b = array![f64::MAX, f64::MAX, tiny, tiny];
    let result = leave_one_group_out_loss(&a, &b, &[0, 0, 1, 2])?;
    assert_eq!(result.full.gain, tiny);
    let kept = result.omissions[0].retained;
    assert_eq!(kept.reference_mean, 3. * tiny);
    assert_eq!(kept.candidate_mean, tiny);
    assert_eq!(kept.gain, 2. * tiny);
    assert_eq!(kept.relative_gain, Some(2. / 3.));
    let zero = leave_one_group_out_loss(&array![0., tiny], &array![2., f64::MAX], &[0, 1])?;
    assert_eq!(zero.omissions[0].retained.relative_gain, None);
    assert_eq!(zero.omissions[1].retained.relative_gain, None);
    assert_eq!(zero.omissions[1].retained.gain, -2.);
    Ok(())
}

#[test]
fn relative_gain_checks_the_exact_boundary_before_rounding() -> Result<()> {
    for extra in [0., 1., 2.] {
        // The exact ratios are -MAX + 1, -MAX and -MAX - 1. All round to -MAX.
        let expected = (extra <= 1.).then_some(-f64::MAX);
        let full = leave_one_group_out_loss(&array![1., 0.], &array![f64::MAX, extra], &[0, 1])?;
        let grouped = leave_one_group_out_loss(
            &array![1., 0., 3.],
            &array![f64::MAX, extra, 3.],
            &[0, 1, 2],
        )?;
        assert_eq!(full.full.relative_gain, expected);
        assert_eq!(full.full.gain, -f64::MAX / 2.);
        assert_eq!(grouped.omissions[2].retained, full.full);
    }
    Ok(())
}

#[test]
fn rejects_invalid_pairs_and_missing_groups() {
    let a = array![1., 2.];
    for ids in [&[0][..], &[0, 0], &[0, 1, 2]] {
        assert!(leave_one_group_out_loss(&a, &a, ids).is_err());
    }
    let empty = Vector::zeros(0);
    assert!(leave_one_group_out_loss(&empty, &empty, &[]).is_err());
    for bad in [
        array![0.],
        array![0., -1.],
        array![f64::NAN, 0.],
        array![0., f64::INFINITY],
    ] {
        assert!(leave_one_group_out_loss(&a, &bad, &[0, 1]).is_err());
        assert!(leave_one_group_out_loss(&bad, &a, &[0, 1]).is_err());
    }
}
