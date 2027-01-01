use sklearn_rust::{
    Labels, Result, Vector, array,
    metrics::{AucComparison, PairedAucBootstrap, roc_auc_score_with_sample_weight},
};

#[test]
fn changing_group_mix_reverses_the_preferred_ranking() -> Result<()> {
    let table = PairedAucBootstrap::new(
        &array![1, 0, 1, 0],
        &array![9., 3., 4., 5.],
        &array![3., 4., 8., 2.],
        &[7, 7, 42, 42],
    )?
    .prepare_mixes()?;
    assert_eq!(table.groups(), &[7, 42]);
    for scale in [1., 1e200, 1e-200, f64::from_bits(1)] {
        for (left, right, first, second, difference) in [
            (1., 1., 0.75, 0.75, 0.),
            (1., 2., 5. / 9., 8. / 9., -1. / 3.),
            (2., 1., 8. / 9., 5. / 9., 1. / 3.),
            (1., 0., 1., 0., 1.),
            (0., 1., 0., 1., -1.),
        ] {
            assert_eq!(
                table.compare(&[scale * left, scale * right])?,
                Some(AucComparison {
                    first,
                    second,
                    difference
                })
            );
        }
    }
    Ok(())
}

#[test]
fn tiny_discordant_cell_survives_equal_rounded_aucs() -> Result<()> {
    let y = array![1, 0, 1, 0];
    let a = array![4., 0., 3., 2.];
    let b = array![4., 0., 2., 3.];
    let groups = [0, 0, usize::MAX, usize::MAX];
    let tiny = 2_f64.powi(-537);
    for (left, right, sign) in [(&a, &b, 1.), (&b, &a, -1.)] {
        let table = PairedAucBootstrap::new(&y, left, right, &groups)?.prepare_mixes()?;
        let mix = table.compare(&[1., tiny])?.unwrap();
        assert_eq!((mix.first, mix.second), (1., 1.));
        assert_eq!(mix.difference, sign * f64::from_bits(1));
    }
    Ok(())
}

#[test]
fn separate_class_scales_ties_and_invalid_weights() -> Result<()> {
    let table = PairedAucBootstrap::new(
        &array![3, 5],
        &array![-0., 0.],
        &array![0., 1.],
        &[usize::MAX, 10],
    )?
    .prepare_mixes()?;
    assert_eq!(table.groups(), &[10, usize::MAX]);
    for weights in [[0., 0.], [-0., 2.], [1., 0.]] {
        assert_eq!(table.compare(&weights)?, None);
    }
    for weights in [
        [f64::MAX, f64::from_bits(1)],
        [f64::MAX; 2],
        [f64::from_bits(1); 2],
    ] {
        assert_eq!(
            table.compare(&weights)?,
            Some(AucComparison {
                first: 0.5,
                second: 1.,
                difference: -0.5,
            })
        );
    }
    for bad in [
        &[][..],
        &[1.],
        &[1., 1., 1.],
        &[0., -1.],
        &[f64::NAN, 0.],
        &[1., f64::INFINITY],
    ] {
        assert!(table.compare(bad).is_err());
    }
    let labels = Labels::from_shape_fn(129, |i| i % 2);
    let scores = Vector::zeros(129);
    let ids = (0..129).collect::<Vec<_>>();
    assert!(
        PairedAucBootstrap::new(&labels, &scores, &scores, &ids)?
            .prepare_mixes()
            .is_err()
    );
    Ok(())
}

#[test]
fn mixes_match_integer_draws_and_independent_weighted_scores() -> Result<()> {
    let ids = [9, 1, 9, 5, 5, 1, 1, 9, 9];
    let y = array![1, 0, 0, 1, 1, 0, 0, 1, 0];
    let a = array![3., 2., 4., 1., 3., 5., 1., 0., 0.];
    let b = array![1., 3., 7., 3., 2., 1., 3., 1., 1.];
    let plan = PairedAucBootstrap::new(&y, &a, &b, &ids)?;
    let draws = plan.prepare_draws()?;
    let mixes = plan.prepare_mixes()?;
    let permuted = PairedAucBootstrap::new(
        &Labels::from_iter(y.iter().rev().copied()),
        &Vector::from_iter(a.iter().rev().copied()),
        &Vector::from_iter(b.iter().rev().copied()),
        &ids.into_iter().rev().collect::<Vec<_>>(),
    )?
    .prepare_mixes()?;
    for i in 0..=3 {
        for j in 0..=3 - i {
            let counts = [i, j, 3 - i - j];
            let weights = counts.map(|n| n as f64);
            let actual = mixes.compare(&weights)?;
            assert_eq!(actual, permuted.compare(&weights)?);
            assert_eq!(actual.map(|m| m.difference), draws.difference(&counts)?);
        }
    }
    for i in 1..=20 {
        let weights = [0.7, 1. / i as f64, i as f64 / 13.];
        let rows =
            Vector::from_iter(ids.map(|id| weights[mixes.groups().binary_search(&id).unwrap()]));
        let actual = mixes.compare(&weights)?.unwrap();
        let first = roc_auc_score_with_sample_weight(&y, &a, &rows)?;
        let second = roc_auc_score_with_sample_weight(&y, &b, &rows)?;
        assert!((actual.first - first).abs() < 1e-14);
        assert!((actual.second - second).abs() < 1e-14);
        assert!((actual.difference - (first - second)).abs() < 1e-14);
    }
    Ok(())
}
