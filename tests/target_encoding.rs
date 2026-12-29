use sklearn_rust::{
    Array2, Axis, Labels, Matrix, Result, Vector, array,
    preprocessing::{TargetEncoder, TargetType},
};

#[test]
fn cancelling_targets_keep_the_same_prior_and_fold_complements() -> Result<()> {
    let x = array![["A"], ["A"], ["A"], ["A"], ["A"]];
    let query = array![["A"], ["new"]];
    let unit = Vector::ones(5);
    for power in [40, 52, 100] {
        let a = 2f64.powi(power);
        for [u, v, w] in [
            [a, 1., -a],
            [a, -a, 1.],
            [1., a, -a],
            [1., -a, a],
            [-a, a, 1.],
            [-a, 1., a],
        ] {
            let y = array![u, v, w, 0., 0.];
            for smooth in [0., 2.5] {
                let cfg = TargetEncoder {
                    target_type: TargetType::Continuous,
                    smooth: Some(smooth),
                    cv: 2,
                    shuffle: false,
                    ..Default::default()
                };
                let full = cfg.fit(&x, &y)?;
                assert_eq!(full.target_mean(), &array![0.2]);
                assert_eq!(full.transform(&query)?, array![[0.2], [0.2]]);
                let (_, auto) = cfg.fit_transform(&x, &y)?;
                assert_eq!(auto.column(0), array![0., 0., 0., 1. / 3., 1. / 3.]);
                // Exercise one fold, merging three folds, and a middle holdout.
                for folds in [
                    array![0, 0, 0, 1, 1],
                    array![0, 1, 2, 3, 3],
                    array![0, 2, 2, 1, 1],
                ] {
                    let (map, z) = cfg.fit_transform_with_folds(&x, &y, &folds)?;
                    let (_, weighted) =
                        cfg.fit_transform_with_folds_weighted(&x, &y, &folds, &unit)?;
                    assert_eq!(map.target_mean(), full.target_mean());
                    assert_eq!(map.transform(&query)?, full.transform(&query)?);
                    assert_eq!(z, weighted);
                    let (_, changed) =
                        cfg.fit_transform_with_folds(&x, &array![u, v, w, -1e120, 1e-120], &folds)?;
                    for i in [3, 4] {
                        assert_eq!(z[[i, 0]], 1. / 3.);
                        assert_eq!(changed.row(i), z.row(i));
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
fn empirical_bayes_is_invariant_to_small_target_units() -> Result<()> {
    let x = array![
        [0.],
        [0.],
        [f64::NAN],
        [f64::NAN],
        [0.],
        [0.],
        [f64::NAN],
        [f64::NAN]
    ];
    let cfg = TargetEncoder {
        target_type: TargetType::Continuous,
        ..Default::default()
    };
    for k in [0, -536, -537, -538, -600, -1018] {
        let s = 2f64.powi(k);
        for ids in [
            array![0, 0, 0, 0, 1, 1, 1, 1],
            array![1, 1, 1, 1, 0, 0, 0, 0],
        ] {
            let y = array![0., 0., s, s, 0., 0., s, s];
            let (map, train) = cfg.fit_transform_with_folds(&x, &y, &ids)?;
            assert_eq!(train.column(0), y);
            assert_eq!(map.transform(&x)?.column(0), y);
            assert_eq!(cfg.fit(&x, &y)?.transform(&array![[7.]])?[[0, 0]], s / 2.);

            // Conditional variance s²/4, prior variance 3s²/16. With two
            // observations the conditional mean gets weight 3/5; with four, 3/4.
            let y = array![0., s, 0., 0., 0., s, 0., 0.];
            let (map, train) = cfg.fit_transform_with_folds(&x, &y, &ids)?;
            assert!((train[[0, 0]] / s - 0.4).abs() < 1e-13);
            assert!((map.transform(&x)?[[0, 0]] / s - 0.4375).abs() < 1e-13);
            let mut extreme = y;
            extreme[0] = 1e120;
            let (_, perturbed) = cfg.fit_transform_with_folds(&x, &extreme, &ids)?;
            for i in 0..4 {
                assert_eq!(train.row(i), perturbed.row(i));
            }
        }
    }
    Ok(())
}

#[test]
fn complements_match_independent_refits_without_using_validation_targets() -> Result<()> {
    let x = Array2::from_shape_fn((103, 3), |(i, j)| i % (5 + j * 9));
    let y = Vector::from_shape_fn(103, |i| ((i * 7) % 19) as f64 + 0.32);
    let ids = Labels::from_shape_fn(103, |i| (i * 13) % 9);
    for smooth in [None, Some(0.), Some(3.5)] {
        let cfg = TargetEncoder {
            target_type: TargetType::Continuous,
            smooth,
            ..Default::default()
        };
        let (fit, z) = cfg.fit_transform_with_folds(&x, &y, &ids)?;
        for f in 0..9 {
            let (train, test): (Vec<_>, Vec<_>) = (0..x.nrows()).partition(|&i| ids[i] != f);
            let expected = cfg
                .fit(&x.select(Axis(0), &train), &y.select(Axis(0), &train))?
                .transform(&x.select(Axis(0), &test))?;
            assert!(
                (z.select(Axis(0), &test) - expected)
                    .iter()
                    .all(|v| v.abs() < 1e-12)
            );
        }
        let mut changed = y.clone();
        for (i, v) in changed.iter_mut().enumerate() {
            if ids[i] == 3 {
                *v = 1e120;
            }
        }
        let (_, other) = cfg.fit_transform_with_folds(&x, &changed, &ids)?;
        for i in 0..x.nrows() {
            if ids[i] == 3 {
                assert_eq!(z.row(i), other.row(i));
            }
        }
        assert!(
            (fit.transform(&x)? - cfg.fit(&x, &y)?.transform(&x)?)
                .iter()
                .all(|v| v.abs() < 1e-12)
        );
    }
    Ok(())
}

#[test]
fn multiclass_blocks_and_unseen_categories_use_class_order() -> Result<()> {
    let x = array![
        ["a", "d"],
        ["b", "d"],
        ["a", "c"],
        ["b", "c"],
        ["a", "d"],
        ["b", "d"]
    ];
    let y = array![9., -3., 7., 9., 9., 7.];
    let cfg = TargetEncoder {
        smooth: Some(1.),
        cv: 2,
        seed: 53,
        ..Default::default()
    };
    let (model, train) = cfg.fit_transform(&x, &y)?;
    assert_eq!(model.target_type(), TargetType::Multiclass);
    assert_eq!(model.classes(), [-3., 7., 9.]);
    assert_eq!(train.dim(), (6, 6));
    let z = model.transform(&array![["a", "new"]])?;
    assert!(
        (z - array![[1. / 24., 1. / 3., 5. / 8., 1. / 6., 1. / 3., 0.5]])
            .mapv(f64::abs)
            .sum()
            < 1e-13
    );
    for row in train.rows() {
        for block in row.to_vec().as_chunks::<3>().0 {
            assert!((block.iter().sum::<f64>() - 1.).abs() < 1e-12);
        }
    }
    Ok(())
}

#[test]
fn missing_known_unobserved_and_unknown_categories() -> Result<()> {
    let x = array![[0.], [0.], [1.], [f64::NAN], [f64::NAN]];
    let y = array![10., 10., 20., 20., 20.];
    let cfg = TargetEncoder {
        smooth: Some(0.),
        categories: Some(vec![vec![0., 1., 2., f64::NAN]]),
        ..Default::default()
    };
    let fit = cfg.fit(&x, &y)?;
    assert_eq!(fit.target_type(), TargetType::Binary);
    let z = fit.transform(&array![[0.], [1.], [2.], [3.], [f64::NAN]])?;
    assert!(
        (z - array![[0.], [1.], [0.6], [0.6], [1.]])
            .mapv(f64::abs)
            .sum()
            < 1e-14
    );
    Ok(())
}

#[test]
fn many_singletons_leave_one_out_without_a_fold_by_category_table() -> Result<()> {
    let n = 30_000;
    let x = Matrix::from_shape_fn((n, 1), |(i, _)| i as f64);
    let y = Vector::from_shape_fn(n, |i| i as f64 + 0.25);
    let cfg = TargetEncoder {
        cv: n,
        shuffle: false,
        ..Default::default()
    };
    let (fit, z) = cfg.fit_transform(&x, &y)?;
    let sum = y.sum();
    for i in 0..n {
        assert!((z[[i, 0]] - (sum - y[i]) / (n - 1) as f64).abs() < 1e-9);
    }
    assert_eq!(fit.transform(&x)?.column(0), y);
    Ok(())
}

#[test]
fn invalid_vocabulary_targets_and_fold_assignments_are_rejected() {
    let x = array![[1.], [2.], [3.]];
    let y = array![1., 2., 3.];
    let cfg = TargetEncoder::default();
    for ids in [array![0, 1], array![0, 2, 2], array![0, 0, 0]] {
        assert!(cfg.fit_transform_with_folds(&x, &y, &ids).is_err());
    }
    assert!(cfg.fit(&x, &array![1., 2., f64::NAN]).is_err());
    assert!(
        TargetEncoder {
            categories: Some(vec![vec![1., 1.]]),
            ..cfg
        }
        .fit(&x, &y)
        .is_err()
    );
}
