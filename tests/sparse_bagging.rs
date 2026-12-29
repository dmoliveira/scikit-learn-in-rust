use sklearn_rust::{
    Axis, Labels, Matrix, Result, Vector, array,
    csr::{CsrMatrix, Features},
    ensemble::{BaggingClassifier, BaggingRegressor},
    tree::{DecisionTreeClassifier, DecisionTreeRegressor},
};

#[cfg(feature = "serde")]
mod checkpoint;

#[test]
fn local_columns_and_repeated_draws_match_explicit_tree_fits() -> Result<()> {
    let x = array![
        [0., 4., 1.],
        [1., 2., 2.],
        [2., 1., 3.],
        [3., 0., 4.],
        [4., 3., 0.]
    ];
    let csr = Features::from(&x).to_csr()?;
    let labels = array![9, 9, 3, 3, 17];
    let y = array![4., -2., 1., 9., 0.5];
    let q = array![[0., 0., 0.], [1.9, 2.4, 3.], [0., -2., 3.2], [1.8, 2.2, 0.]];
    let query = Features::from(&q).to_csr()?;
    let cfg = BaggingClassifier::new()
        .with_random_state(42)
        .with_n_estimators(3)
        .with_max_samples(Some(4))
        .with_bootstrap_features(true);
    let reg = BaggingRegressor {
        options: cfg.options,
        ..Default::default()
    };
    // NumPy RandomState(42): each member's seed starts independent
    // feature/row draws and the tree's own seed selection.
    let draws = [
        ([1, 2, 2], [0., 1., 1., 0., 2.], 1_952_926_171),
        ([2, 1, 1], [0., 1., 2., 1., 0.], 1_761_383_086),
        ([2, 2, 0], [1., 1., 1., 0., 1.], 1_449_071_958),
    ];
    let mut proba = Matrix::zeros((4, 3));
    let mut mean = Vector::zeros(4);
    let mut held_proba = Matrix::zeros((5, 3));
    let mut held_mean = Vector::zeros(5);
    let mut votes = Labels::zeros(5);
    for (ids, counts, seed) in draws {
        let local = x.select(Axis(1), &ids);
        let held = q.select(Axis(1), &ids);
        let w = Vector::from_vec(counts.to_vec());
        let tree = DecisionTreeClassifier::new()
            .with_random_state(seed)
            .fit_with_sample_weight(&local, &labels, &w)?;
        proba += &tree.predict_proba(&held)?;
        let p = tree.predict_proba(&local)?;
        let tree = DecisionTreeRegressor::new()
            .with_random_state(seed)
            .fit_with_sample_weight(&local, &y, &w)?;
        mean.scaled_add(1. / 3., &tree.predict(&held)?);
        let values = tree.predict(&local)?;
        for (i, &count) in counts.iter().enumerate() {
            if count == 0. {
                votes[i] += 1;
                held_proba.row_mut(i).scaled_add(1., &p.row(i));
                held_mean[i] += values[i];
            }
        }
    }
    proba /= 3.;
    assert_eq!(votes, array![2, 0, 0, 2, 1]);
    for (i, &n) in votes.iter().enumerate() {
        held_proba.row_mut(i).mapv_inplace(|p| p / n.max(1) as f64);
        held_mean[i] /= n.max(1) as f64;
    }
    for rows in [Features::from(&x), Features::from(&csr)] {
        let a = cfg.fit(rows, &labels)?;
        let b = reg.fit(rows, &y)?;
        assert_eq!(a.classes(), [3, 9, 17]);
        assert!(
            a.feature_subsets()
                .eq(draws.iter().map(|d| Some(d.0.as_slice())))
        );
        assert!(a.feature_subsets().eq(b.feature_subsets()));
        assert_eq!(a.predict_proba(&q)?, proba);
        assert_eq!(a.predict_proba(&query)?, proba);
        assert_eq!(b.predict(&q)?, mean);
        assert_eq!(b.predict(&query)?, mean);
        assert!(a.out_of_bag.is_none() && b.out_of_bag.is_none());
        let (a, draws) = cfg.fit_with_oob(rows, &labels, None, None)?;
        let (b, _) = reg.fit_with_oob(rows, &y, None, None)?;
        assert_eq!(draws, 4);
        assert_eq!(a.predict_proba(&query)?, proba);
        assert_eq!(b.predict(&q)?, mean);
        let a = a.out_of_bag.unwrap();
        let b = b.out_of_bag.unwrap();
        assert_eq!(a.counts, votes);
        assert_eq!(b.counts, votes);
        assert_eq!(a.predictions, held_proba);
        assert_eq!(b.predictions.column(0), held_mean);
    }
    Ok(())
}

#[test]
fn bagging_scores_all_rows_including_zero_weights_and_missing_votes() -> Result<()> {
    let x = Matrix::zeros((4, 2));
    let y = array![1, 2, 3, 4];
    let z = array![1., 2., 3., 4.];
    let cfg = BaggingClassifier::new().with_n_estimators(1);
    let reg = BaggingRegressor::new().with_n_estimators(1);
    let (a, _) = cfg.fit_with_oob(&x, &y, None, None)?;
    let (b, _) = reg.fit_with_oob(&x, &z, None, None)?;
    let a = a.out_of_bag.unwrap();
    let b = b.out_of_bag.unwrap();
    assert_eq!(a.counts, array![0, 1, 0, 0]);
    assert_eq!(a.predictions.row(1), array![0.5, 0., 0.25, 0.25]);
    assert_eq!(a.predictions.row(0), Vector::zeros(4));
    assert_eq!(a.score, 0.25);
    assert_eq!(b.counts, a.counts);
    assert_eq!(b.predictions.column(0), array![0., 2.25, 0., 0.]);
    assert!((b.score + 4.2125).abs() < 1e-14);
    assert!(
        cfg.with_bootstrap(false)
            .fit_with_oob(&x, &y, None, None)
            .is_err()
    );
    assert!(
        reg.with_bootstrap(false)
            .fit_with_oob(&x, &z, None, None)
            .is_err()
    );
    for sign in [1., -1.] {
        let w = array![0., 0., 8. * sign, 0.];
        let (fit, draws) = reg
            .with_n_estimators(5)
            .fit_with_oob(&x, &z, Some(&w), Some(0.5))?;
        let held = fit.out_of_bag.unwrap();
        assert_eq!(draws, if sign > 0. { 4 } else { 1 });
        assert_eq!(held.counts, array![5, 5, 0, 5]);
        assert_eq!(held.predictions.column(0), array![3., 3., 0., 3.]);
        assert_eq!(held.score, -2.);
    }
    Ok(())
}

#[test]
fn held_bagging_means_do_not_overflow_or_erase_subnormals() -> Result<()> {
    let x = CsrMatrix::new((8, 2), vec![0; 9], vec![], vec![])?;
    for target in [f64::from_bits(1), -f64::MAX] {
        let y = Vector::from_elem(8, target);
        let (fit, _) = BaggingRegressor::new()
            .with_n_estimators(64)
            .fit_with_oob(&x, &y, None, None)?;
        let held = fit.out_of_bag.unwrap();
        assert!(held.counts.iter().all(|&n| n >= 2));
        assert_eq!(held.predictions.column(0), y);
        assert_eq!(held.score, 1.);
    }
    Ok(())
}

#[test]
fn sparse_bags_support_subsets_and_reject_invalid_shapes() -> Result<()> {
    let x = Matrix::from_shape_fn((93, 11), |(i, j)| {
        if (i + 3 * j) % 5 == 0 {
            (i * j % 9) as f64 - 4.
        } else {
            0.
        }
    });
    let rows = Features::from(&x).to_csr()?;
    let y = Labels::from_shape_fn(93, |i| i % 4);
    let z = y.mapv(|v| v as f64);
    for seed in [0, 7, 99] {
        for (count, repeat) in [(None, false), (Some(5), false), (Some(6), true)] {
            let mut cfg = BaggingClassifier::new()
                .with_random_state(seed)
                .with_max_features(count)
                .with_bootstrap_features(repeat)
                .with_max_samples(Some(50))
                .with_bootstrap(false)
                .with_n_estimators(7);
            cfg.estimator = cfg.estimator.with_max_depth(Some(3));
            let a = cfg.fit(&x, &y)?;
            let b = cfg.fit(&rows, &y)?;
            assert!(a.feature_subsets().eq(b.feature_subsets()));
            assert!(
                a.feature_subsets()
                    .all(|ids| ids.map(<[usize]>::len) == count)
            );
            assert_eq!(a.predict_proba(&rows)?, b.predict_proba(&x)?);
            assert_eq!(a.predict(&x)?, b.predict(&rows)?);
            let reg = BaggingRegressor {
                options: cfg.options,
                ..Default::default()
            };
            let left = reg.fit(&x, &z)?;
            let right = reg.fit(&rows, &z)?;
            assert_eq!(left.predict(&rows)?, right.predict(&x)?);
        }
    }
    let cfg = BaggingClassifier::new().with_max_features(Some(2));
    let fit = cfg.fit(&rows, &y)?;
    let wrong = CsrMatrix::new((1, 9), vec![0; 2], vec![], vec![])?;
    assert!(fit.predict(&wrong).is_err());
    assert!(cfg.fit(&rows, &array![1, 2]).is_err());
    assert!(
        cfg.fit(&Matrix::from_elem((2, 2), f64::INFINITY), &array![3, 4])
            .is_err()
    );
    let a = array![[1., 3.], [1., 4.], [f64::NAN, 4.]];
    let labels = array![3, 3, 4];
    let missing = cfg.with_bootstrap(false).fit(&a, &labels)?;
    assert_eq!(missing.predict(&a)?, labels);
    assert_eq!(
        missing.predict(&CsrMatrix::new((1, 2), vec![0; 2], vec![], vec![])?)?,
        array![3]
    );
    assert!(cfg.with_max_features(Some(12)).fit(&rows, &y).is_err());
    let huge = CsrMatrix::new((2, usize::MAX), vec![0; 3], vec![], vec![])?;
    assert!(cfg.fit(&huge, &array![3, 4]).is_err());
    Ok(())
}

#[test]
fn bagging_averages_before_rounding_at_the_limits() -> Result<()> {
    let x = Matrix::zeros((4, 2));
    let csr = Features::from(&x).to_csr()?;
    for value in [f64::from_bits(1), -f64::from_bits(3), f64::MAX, -f64::MAX] {
        let y = Vector::from_elem(4, value);
        for n in [2, 11] {
            let fit = BaggingRegressor::new().with_n_estimators(n).fit(&csr, &y)?;
            assert_eq!(fit.predict(&x)?, y);
            assert_eq!(fit.predict(&csr)?, y);
        }
    }
    // Two single-row draws from different rows: 1/2 + 5/2 in units
    // of the smallest subnormal rounds to 3 only after combining them.
    let fit = BaggingRegressor::new()
        .with_n_estimators(2)
        .with_max_samples(Some(1))
        .fit(
            &array![[0.], [1.]],
            &array![f64::from_bits(1), f64::from_bits(5)],
        )?;
    assert_eq!(fit.predict(&array![[0.]])?[0].to_bits(), 3);
    Ok(())
}

#[test]
fn sample_probabilities_control_draws_and_fractional_counts() -> Result<()> {
    // A distinct label per row makes the single stump's predictions a
    // normalized histogram of the row draws from RandomState(0)'s first bag.
    let x = CsrMatrix::new((4, 1), vec![0; 5], vec![], vec![])?;
    let q = array![[0.]];
    let y = array![0, 1, 2, 3];
    let w = array![2., 0., 5., 1.];
    let cfg = BaggingClassifier::new().with_n_estimators(1);
    assert_eq!(
        cfg.fit(&x, &y)?.predict_proba(&q)?,
        array![[0.5, 0., 0.25, 0.25]]
    );
    let unit = cfg.fit_with_sample_weight(&x, &y, &Vector::ones(4))?;
    assert_eq!(unit.predict_proba(&q)?, Matrix::from_elem((1, 4), 0.25));
    let (fit, count) = cfg.fit_with_sampling(&x, &y, Some(&w), None)?;
    assert_eq!(count, 4);
    assert_eq!(fit.predict_proba(&q)?, array![[0.25, 0., 0.5, 0.25]]);
    let (fit, count) = cfg.fit_with_sampling(&x, &y, Some(&w), Some(1.))?;
    assert_eq!(count, 8);
    assert_eq!(fit.predict_proba(&q)?, array![[0.25, 0., 0.5, 0.25]]);
    let (fit, count) = cfg.fit_with_sampling(&x, &y, Some(&(-&w)), Some(1.))?;
    assert_eq!(count, 1);
    assert_eq!(fit.predict_proba(&q)?, array![[0., 0., 1., 0.]]);
    let reg = BaggingRegressor::new()
        .with_n_estimators(1)
        .with_bootstrap(false)
        .with_max_samples(Some(3));
    let fit = reg.fit_with_sample_weight(&x, &array![3., 123., 9., 6.], &w)?;
    assert_eq!(fit.predict(&q)?, array![6.]);
    assert!(
        cfg.with_bootstrap(false)
            .fit_with_sample_weight(&x, &y, &w)
            .is_err()
    );
    assert!(
        cfg.with_max_samples(Some(2))
            .fit_with_sampling(&x, &y, None, Some(0.5))
            .is_err()
    );
    for invalid in [0., -0.1, f64::NAN, f64::INFINITY, 1.1] {
        assert!(cfg.fit_with_sampling(&x, &y, None, Some(invalid)).is_err());
    }
    for invalid in [
        Vector::ones(3),
        Vector::zeros(4),
        array![0., 0., 1., -1.],
        array![1., f64::NAN, 0., 2.],
        Vector::from_elem(4, f64::MAX),
        array![1., 1., 1., 1e100],
    ] {
        assert!(
            cfg.fit_with_sampling(&x, &y, Some(&invalid), Some(1.))
                .is_err()
        );
    }
    Ok(())
}

#[test]
fn wide_matrix_with_one_entry_never_needs_a_dense_bag() -> Result<()> {
    let (n, p) = (16384, 65536);
    let mut offsets = vec![0; n + 1];
    offsets[n] = 1;
    let x = CsrMatrix::new((n, p), offsets, vec![p - 1], vec![4.])?;
    let mut y = Vector::zeros(n);
    y[n - 1] = 3.;
    let fit = BaggingRegressor::new()
        .with_n_estimators(2)
        .with_bootstrap(false)
        .fit(&x, &y)?;
    assert_eq!(fit.predict(&x)?, y);
    Ok(())
}

#[cfg(feature = "serde")]
#[test]
fn reload_checks_feature_ids_and_class_columns() -> Result<()> {
    use serde_json::{from_value, json, to_value};
    use sklearn_rust::ensemble::{FittedBaggingClassifier, FittedBaggingRegressor};
    let x = array![[0., 1.], [2., 3.], [0., 0.]];
    let rows = Features::from(&x).to_csr()?;
    let model = BaggingClassifier::new()
        .with_n_estimators(2)
        .with_max_features(Some(1))
        .fit(&rows, &array![7, 4, 4])?;
    let state = to_value(&model).unwrap();
    assert!(state.get("out_of_bag").is_none());
    let restored: FittedBaggingClassifier = from_value(state.clone()).unwrap();
    assert!(restored.out_of_bag.is_none());
    assert_eq!(restored.predict_proba(&x)?, model.predict_proba(&rows)?);
    for (path, value) in [
        ("/members/0/features/0", json!(2)),
        ("/members/1/features", json!([1, 0])),
        ("/members/1/features", json!(null)),
        ("/classes", json!([7, 4])),
        ("/classes", json!([4])),
        ("/members", json!([])),
        ("/width", json!(0)),
    ] {
        let mut bad = state.clone();
        *bad.pointer_mut(path).unwrap() = value;
        assert!(
            from_value::<FittedBaggingClassifier>(bad).is_err(),
            "{path}"
        );
    }
    let fit = BaggingRegressor::new().fit(&x, &array![2., 4., 6.])?;
    let saved = to_value(&fit).unwrap();
    assert!(saved.get("out_of_bag").is_none());
    let reg: FittedBaggingRegressor = from_value(saved.clone()).unwrap();
    assert_eq!(reg.predict(&rows)?, fit.predict(&x)?);
    let mut bad = saved;
    bad["width"] = json!(3);
    assert!(from_value::<FittedBaggingRegressor>(bad).is_err());
    Ok(())
}

#[cfg(feature = "serde")]
#[test]
fn reload_checks_bagging_vote_counts_width_and_score() -> checkpoint::Test {
    use checkpoint::reject;
    use serde_json::{from_value, json, to_value};
    use sklearn_rust::ensemble::{FittedBaggingClassifier, FittedBaggingRegressor};
    let x = Matrix::zeros((4, 2));
    let (model, _) = BaggingClassifier::new().with_n_estimators(1).fit_with_oob(
        &x,
        &array![1, 2, 3, 4],
        None,
        None,
    )?;
    let state = to_value(&model)?;
    let restored: FittedBaggingClassifier = from_value(state.clone())?;
    assert_eq!(to_value(restored)?, state);
    reject::<FittedBaggingClassifier>(
        &state,
        &[
            ("/out_of_bag/counts/data/1", json!(2)),
            ("/out_of_bag/counts/data/1", json!(0)),
            ("/out_of_bag/counts/data/0", json!(1)),
            ("/out_of_bag/predictions/data/4", json!(0.1)),
            ("/out_of_bag/predictions", to_value(&x)?),
            ("/out_of_bag/score", json!(1.5_f64.to_bits())),
        ],
    );
    let (fit, _) = BaggingRegressor::new().with_n_estimators(1).fit_with_oob(
        &x,
        &array![1., 2., 3., 4.],
        None,
        None,
    )?;
    let state = to_value(&fit)?;
    let restored: FittedBaggingRegressor = from_value(state.clone())?;
    assert_eq!(to_value(restored)?, state);
    reject::<FittedBaggingRegressor>(
        &state,
        &[
            ("/out_of_bag/counts", to_value(Labels::zeros(3))?),
            ("/out_of_bag/predictions/data/0", json!(1.)),
            ("/out_of_bag/score", json!(f64::NAN.to_bits())),
        ],
    );
    Ok(())
}
