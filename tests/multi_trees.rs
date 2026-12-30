use sklearn_rust::{Array2, Matrix, Result, Vector, array, csr::Features, ensemble::*, tree::*};

#[test]
fn a_shared_split_can_disagree_with_the_first_output() -> Result<()> {
    let x = array![[0., 0.], [0., 1.], [1., 0.], [1., 1.]];
    let csr = Features::from(&x).to_csr()?;
    let y = array![[0, 0, 4], [0, 1, 5], [1, 0, 4], [1, 1, 5]];
    let expected = array![[0, 0, 4], [0, 1, 5], [0, 0, 4], [0, 1, 5]];
    for c in [
        ClassificationCriterion::Gini,
        ClassificationCriterion::Entropy,
        ClassificationCriterion::LogLoss,
    ] {
        let config = DecisionTreeClassifier::new()
            .with_max_depth(Some(1))
            .with_criterion(c);
        let fit = config.fit_multiple(&csr, &y, None)?;
        assert_eq!(fit.classes(), &[vec![0, 1], vec![0, 1], vec![4, 5]]);
        assert_eq!(fit.feature_importances(), &array![0., 1.]);
        assert_eq!(fit.apply(&x)?, array![1, 2, 1, 2]);
        assert_eq!(fit.predict(&csr)?, expected);
        let p = fit.predict_proba(&x)?;
        assert_eq!(p[0], Matrix::from_elem((4, 2), 0.5));
        assert_eq!(p[1], p[2]);
        assert_eq!(fit.predict_log_proba(&csr)?[1][[0, 1]], f64::NEG_INFINITY);
        let gain = if matches!(c, ClassificationCriterion::Gini) {
            1. / 3.
        } else {
            2. / 3.
        };
        assert!((fit.impurity_decrease() - gain).abs() < 1e-14);
        assert_eq!(
            config
                .with_min_impurity_decrease(gain + 1e-6)
                .fit_multiple(&x, &y, None)?
                .n_leaves(),
            1
        );
    }
    let extra = ExtraTreeClassifier::new()
        .with_max_features(MaxFeatures::All)
        .with_max_depth(Some(1))
        .fit_multiple(&x, &y, None)?;
    assert_eq!(extra.predict(&csr)?, expected);
    let t = y.mapv(|v| v as f64);
    let mut means = t.clone();
    means.column_mut(0).fill(0.5);
    let reg = DecisionTreeRegressor::new()
        .with_max_depth(Some(1))
        .fit_multiple(&x, &t, None)?;
    assert_eq!(reg.predict(&csr)?, means);
    assert!((reg.impurity_decrease() - 1. / 6.).abs() < 1e-14);
    assert_eq!(reg.apply(&csr)?, extra.apply(&x)?);
    Ok(())
}

#[test]
fn zero_and_small_gains_are_averaged_over_all_class_columns() -> Result<()> {
    let x = array![[0., 0.], [0., 1.], [1., 0.], [1., 1.]];
    let rows = Features::from(&x).to_csr()?;
    let y = array![[40, 9, 5], [10, 9, 2], [10, 9, 2], [40, 9, 5]];
    let w = Vector::from_elem(4, 5.);
    for criterion in [
        ClassificationCriterion::Gini,
        ClassificationCriterion::Entropy,
    ] {
        let cfg = DecisionTreeClassifier::new().with_criterion(criterion);
        let fit = cfg.fit_multiple(&rows, &y, Some(&w))?;
        assert_eq!(fit.n_leaves(), 4);
        assert_eq!(fit.predict(&x)?, y);
        let stump = cfg.with_max_depth(Some(1));
        let root = stump.fit_multiple(&x, &y, Some(&w))?;
        assert_eq!(root.impurity_decrease(), 0.);
        assert_eq!(root.feature_importances(), &array![0., 0.]);

        // Two equivalent signals plus one constant output. The winning
        // root has a small, positive gain, two thirds of the scalar gain.
        let d = 2f64.powi(-18);
        let w = array![1. + d, 1. - d, 1. + d, 1. - d];
        let single = stump.fit_with_sample_weight(&x, &y.column(0).to_owned(), &w)?;
        let gain = single.impurity_decrease();
        assert!(gain > 0.);
        let root = stump.fit_multiple(&rows, &y, Some(&w))?;
        assert!((root.impurity_decrease() / gain - 2. / 3.).abs() < 1e-12);
        let blocked = cfg
            .with_min_impurity_decrease(gain * 0.8)
            .fit_multiple(&x, &y, Some(&w))?;
        assert_eq!(blocked.n_leaves(), 1);
    }
    Ok(())
}

#[test]
fn weighted_leaves_keep_empty_classes_and_translate_each_response() -> Result<()> {
    let x = array![[0.], [0.], [f64::NAN], [f64::NAN], [0.]];
    let y = array![[42, 9, 3], [7, 9, 3], [53, 9, 4], [53, 9, 4], [70, 9, 7]];
    let w = array![1., 3., 1., 1., 0.];
    let fit = DecisionTreeClassifier::new().fit_multiple(&x, &y, Some(&w))?;
    assert_eq!(
        fit.classes(),
        &[vec![7, 42, 53, 70], vec![9], vec![3, 4, 7]]
    );
    let p = fit.predict_proba(&array![[2.], [f64::NAN]])?;
    assert_eq!(p[0], array![[0.75, 0.25, 0., 0.], [0., 0., 1., 0.]]);
    assert_eq!(p[1], Matrix::ones((2, 1)));
    assert_eq!(p[2], array![[1., 0., 0.], [0., 1., 0.]]);
    let t = array![
        [1e12, -1e13],
        [1e12 + 2., -1e13 + 4.],
        [1e12 + 7., -1e13],
        [1e12 + 9., -1e13 + 4.],
        [0., 0.]
    ];
    let reg = ExtraTreeRegressor::new().fit_multiple(&x, &t, Some(&w))?;
    assert_eq!(reg.n_outputs(), 2);
    assert_eq!(
        reg.predict(&array![[1.], [f64::NAN]])?,
        array![[1e12 + 1.5, -1e13 + 3.], [1e12 + 8., -1e13 + 2.]]
    );
    Ok(())
}

#[test]
fn weighted_marginals_use_the_same_population_before_multiplication() -> Result<()> {
    let y = array![[0, 7], [0, 7], [0, 8], [1, 8]];
    let w = array![1., 2., 3., 4.];
    let x = Matrix::zeros((4, 1));
    let config = RandomForestClassifier::new().with_n_estimators(3);
    // Class totals are [6, 4] and [3, 7]. After both adjustments, the
    // row masses, in units of 25/126, are [7, 14, 9, 18].
    for balance in [
        ForestClassWeight::Balanced,
        ForestClassWeight::BalancedSubsample,
    ] {
        let (model, draws) = config
            .with_bootstrap(false)
            .fit_multiple_with_sampling(&x, &y, &w, balance, None)?;
        assert_eq!(draws, 4);
        let p = model.predict_proba(&x)?;
        assert!((p[0][[0, 0]] - 30. / 48.).abs() < 1e-14);
        assert!((p[1][[0, 0]] - 21. / 48.).abs() < 1e-14);
        assert_eq!(model.predict(&x)?.row(0), array![0, 8]);
        let (_, draws) = config.fit_multiple_with_sampling(&x, &y, &w, balance, Some(1.))?;
        assert_eq!(
            draws,
            if balance == ForestClassWeight::Balanced {
                9
            } else {
                10
            }
        );
    }
    Ok(())
}

#[test]
fn class_balancing_only_needs_representable_final_weights() -> Result<()> {
    let x = Matrix::zeros((4, 1));
    let cfg = RandomForestClassifier::new()
        .with_n_estimators(1)
        .with_bootstrap(false);
    let mode = ForestClassWeight::Balanced;
    let tiny = f64::from_bits(1);
    let w = array![1., 2., 1., tiny];
    // The rare class needs a multiplier of 2 / tiny. The second
    // output is constant, so the two classes still get equal weight.
    let y = array![[0, 7], [0, 7], [0, 7], [1, 7]];
    let (fit, _) = cfg.fit_multiple_with_sampling(&x, &y, &w, mode, None)?;
    let p = fit.predict_proba(&x)?;
    assert_eq!(p[0], Matrix::from_elem((4, 2), 0.5));
    assert_eq!(p[1], Matrix::ones((4, 1)));

    // Here both multipliers fit individually. Their product is 2^1072
    // for the first row, but all four adjusted weights are exactly 1/4.
    let a = 2_f64.powi(-537);
    let y = array![[1, 1], [1, 0], [0, 1], [0, 0]];
    let weights = array![tiny, a, a, 1.];
    let (fit, _) = cfg.fit_multiple_with_sampling(&x, &y, &weights, mode, None)?;
    for p in fit.predict_proba(&x)? {
        assert_eq!(p, Matrix::from_elem((4, 2), 0.5));
    }
    // A duplicated rare label makes the final weight itself overflow.
    let both = array![[0, 0], [0, 0], [0, 0], [1, 1]];
    assert!(
        cfg.fit_multiple_with_sampling(&x, &both, &w, mode, None)
            .is_err()
    );
    Ok(())
}

#[test]
fn overflowing_tree_votes_use_the_correct_row_and_output() -> Result<()> {
    let x = Matrix::zeros((8, 2));
    let csr = Features::from(&x).to_csr()?;
    let values = [f64::MAX, 4., -1e308];
    let y = Matrix::from_shape_fn((8, 3), |(_, j)| values[j]);
    let fit = RandomForestRegressor::new()
        .with_n_estimators(64)
        .with_random_state(0)
        .with_oob_score(true)
        .fit_multiple(&csr, &y, None)?;
    let held = fit.out_of_bag.as_ref().unwrap();
    assert!(held.counts.iter().all(|&n| n > 1 && n < 64));
    assert_eq!(held.predictions, y);
    assert_eq!(held.score, 1.);
    let query = Matrix::zeros((1027, 2));
    let expected = Matrix::from_shape_fn((1027, 3), |(_, j)| values[j]);
    assert_eq!(fit.predict(&query)?, expected);
    assert_eq!(fit.predict(&Features::from(&query).to_csr()?)?, expected);
    Ok(())
}

#[test]
fn bootstrap_counts_and_oob_scores_are_shared_across_outputs() -> Result<()> {
    let x = array![[0.], [1.], [2.], [3.]];
    let y = array![[7, 1], [9, 2], [9, 2], [7, 2]];
    let w = array![0., 1., 0., 0.];
    let cfg = ExtraTreesClassifier::new()
        .with_bootstrap(true)
        .with_n_estimators(3)
        .with_oob_score(true);
    let (fit, _) =
        cfg.fit_multiple_with_sampling(&x, &y, &w, ForestClassWeight::BalancedSubsample, None)?;
    let oob = fit.out_of_bag.as_ref().unwrap();
    assert_eq!(oob.counts, array![3, 0, 3, 3]);
    assert_eq!(oob.score, 0.25);
    assert_eq!(oob.predictions.row(1), array![0., 0., 0., 0.]);
    assert_eq!(
        fit.oob_probabilities().unwrap()[1],
        array![[0., 1.], [0., 0.], [0., 1.], [0., 1.]]
    );
    assert_eq!(
        fit.predict_log_proba(&x)?[0].row(0),
        array![f64::NEG_INFINITY, 0.]
    );
    let t = array![[0., 1.], [1., 0.], [2., 1.], [3., 0.]];
    let reg = RandomForestRegressor::new()
        .with_n_estimators(3)
        .with_oob_score(true)
        .fit_multiple(&x, &t, Some(&w))?;
    let oob = reg.out_of_bag.as_ref().unwrap();
    assert_eq!(
        oob.predictions,
        array![[1., 0.], [0., 0.], [1., 0.], [1., 0.]]
    );
    // Squared errors 7 and 2; sums of squares about the means 5 and 1.
    assert!((oob.score + 0.7).abs() < 1e-14);
    assert_eq!(reg.n_outputs(), 2);
    Ok(())
}

#[test]
fn randomized_sparse_partitions_and_block_votes_match_dense_walks() -> Result<()> {
    let x = Matrix::from_shape_fn((521, 11), |(i, j)| {
        if (i + 17 * j) % 7 < 2 {
            ((i + j) % 11) as f64 - 5.
        } else {
            0.
        }
    });
    let csr = Features::from(&x).to_csr()?;
    let y = Array2::from_shape_fn((521, 3), |(i, j)| (i + i / 7) % [2, 1, 5][j]);
    let w = Vector::from_shape_fn(521, |i| (i % 7) as f64);
    let config = RandomForestClassifier::new()
        .with_n_estimators(5)
        .with_max_depth(Some(4))
        .with_random_state(42)
        .with_oob_score(true);
    let fit = |x| {
        config.fit_multiple_with_sampling(
            x,
            &y,
            &w,
            ForestClassWeight::BalancedSubsample,
            Some(0.3),
        )
    };
    let dense = fit(Features::from(&x))?.0;
    let sparse = fit(Features::from(&csr))?.0;
    assert_eq!(dense.apply(&csr)?, sparse.apply(&x)?);
    assert_eq!(dense.predict_proba(&x)?, sparse.predict_proba(&csr)?);
    assert_eq!(dense.predict(&x)?, sparse.predict(&csr)?);
    assert_eq!(dense.oob_probabilities(), sparse.oob_probabilities());
    let target = y.mapv(|v| v as f64);
    let config = ExtraTreesRegressor::new()
        .with_n_estimators(4)
        .with_random_state(84);
    let left = config.fit_multiple(&x, &target, Some(&w))?;
    let right = config.fit_multiple(&csr, &target, Some(&w))?;
    assert_eq!(left.predict(&x)?, right.predict(&csr)?);
    assert_eq!(left.apply(&csr)?, right.apply(&x)?);
    Ok(())
}

#[test]
fn matrix_fits_reject_empty_axes_invalid_targets_and_misalignment() {
    let x = Matrix::zeros((2, 2));
    for shape in [(2, 0), (0, 2), (1, 2)] {
        assert!(
            DecisionTreeRegressor::new()
                .fit_multiple(&x, &Matrix::zeros(shape), None)
                .is_err()
        );
        assert!(
            RandomForestClassifier::new()
                .fit_multiple(&x, &Array2::zeros(shape), None)
                .is_err()
        );
    }
    let y = array![[0., 3.], [f64::NAN, 1.]];
    assert!(
        ExtraTreesRegressor::new()
            .fit_multiple(&x, &y, None)
            .is_err()
    );
    let y = array![[1, 2], [2, 3]];
    assert!(
        ExtraTreeClassifier::new()
            .fit_multiple(&x, &y, Some(&array![1.]))
            .is_err()
    );
    assert!(
        RandomForestClassifier::new()
            .fit_multiple_with_sampling(&x, &y, &array![0., 1.], ForestClassWeight::Balanced, None)
            .is_err()
    );
}

#[cfg(feature = "serde")]
mod checkpoint;

#[cfg(feature = "serde")]
#[test]
fn reload_checks_each_output_even_if_the_combined_width_is_correct() -> checkpoint::Test {
    use checkpoint::reject;
    use serde_json::{from_value, json, to_value};
    let x = Matrix::zeros((3, 1));
    let y = array![[7, 10], [4, 10], [4, 20]];
    let tree = DecisionTreeClassifier::new().fit_multiple(&x, &y, None)?;
    let record = to_value(&tree)?;
    let saved: MultiTreeClassifier = from_value(record.clone())?;
    assert_eq!(saved.predict_proba(&x)?, tree.predict_proba(&x)?);
    reject::<MultiTreeClassifier>(
        &record,
        &[
            ("/classes/0", json!([7, 4])),
            ("/classes/1", json!([])),
            ("/tree/nodes/0/Leaf/data", json!([1., 0.5, 0.25, 0.25])),
        ],
    );
    let forest = RandomForestClassifier::new()
        .with_n_estimators(3)
        .with_oob_score(true)
        .fit_multiple(&x, &y, Some(&array![0., 1., 0.]))?;
    let record = to_value(&forest)?;
    let saved: MultiForestClassifier = from_value(record.clone())?;
    assert_eq!(saved.oob_probabilities(), forest.oob_probabilities());
    reject::<MultiForestClassifier>(
        &record,
        &[
            ("/classes/0", json!([4, 4])),
            ("/forest/trees/1/nodes/0/Leaf/data", json!([0., 0., 1., 1.])),
            ("/forest/out_of_bag/predictions/data/0", json!(0.5)),
        ],
    );
    let t = y.mapv(|v| v as f64);
    let tree = DecisionTreeRegressor::new().fit_multiple(&x, &t, None)?;
    let record = to_value(&tree)?;
    let saved: MultiTreeRegressor = from_value(record.clone())?;
    assert_eq!(saved.predict(&x)?, tree.predict(&x)?);
    reject::<MultiTreeRegressor>(&record, &[("/outputs", json!(0)), ("/outputs", json!(1))]);
    let reg = ExtraTreesRegressor::new()
        .with_n_estimators(2)
        .fit_multiple(&x, &t, None)?;
    let record = to_value(&reg)?;
    let saved: MultiForestRegressor = from_value(record.clone())?;
    assert_eq!(saved.predict(&x)?, reg.predict(&x)?);
    reject::<MultiForestRegressor>(
        &record,
        &[("/outputs", json!(1)), ("/outputs", json!(usize::MAX))],
    );
    Ok(())
}
