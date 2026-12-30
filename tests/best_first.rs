use sklearn_rust::{
    Matrix, Result, Vector, array,
    csr::Features,
    ensemble::{
        ExtraTreesClassifier, GradientBoostingClassifier, GradientBoostingRegressor,
        RandomForestRegressor,
    },
    tree::{
        DecisionTreeClassifier, DecisionTreeRegressor, ExtraTreeClassifier, ExtraTreeRegressor,
        MaxFeatures, Node,
    },
};

#[test]
fn third_leaf_goes_to_the_larger_weighted_reduction() -> Result<()> {
    let x = Matrix::from_shape_fn((8, 1), |(i, _)| i as f64);
    let csr = Features::from(&x).to_csr()?;
    let y = array![0., 0., 2., 2., 10., 10., 17., 17.];
    let cfg = DecisionTreeRegressor::new().with_max_leaf_nodes(Some(3));
    // The two children can save 4 and 49 units of squared error.
    let right = cfg.fit(&csr, &y)?;
    assert_eq!(
        right.predict(&x)?,
        array![1., 1., 1., 1., 10., 10., 17., 17.]
    );
    assert_eq!(right.apply(&x)?, array![1, 1, 1, 1, 3, 3, 4, 4]);
    assert_eq!((right.depth(), right.n_leaves()), (2, 3));

    // Giving the last four rows 1/16 of their former weight makes the
    // reduction on the right 49/16. Its local variance is still larger.
    let w = Vector::from_shape_fn(8, |i| if i < 4 { 1. } else { 1. / 16. });
    let left = cfg.fit_with_sample_weight(&x, &y, &w)?;
    assert_eq!(
        left.predict(&csr)?,
        array![0., 0., 2., 2., 13.5, 13.5, 13.5, 13.5]
    );
    assert_eq!(left.apply(&csr)?, array![2, 2, 3, 3, 4, 4, 4, 4]);
    let both = cfg.with_max_leaf_nodes(Some(usize::MAX)).fit(&x, &y)?;
    assert_eq!(both.n_leaves(), 4);
    assert_eq!(both.predict(&csr)?, y);
    assert_eq!(both.apply(&csr)?, array![2, 2, 3, 3, 5, 5, 6, 6]);
    assert_eq!(cfg.with_max_depth(Some(1)).fit(&x, &y)?.n_leaves(), 2);
    assert_eq!(cfg.with_min_samples_leaf(3).fit(&x, &y)?.n_leaves(), 2);
    assert_eq!(
        cfg.with_min_weight_fraction_leaf(0.3)
            .fit(&x, &y)?
            .n_leaves(),
        2
    );
    Ok(())
}

#[test]
fn a_waiting_sibling_can_beat_the_most_recent_candidate() -> Result<()> {
    let x = Matrix::from_shape_fn((8, 1), |(i, _)| i as f64);
    let y = array![0., 2., 3., 4., 20., 20., 23., 26.];
    let fit = DecisionTreeRegressor::new()
        .with_max_leaf_nodes(Some(4))
        .fit(&x, &y)?;
    assert_eq!(
        fit.predict(&x)?,
        array![0., 3., 3., 3., 20., 20., 24.5, 24.5]
    );
    assert_eq!(fit.depth(), 2);
    // For the fifth leaf 23 and 26 separate before 2 and 4.
    let fit = DecisionTreeRegressor::new()
        .with_max_leaf_nodes(Some(5))
        .fit(&x, &y)?;
    assert_eq!(fit.predict(&x)?, array![0., 3., 3., 3., 20., 20., 23., 26.]);
    assert_eq!(fit.depth(), 3);
    Ok(())
}

#[test]
fn zero_gain_ties_expand_in_creation_order_then_pruning_sees_the_limited_tree() -> Result<()> {
    let x = array![[0., 0.], [0., 1.], [1., 0.], [1., 1.]];
    let csr = Features::from(&x).to_csr()?;
    let y = array![[1, 5], [9, 2], [9, 2], [1, 5]];
    let cfg = DecisionTreeClassifier::new().with_max_leaf_nodes(Some(3));
    let fit = cfg.fit_multiple(&csr, &y, None)?;
    let Node::Split { feature, right, .. } = fit.nodes()[0] else {
        panic!()
    };
    assert_eq!(right, 4);
    assert_eq!(fit.feature_importances()[feature], 0.);
    assert_eq!(fit.feature_importances()[1 - feature], 1.);
    assert_eq!(fit.impurity_decrease(), 0.25);
    let ids = fit.apply(&x)?;
    for i in 0..4 {
        assert_eq!(ids[i] == 4, x[[i, feature]] == 1.);
    }
    // One pure pair saves 1/4 for two extra leaves. If all four leaves
    // were allowed, pruning would keep them at the very same penalty.
    let pruned = cfg.with_ccp_alpha(0.125);
    assert_eq!(pruned.fit_multiple(&x, &y, None)?.n_leaves(), 1);
    assert_eq!(
        pruned
            .with_max_leaf_nodes(Some(4))
            .fit_multiple(&x, &y, None)?
            .predict(&csr)?,
        y
    );
    assert_eq!(
        cfg.with_min_impurity_decrease(0.01)
            .fit_multiple(&x, &y, None)?
            .n_leaves(),
        1
    );
    Ok(())
}

#[test]
fn randomized_siblings_keep_independent_constant_and_missing_features() -> Result<()> {
    let x = array![[0., 0.], [0., 0.], [1., 0.], [1., f64::NAN]];
    let y = array![1, 1, 7, 9];
    let targets = array![[1., 1.], [1., 1.], [9., 2.], [10., 3.]];
    for seed in 0..16 {
        let fit = ExtraTreeRegressor::new()
            .with_max_leaf_nodes(Some(3))
            .with_random_state(seed)
            .fit_multiple(&x, &targets, None)?;
        assert_eq!(fit.predict(&x)?, targets);
        let fit = ExtraTreeClassifier::new()
            .with_max_leaf_nodes(Some(3))
            .with_max_features(MaxFeatures::All)
            .with_random_state(seed)
            .fit(&x, &y)?;
        assert_eq!(fit.predict(&x)?, y);
    }
    Ok(())
}

#[test]
fn each_ensemble_tree_has_its_own_limit() -> Result<()> {
    let x = Matrix::from_shape_fn((16, 1), |(i, _)| i as f64);
    let rows = Features::from(&x).to_csr()?;
    let y = x.column(0).to_owned();
    let labels = array![1, 1, 2, 2, 3, 3, 1, 1, 2, 2, 3, 3, 1, 1, 2, 2];
    let rf = RandomForestRegressor::new()
        .with_n_estimators(24)
        .with_oob_score(true);
    let plain = rf.fit(&x, &y)?;
    let limited = rf.with_max_leaf_nodes(Some(3)).fit(&rows, &y)?;
    assert_eq!(
        limited.out_of_bag.as_ref().unwrap().counts,
        plain.out_of_bag.as_ref().unwrap().counts
    );
    assert!(limited.trees().iter().all(|t| t.n_leaves() == 3));
    let extra = ExtraTreesClassifier::new()
        .with_n_estimators(12)
        .with_max_leaf_nodes(Some(3))
        .fit(&rows, &labels)?;
    assert!(extra.trees().iter().all(|t| t.n_leaves() == 3));
    let reg = GradientBoostingRegressor::new()
        .with_n_estimators(3)
        .with_max_leaf_nodes(Some(3))
        .fit(&x, &y)?;
    assert!(reg.trees().iter().all(|t| t.n_leaves() == 3));
    let cls = GradientBoostingClassifier::new()
        .with_n_estimators(3)
        .with_max_leaf_nodes(Some(2))
        .fit(&rows, &labels)?;
    assert_eq!(cls.trees().len(), 9);
    assert!(cls.trees().iter().all(|t| t.n_leaves() == 2));
    assert_eq!(
        cls.staged_predict_proba(rows)?.last().unwrap(),
        cls.predict_proba(&x)?
    );
    Ok(())
}

#[test]
fn invalid_limits_are_rejected_before_growth() {
    let x = Matrix::zeros((2, 1));
    for limit in [Some(0), Some(1)] {
        let result = DecisionTreeRegressor::new()
            .with_max_leaf_nodes(limit)
            .fit(&x, &array![1., 1.]);
        assert_eq!(result.unwrap_err(), "max_leaf_nodes must be at least 2");
        assert!(
            ExtraTreesClassifier::new()
                .with_max_leaf_nodes(limit)
                .fit(&x, &array![1, 2])
                .is_err()
        );
        assert!(
            GradientBoostingRegressor::new()
                .with_max_leaf_nodes(limit)
                .fit(&x, &array![1., 1.])
                .is_err()
        );
    }
}

#[cfg(feature = "serde")]
#[test]
fn best_first_checkpoints_use_contiguous_depth_first_ranges()
-> std::result::Result<(), Box<dyn std::error::Error>> {
    use sklearn_rust::tree::FittedDecisionTreeRegressor;
    let x = Matrix::from_shape_fn((8, 1), |(i, _)| i as f64);
    let y = array![0., 0., 2., 2., 10., 10., 17., 17.];
    for (alpha, ids) in [
        (0., array![2, 2, 3, 3, 5, 5, 6, 6]),
        (0.5, array![1, 1, 1, 1, 3, 3, 4, 4]),
    ] {
        let fit = DecisionTreeRegressor::new()
            .with_max_leaf_nodes(Some(4))
            .with_ccp_alpha(alpha)
            .fit(&x, &y)?;
        let saved: FittedDecisionTreeRegressor =
            serde_json::from_slice(&serde_json::to_vec(&fit)?)?;
        assert_eq!(saved.apply(&x)?, ids);
        assert_eq!(fit.predict(&x)?, saved.predict(&x)?);
    }
    Ok(())
}
