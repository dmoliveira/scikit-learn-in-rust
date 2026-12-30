use sklearn_rust::{
    Matrix, Result, Vector, array,
    csr::Features,
    ensemble::{
        ExtraTreesClassifier, ForestClassWeight, GradientBoostingClassifier,
        GradientBoostingRegressor, RandomForestRegressor,
    },
    tree::{
        ClassificationCriterion, DecisionTreeClassifier, DecisionTreeRegressor,
        ExtraTreeClassifier, ExtraTreeRegressor, MaxFeatures, Node,
    },
};

#[test]
fn prune_left_child_then_root_at_the_exact_cost() -> Result<()> {
    // Root cuts column 0. Splitting the left branch on column 1 saves two
    // squared-error units over four observations. Its cost is exactly 0.5.
    let x = array![[0., 0.], [0., 1.], [1., 0.], [1., 1.]];
    let csr = Features::from(&x).to_csr()?;
    let y = array![0., 2., 10., 10.];
    let cfg = DecisionTreeRegressor::new();
    for scale in [0.25, 1., 32.] {
        let w = Vector::from_elem(4, scale);
        for rows in [Features::from(&x), Features::from(&csr)] {
            let fit = |a| cfg.with_ccp_alpha(a).fit_with_sample_weight(rows, &y, &w);
            let unpruned = fit(0.5_f64.next_down())?;
            assert_eq!((unpruned.depth(), unpruned.n_leaves()), (2, 3));
            assert_eq!(unpruned.impurity_decrease(), 20.75);
            assert_eq!(unpruned.predict(&csr)?, y);
            for alpha in [0.5, 20.25_f64.next_down()] {
                let pruned = fit(alpha)?;
                assert_eq!((pruned.depth(), pruned.n_leaves()), (1, 2));
                assert_eq!(pruned.impurity_decrease(), 20.25);
                assert_eq!(pruned.feature_importances(), &array![1., 0.]);
                assert!(matches!(pruned.nodes()[0], Node::Split { right: 2, .. }));
                assert_eq!(pruned.apply(&x)?, array![1, 1, 2, 2]);
                assert_eq!(pruned.predict(&csr)?, array![1., 1., 10., 10.]);
            }
            let root = fit(20.25)?;
            assert_eq!((root.depth(), root.n_leaves()), (0, 1));
            assert_eq!(root.impurity_decrease(), 0.);
            assert_eq!(root.feature_importances(), &array![0., 0.]);
            assert_eq!(root.predict(&x)?, Vector::from_elem(4, 5.5));
        }
    }
    Ok(())
}

#[test]
fn zero_gain_root_survives_when_both_children_pay_for_it() -> Result<()> {
    let x = array![[0., 0.], [0., 1.], [1., 0.], [1., 1.]];
    let y = array![8, 2, 2, 8];
    let targets = array![[8, 4], [2, 9], [2, 9], [8, 4]];
    for (criterion, cost) in [
        (ClassificationCriterion::Gini, 0.5_f64 / 3.),
        (ClassificationCriterion::Entropy, 1. / 3.),
    ] {
        let cfg = DecisionTreeClassifier::new().with_criterion(criterion);
        for alpha in [0., cost.next_down()] {
            let fit = cfg.with_ccp_alpha(alpha).fit(&x, &y)?;
            assert_eq!(fit.n_leaves(), 4);
            assert_eq!(fit.predict(&x)?, y);
            let multi = cfg.with_ccp_alpha(alpha).fit_multiple(&x, &targets, None)?;
            assert_eq!(multi.n_leaves(), 4);
            assert_eq!(multi.predict(&x)?, targets);
        }
        let fit = cfg.with_ccp_alpha(cost).fit(&x, &y)?;
        assert_eq!(fit.n_leaves(), 1);
        assert_eq!(fit.predict_proba(&x)?.row(0), array![0.5, 0.5]);
        let multi = cfg.with_ccp_alpha(cost).fit_multiple(&x, &targets, None)?;
        assert_eq!(multi.n_leaves(), 1);
        assert_eq!(multi.predict(&x)?.row(0), array![2, 4]);
    }
    Ok(())
}

#[test]
fn pruning_preserves_class_gains_smaller_than_one_ulp_of_the_loss() -> Result<()> {
    let x = array![[0.], [0.], [1.], [1.]];
    let y = array![0, 1, 1, 0];
    let d = 2f64.powi(-30);
    let w = array![1. + d, 1. - d, 1. + d, 1. - d];
    // The two class probabilities move away from 1/2 by d/2. The Gini
    // decrease is d²/2. Entropy in bits gains d²/(2 ln 2) + O(d^4).
    for (criterion, factor) in [
        (ClassificationCriterion::Gini, 1.),
        (ClassificationCriterion::Entropy, std::f64::consts::LOG2_E),
    ] {
        let cost = d * d * factor / 2.;
        let cfg = DecisionTreeClassifier::new().with_criterion(criterion);
        for (alpha, count) in [(cost / 2., 2), (cost * 2., 1)] {
            let fit = cfg
                .with_ccp_alpha(alpha)
                .fit_with_sample_weight(&x, &y, &w)?;
            assert_eq!(fit.n_leaves(), count);
        }
    }
    Ok(())
}

#[test]
fn missing_routes_and_shared_targets_use_the_weighted_parent_prediction() -> Result<()> {
    let x = array![[0.], [0.], [f64::NAN], [f64::NAN]];
    let w = array![1., 2., 1., 0.];
    let y = array![[0., 1.], [0., 1.], [4., 1.], [128., -3.]];
    // The first output gains 3 per unit mass, the second gains nothing.
    let cfg = ExtraTreeRegressor::new();
    let fit = cfg
        .with_ccp_alpha(1.5_f64.next_down())
        .fit_multiple(&x, &y, Some(&w))?;
    assert_eq!(fit.apply(&x)?, array![1, 1, 2, 2]);
    let root = cfg.with_ccp_alpha(1.5).fit_multiple(&x, &y, Some(&w))?;
    assert_eq!(root.predict(&x)?, Matrix::ones((4, 2)));
    let fit = ExtraTreeClassifier::new()
        .with_ccp_alpha(0.375)
        .fit_with_sample_weight(&x, &array![9, 9, 4, 1], &w)?;
    assert_eq!(fit.predict_proba(&x)?.row(0), array![0., 0.25, 0.75]);
    Ok(())
}

#[test]
fn forest_uses_the_cost_of_each_sample_and_preserves_vote_membership() -> Result<()> {
    let x = array![[0.], [0.], [1.], [1.]];
    let y = array![0., 0., 2., 2.];
    let cfg = RandomForestRegressor::new()
        .with_n_estimators(48)
        .with_max_samples(Some(2))
        .with_oob_score(true);
    let plain = cfg.fit(&x, &y)?;
    let kept = cfg.with_ccp_alpha(1.0_f64.next_down()).fit(&x, &y)?;
    assert_eq!(plain.apply(&x)?, kept.apply(&x)?);
    assert!(kept.trees().iter().any(|t| t.n_leaves() == 2));
    let cut = cfg.with_ccp_alpha(1.).fit(&x, &y)?;
    assert!(cut.trees().iter().all(|t| t.n_leaves() == 1));
    assert_eq!(
        plain.out_of_bag.as_ref().unwrap().counts,
        cut.out_of_bag.as_ref().unwrap().counts
    );
    let cfg = ExtraTreesClassifier::new()
        .with_n_estimators(32)
        .with_bootstrap(true)
        .with_max_samples(Some(3))
        .with_max_features(MaxFeatures::All);
    let balanced = |alpha| {
        cfg.with_ccp_alpha(alpha).fit_with_class_weight(
            &x,
            &array![1, 1, 9, 9],
            &Vector::ones(4),
            ForestClassWeight::BalancedSubsample,
        )
    };
    assert!(balanced(0.49)?.trees().iter().any(|t| t.n_leaves() == 2));
    assert!(balanced(0.5)?.trees().iter().all(|t| t.n_leaves() == 1));
    Ok(())
}

#[test]
fn boosting_prunes_gradients_before_updating_terminal_values() -> Result<()> {
    let x = array![[0.], [0.], [1.], [1.]];
    let csr = Features::from(&x).to_csr()?;
    let reg = GradientBoostingRegressor::new()
        .with_n_estimators(2)
        .with_learning_rate(0.5)
        .with_ccp_alpha(0.25)
        .fit(&csr, &array![0., 0., 2., 2.])?;
    assert_eq!(reg.trees()[0].n_leaves(), 2);
    assert_eq!(reg.trees()[1].n_leaves(), 1);
    assert_eq!(reg.predict(&x)?, array![0.5, 0.5, 1.5, 1.5]);
    let cfg = GradientBoostingClassifier::new()
        .with_n_estimators(1)
        .with_learning_rate(1.);
    let y = array![4, 4, 9, 9];
    let fit = cfg.with_ccp_alpha(0.25_f64.next_down()).fit(&x, &y)?;
    assert_eq!(fit.predict(&csr)?, y);
    let fit = cfg.with_ccp_alpha(0.25).fit(&csr, &y)?;
    assert_eq!(fit.predict_proba(&x)?, Matrix::from_elem((4, 2), 0.5));
    assert_eq!(fit.feature_importances(), &array![0.]);
    Ok(())
}

#[test]
fn reject_invalid_penalties_even_on_pure_targets() {
    let x = Matrix::zeros((2, 1));
    for bad in [-1., f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(
            DecisionTreeClassifier::new()
                .with_ccp_alpha(bad)
                .fit(&x, &array![4, 4])
                .is_err()
        );
        assert!(
            RandomForestRegressor::new()
                .with_ccp_alpha(bad)
                .fit(&x, &array![1., 1.])
                .is_err()
        );
        assert!(
            GradientBoostingRegressor::new()
                .with_ccp_alpha(bad)
                .fit(&x, &array![1., 1.])
                .is_err()
        );
    }
}

#[cfg(feature = "serde")]
#[test]
fn compacted_split_indices_and_leaf_values_survive_reload()
-> std::result::Result<(), Box<dyn std::error::Error>> {
    use sklearn_rust::tree::FittedDecisionTreeRegressor;
    let x = Matrix::from_shape_fn((8, 1), |(i, _)| i as f64);
    let y = array![0., 1., 2., 3., 20., 21., 40., 41.];
    let model = DecisionTreeRegressor::new()
        .with_ccp_alpha(0.5)
        .fit(&x, &y)?;
    let saved: FittedDecisionTreeRegressor = serde_json::from_slice(&serde_json::to_vec(&model)?)?;
    assert_eq!(saved.n_leaves(), 3);
    assert_eq!(saved.depth(), 2);
    assert_eq!(saved.apply(&x)?, model.apply(&x)?);
    assert_eq!(
        saved.predict(&x)?,
        array![1.5, 1.5, 1.5, 1.5, 20.5, 20.5, 40.5, 40.5]
    );
    Ok(())
}
