use sklearn_rust::{tree::*, *};

#[test]
fn leaf_weight_uses_the_root_and_can_change_the_winning_cut() -> Result<()> {
    let x = array![[0.], [1.], [2.], [3.]];
    let csr = csr::Features::from(&x).to_csr()?;
    let y = array![0., 8., 8., 8.];
    let labels = array![[1, 7], [2, 9], [2, 9], [2, 9]];
    let w = array![1., 3., 2., 2.];
    let cfg = DecisionTreeRegressor::new();
    let exact = cfg.with_min_weight_fraction_leaf(0.125);
    assert_eq!(exact.fit_with_sample_weight(&x, &y, &w)?.predict(&csr)?, y);
    for fraction in [0.125_f64.next_up(), 0.25, 0.5] {
        // Split at 1.5. The left node has four weight units, but the
        // threshold for a second split still uses all eight.
        let fit = cfg
            .with_min_weight_fraction_leaf(fraction)
            .fit_with_sample_weight(&csr, &y, &w)?;
        assert_eq!(fit.predict(&x)?, array![6., 6., 8., 8.]);
        let multi = DecisionTreeClassifier::new()
            .with_min_weight_fraction_leaf(fraction)
            .fit_multiple(&x, &labels, Some(&(&w * 4.)))?;
        assert_eq!(multi.apply(&csr)?, array![1, 1, 2, 2]);
        assert_eq!(multi.predict_proba(&x)?[1].row(0), array![0.25, 0.75]);
    }
    for bad in [-0.01, 0.5_f64.next_up(), f64::NAN, f64::INFINITY] {
        assert!(cfg.with_min_weight_fraction_leaf(bad).fit(&x, &y).is_err());
    }
    Ok(())
}

#[test]
fn leaf_weight_checks_both_children_including_missing_rows() -> Result<()> {
    // There is only one possible partition. Reverse the lighter child,
    // including the finite-vs-missing split and the counting fast path.
    let y = array![0, 0, 0, 1];
    for last in [-1., 1., f64::NAN] {
        let x = array![[0.], [0.], [0.], [last]];
        let cfg = ExtraTreeClassifier::new();
        for (fraction, leaves) in [(0.25, 2), (0.25_f64.next_up(), 1)] {
            let tree = cfg.with_min_weight_fraction_leaf(fraction);
            assert_eq!(tree.fit(&x, &y)?.n_leaves(), leaves);
            let w = Vector::from_elem(4, 2.);
            assert_eq!(tree.fit_with_sample_weight(&x, &y, &w)?.n_leaves(), leaves);
        }
        let w = array![1., 1., 2., 4.];
        let tree = cfg.with_min_weight_fraction_leaf(0.5);
        assert_eq!(tree.fit_with_sample_weight(&x, &y, &w)?.n_leaves(), 2);
        let counted = tree.with_min_samples_leaf(2);
        assert_eq!(counted.fit_with_sample_weight(&x, &y, &w)?.n_leaves(), 1);
    }
    Ok(())
}

#[test]
fn weighted_classifier_routes_missing_and_keeps_class_order() -> Result<()> {
    let x = array![[0.], [1.], [2.], [3.], [f64::NAN], [f64::NAN]];
    let y = array![10, 10, 90, 90, 10, 90];
    let w = array![1., 1., 1., 1., 3., 1.];
    let model = DecisionTreeClassifier::new()
        .with_max_depth(Some(1))
        .fit_with_sample_weight(&x, &y, &w)?;
    assert_eq!(model.classes(), &[10, 90]);
    assert_eq!(model.n_leaves(), 2);
    assert_eq!(model.depth(), 1);
    assert_eq!(model.apply(&x)?, array![1, 1, 2, 2, 1, 1]);
    assert_eq!(
        model.predict_proba(&array![[f64::NAN], [3.]])?,
        array![[5. / 6., 1. / 6.], [0., 1.]]
    );
    let fit = DecisionTreeClassifier::new().fit(&x, &array![0, 0, 0, 0, 1, 1])?;
    assert_eq!(fit.predict(&array![[100.], [f64::NAN]])?, array![0, 1]);
    Ok(())
}

#[test]
fn zero_gain_root_unlocks_xor_and_respects_leaf_limits() -> Result<()> {
    let x = array![[0., 0.], [0., 1.], [1., 0.], [1., 1.]];
    let y = array![40, 10, 10, 40];
    let csr = csr::Features::from(&x).to_csr()?;
    let repeated = Matrix::from_shape_fn((20, 2), |(i, j)| x[[i % 4, j]]);
    let labels = Labels::from_shape_fn(20, |i| y[i % 4]);
    let weights = Vector::from_elem(4, 5.);
    for criterion in [
        ClassificationCriterion::Entropy,
        ClassificationCriterion::LogLoss,
        ClassificationCriterion::Gini,
    ] {
        let cfg = DecisionTreeClassifier::new().with_criterion(criterion);
        for model in [
            cfg.fit(&x, &y)?,
            cfg.fit(&repeated, &labels)?,
            cfg.fit_with_sample_weight(&x, &y, &weights)?,
            cfg.fit_with_sample_weight(&csr, &y, &weights)?,
        ] {
            assert_eq!(model.predict(&x)?, y, "{criterion:?}");
            assert_eq!(model.predict(&csr)?, y);
            assert_eq!(model.n_leaves(), 4);
            assert_eq!(model.feature_importances().sum(), 1.);
        }
        let limited = cfg.with_min_samples_leaf(2);
        assert_eq!(limited.fit(&x, &y)?.depth(), 1);
        let root = limited.fit_with_sample_weight(&x, &y, &weights)?;
        assert_eq!(root.depth(), 1);
        assert_eq!(root.impurity_decrease(), 0.);
        assert_eq!(root.feature_importances(), &array![0., 0.]);
        let blocked = cfg.with_min_impurity_decrease(0.01);
        assert_eq!(blocked.fit(&x, &y)?.depth(), 0);
        assert_eq!(
            blocked.fit_with_sample_weight(&csr, &y, &weights)?.depth(),
            0
        );
        assert!(cfg.with_min_samples_split(1).fit(&x, &y).is_err());
    }
    Ok(())
}

#[test]
fn a_small_positive_class_gain_still_counts_towards_the_threshold() -> Result<()> {
    // The two children have probabilities (1 ± d) / 2. The Gini reduction
    // is d² / 2; the entropy reduction is d² / (2 ln 2) + O(d^4).
    let d = 2f64.powi(-18);
    let x = array![[0.], [0.], [1.], [1.]];
    let y = array![0, 1, 1, 0];
    let w = array![1. + d, 1. - d, 1. + d, 1. - d];
    for (criterion, factor) in [
        (ClassificationCriterion::Gini, 1.),
        (ClassificationCriterion::Entropy, std::f64::consts::LOG2_E),
    ] {
        let expected = d * d * factor / 2.;
        let cfg = DecisionTreeClassifier::new().with_criterion(criterion);
        let model = cfg
            .with_min_impurity_decrease(expected * 0.9)
            .fit_with_sample_weight(&x, &y, &w)?;
        assert_eq!(model.n_leaves(), 2);
        assert!((model.impurity_decrease() / expected - 1.).abs() < 1e-9);
        let blocked = cfg
            .with_min_impurity_decrease(expected * 1.1)
            .fit_with_sample_weight(&x, &y, &w)?;
        assert_eq!(blocked.n_leaves(), 1);
    }
    Ok(())
}

#[test]
fn tiny_class_mass_keeps_the_entropy_split_finite() -> Result<()> {
    let x = array![[0.], [1.], [1.]];
    let y = array![1, 2, 3];
    let weights = array![1e-300, 1e40, 1e40];
    let fit = DecisionTreeClassifier::new()
        .with_criterion(ClassificationCriterion::Entropy)
        .fit_with_sample_weight(&x, &y, &weights)?;
    assert_eq!(fit.n_leaves(), 2);
    assert_eq!(fit.feature_importances(), &array![1.]);
    assert!(fit.impurity_decrease().is_finite());
    Ok(())
}

#[test]
fn large_offset_regression_and_reproducible_extra_trees() -> Result<()> {
    let x = array![[0.], [1.], [2.], [3.], [4.], [5.]];
    let y = array![0., 1., 0., 8., 9., 8.] + 1e12;
    let fit = DecisionTreeRegressor::new()
        .with_max_depth(Some(1))
        .fit(&x, &y)?;
    assert_eq!(
        fit.predict(&array![[2.5], [3.]])?,
        array![1e12 + 1. / 3., 1e12 + 8. + 1. / 3.]
    );
    let extra = ExtraTreeRegressor::new().with_random_state(10);
    assert_eq!(extra.fit(&x, &y)?.predict(&x)?, y);
    let cfg = ExtraTreeClassifier::new().with_random_state(55);
    let labels = array![0, 1, 0, 1, 0, 1];
    assert_eq!(
        cfg.fit(&x, &labels)?.apply(&x)?,
        cfg.fit(&x, &labels)?.apply(&x)?
    );
    assert!(
        extra
            .fit_with_sample_weight(&x, &y, &Vector::zeros(6))
            .is_err()
    );
    Ok(())
}
