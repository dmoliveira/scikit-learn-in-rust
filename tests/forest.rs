use sklearn_rust::{ensemble::*, *};

#[test]
fn global_balance_changes_the_draw_distribution_before_sampling() -> Result<()> {
    let x = array![[0.], [1.], [2.], [3.]];
    let y = array![2, 2, 2, 7];
    let forest = ExtraTreesClassifier::new()
        .with_bootstrap(true)
        .with_n_estimators(64)
        .with_random_state(37)
        .with_oob_score(true);
    // Masses 4 and 12 become 8 apiece, keeping 1:1:2 within the first class.
    let model = forest.fit_with_class_weight(
        &x,
        &y,
        &array![1., 1., 2., 12.],
        ForestClassWeight::Balanced,
    )?;
    let explicit = forest.fit_with_sample_weight(&x, &y, &array![2., 2., 4., 8.])?;
    assert_eq!(model.apply(&x)?, explicit.apply(&x)?);
    assert_eq!(model.predict_proba(&x)?, explicit.predict_proba(&x)?);
    assert_eq!(
        model.out_of_bag.as_ref().unwrap().counts,
        explicit.out_of_bag.as_ref().unwrap().counts
    );
    // The needed class multiplier can overflow even though every final
    // row weight is representable.
    let tiny = forest
        .with_bootstrap(false)
        .with_oob_score(false)
        .fit_with_class_weight(
            &Matrix::ones((4, 1)),
            &y,
            &array![1., 2., 1., 5e-324],
            ForestClassWeight::Balanced,
        )?;
    assert_eq!(tiny.predict_proba(&array![[1.]])?, array![[0.5, 0.5]]);
    Ok(())
}

#[test]
fn bootstrap_balance_uses_draw_counts_and_preserves_out_of_bag_membership() -> Result<()> {
    // Two identical feature rows with distinct labels. Each tree containing
    // both labels must vote 50/50, even when one was sampled more often.
    let x = array![[1.], [1.]];
    let y = array![4, 99];
    let weights = array![2., 1.];
    let forest = RandomForestClassifier::new()
        .with_n_estimators(128)
        .with_random_state(12)
        .with_max_samples(Some(5))
        .with_oob_score(true);
    let original = forest.fit_with_sample_weight(&x, &y, &weights)?;
    let balanced =
        forest.fit_with_class_weight(&x, &y, &weights, ForestClassWeight::BalancedSubsample)?;
    let counts = &balanced.out_of_bag.as_ref().unwrap().counts;
    assert_eq!(counts, &original.out_of_bag.as_ref().unwrap().counts);
    let both = 128 - counts[0] - counts[1];
    assert!(both > 0 && both < 128);
    let p = (counts[1] as f64 + both as f64 / 2.) / 128.;
    assert_eq!(
        balanced.predict_proba(&x)?,
        array![[p, 1. - p], [p, 1. - p]]
    );
    assert_ne!(balanced.predict_proba(&x)?, original.predict_proba(&x)?);
    Ok(())
}

#[test]
fn out_of_bag_replays_draws_without_leaking_the_query() -> Result<()> {
    // With one row per draw, a tree predicts that row's target everywhere.
    // OOB rows must average exactly the trees whose target is not their own.
    let x = array![[0.], [1.], [2.]];
    let y = array![2., 5., 17.];
    let cfg = RandomForestRegressor::new()
        .with_random_state(43)
        .with_n_estimators(50)
        .with_max_samples(Some(1))
        .with_oob_score(true);
    let model = cfg.fit(&x, &y)?;
    let oob = model.out_of_bag.as_ref().unwrap();
    let predictions = model.predict(&x)?;
    for i in 0..3 {
        let seen = 50 - oob.counts[i];
        assert!(seen > 0 && seen < 50);
        let sum = predictions[i] * 50. - y[i] * seen as f64;
        assert!((oob.predictions[[i, 0]] - sum / oob.counts[i] as f64).abs() < 1e-12);
    }
    assert!(cfg.with_bootstrap(false).fit(&x, &y).is_err());
    let weighted = cfg.fit_with_sample_weight(&x, &y, &array![0., 1., 0.])?;
    assert_eq!(weighted.predict(&x)?, array![5., 5., 5.]);
    assert_eq!(
        weighted.out_of_bag.as_ref().unwrap().counts,
        array![50, 0, 50]
    );
    Ok(())
}

#[test]
fn forest_predictions_and_seeds_are_independent_of_worker_count() -> Result<()> {
    let x = Matrix::from_shape_fn((200, 5), |(i, j)| ((i * 67 + j * 31) % 101) as f64);
    let y = x.column(0).mapv(|v| if v > 45. { 99 } else { 4 });
    let run = |n| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .build()
            .unwrap()
            .install(|| {
                RandomForestClassifier::new()
                    .with_n_estimators(25)
                    .with_random_state(919)
                    .with_oob_score(true)
                    .fit(&x, &y)
            })
    };
    let first = run(1)?;
    let second = run(4)?;
    assert_eq!(first.classes(), &[4, 99]);
    assert_eq!(first.apply(&x)?, second.apply(&x)?);
    assert_eq!(first.predict_proba(&x)?, second.predict_proba(&x)?);
    assert_eq!(first.predict(&x)?, y);
    assert!(first.out_of_bag.as_ref().unwrap().score > 0.9);
    assert_eq!(first.feature_importances(), second.feature_importances());
    Ok(())
}

#[test]
fn extra_trees_retain_unseen_class_columns_and_constant_targets() -> Result<()> {
    let x = array![[0.], [1.], [2.], [3.]];
    let fit = ExtraTreesClassifier::new()
        .with_n_estimators(4)
        .fit_with_sample_weight(&x, &array![8, 9, 9, 20], &array![1., 1., 1., 0.])?;
    let proba = fit.predict_proba(&x)?;
    assert_eq!(proba.dim(), (4, 3));
    assert_eq!(proba.column(2).sum(), 0.);
    assert_eq!(proba.sum_axis(Axis(1)), Vector::ones(4));
    let m = ExtraTreesRegressor::new()
        .with_n_estimators(4)
        .fit(&x, &Vector::from_elem(4, 3.))?;
    assert_eq!(m.predict(&x)?, Vector::from_elem(4, 3.));
    assert_eq!(m.feature_importances().sum(), 0.);
    Ok(())
}
