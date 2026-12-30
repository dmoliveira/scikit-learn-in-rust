use sklearn_rust::{ensemble::*, *};

#[test]
fn leaf_weight_counts_the_draws_after_bootstrap_and_balancing() -> Result<()> {
    let x = Matrix::from_shape_fn((8, 1), |(i, _)| i as f64);
    let y = x.column(0).to_owned();
    let w = Vector::from_elem(8, 100.);
    let forest = RandomForestRegressor::new()
        .with_n_estimators(20)
        .with_random_state(162)
        .with_min_weight_fraction_leaf(0.5);
    // Two distinct draws can split evenly. Three draws never can.
    let fit = forest
        .with_max_samples(Some(2))
        .fit_with_sample_weight(&x, &y, &w)?;
    assert!(fit.trees().iter().any(|t| t.n_leaves() == 2));
    let fit = forest
        .with_max_samples(Some(3))
        .fit_with_sample_weight(&x, &y, &w)?;
    assert!(fit.trees().iter().all(|t| t.n_leaves() == 1));
    let vote = RandomForestClassifier::new()
        .with_n_estimators(20)
        .with_max_samples(Some(3))
        .with_min_weight_fraction_leaf(0.5);
    let labels = array![0, 0, 0, 0, 1, 1, 1, 1];
    let fit = vote.fit_with_class_weight(&x, &labels, &w, ForestClassWeight::BalancedSubsample)?;
    assert!(fit.trees().iter().any(|t| t.n_leaves() == 2));
    Ok(())
}

#[test]
fn extra_counts_and_block_votes_match_weighted_walks() -> Result<()> {
    // Doubling every mass forces the general splitter while preserving ties.
    // Exercise all-missing, finite vs missing, constant and rounded columns.
    let x = Matrix::from_shape_fn((1031, 6), |(i, j)| match j {
        0 => f64::NAN,
        1 if i % 3 == 0 => f64::NAN,
        1 => 2.,
        2 => 1. + (i % 2) as f64 * 1e-10,
        3 if i % 11 == 0 => f64::NAN,
        _ => ((i * 31 + j * 17) % (53 + j)) as f64,
    });
    let columns = x.t().as_standard_layout().into_owned().reversed_axes();
    let options = ExtraTreesClassifier::new()
        .with_n_estimators(9)
        .with_random_state(42)
        .with_min_samples_leaf(3);
    for k in [2, 6, 32] {
        let y = Labels::from_shape_fn(x.nrows(), |i| 5 + 7 * ((i / 3 + i % 11) % k));
        let model = options.fit(&columns, &y)?;
        let control = options.fit_with_sample_weight(&x, &y, &Vector::from_elem(y.len(), 2.))?;
        let leaves = control.apply(&x)?;
        assert_eq!(model.apply(&columns)?, leaves);
        assert_eq!(model.feature_importances(), control.feature_importances());
        #[cfg(feature = "serde")]
        assert!(serde_json::to_vec(&model).unwrap() == serde_json::to_vec(&control).unwrap());
        let mut expected = Matrix::zeros((x.nrows(), k));
        for ((i, j), &id) in leaves.indexed_iter() {
            let tree::Node::Leaf(values) = &control.trees()[j].nodes()[id] else {
                panic!("apply returned an internal node");
            };
            expected.row_mut(i).scaled_add(1., values);
        }
        expected /= control.trees().len() as f64;
        assert_eq!(model.predict_proba(&columns)?, expected);
        assert_eq!(model.predict_proba(&x)?, expected);
    }
    Ok(())
}

#[test]
fn a_constant_in_the_left_subtree_can_split_the_right_subtree() -> Result<()> {
    // The best root split isolates six mostly negative rows. Both columns
    // are then constant on the left, but only the first is constant on the right.
    let x = Matrix::from_shape_fn((12, 2), |(i, j)| f64::from(i >= [6, 11][j]));
    let y = Labels::from_shape_fn(12, |i| usize::from((5..11).contains(&i)));
    let tree = tree::ExtraTreeClassifier::new()
        .with_max_features(tree::MaxFeatures::All)
        .fit(&x, &y)?;
    assert_eq!(tree.n_leaves(), 3);
    assert_eq!(tree.predict(&array![[1., 0.], [1., 1.]])?, array![1, 0]);
    Ok(())
}

#[test]
fn finite_tree_means_survive_overflow_in_full_and_partial_blocks() -> Result<()> {
    use csr::Features;
    let x = Matrix::zeros((8, 2));
    let rows = Features::from(&x).to_csr()?;
    let q = Matrix::zeros((1027, 2));
    let columns = q.t().as_standard_layout().into_owned().reversed_axes();
    let sparse = Features::from(&q).to_csr()?;
    for value in [1e308, -1e308, f64::MAX, -f64::MAX] {
        let y = Vector::from_elem(8, value);
        let expected = Vector::from_elem(q.nrows(), value);
        let forest = RandomForestRegressor::new()
            .with_n_estimators(2)
            .fit(&rows, &y)?;
        let extra = ExtraTreesRegressor::new()
            .with_n_estimators(11)
            .fit(&x, &y)?;
        for model in [forest, extra] {
            assert_eq!(model.predict(&q)?, expected);
            assert_eq!(model.predict(&columns)?, expected);
            assert_eq!(model.predict(&sparse)?, expected);
        }
    }
    Ok(())
}

#[test]
fn overflowing_held_votes_keep_their_own_membership_and_divisor() -> Result<()> {
    let x = Matrix::zeros((8, 1));
    let csr = csr::Features::from(&x).to_csr()?;
    let cfg = RandomForestRegressor::new()
        .with_n_estimators(64)
        .with_random_state(0)
        .with_oob_score(true);
    let control = cfg.fit(&x, &Vector::from_elem(8, 4.))?;
    let counts = &control.out_of_bag.as_ref().unwrap().counts;
    assert!(counts.iter().all(|&v| v > 1 && v < 64));
    for value in [1e308, -f64::MAX] {
        let y = Vector::from_elem(8, value);
        let fit = cfg.fit(&csr, &y)?;
        let held = fit.out_of_bag.as_ref().unwrap();
        assert_eq!(&held.counts, counts);
        assert_eq!(held.predictions.column(0), y);
        assert_eq!(held.score, 1.);
    }
    // A zero prediction for a row with no votes still enters the score.
    // A genuine overflow in the residual sum of squares remains an error.
    let mut weights = Vector::zeros(8);
    weights[0] = 1.;
    let fit = cfg.fit_with_sample_weight(&x, &Vector::from_elem(8, 4.), &weights)?;
    let held = fit.out_of_bag.as_ref().unwrap();
    assert_eq!(held.counts, array![0, 64, 64, 64, 64, 64, 64, 64]);
    assert_eq!(
        held.predictions.column(0),
        array![0., 4., 4., 4., 4., 4., 4., 4.]
    );
    assert_eq!(held.score, 0.);
    let err = cfg.fit_with_sample_weight(&x, &Vector::from_elem(8, 1e308), &weights);
    assert!(err.err().unwrap().contains("regression summary overflow"));
    Ok(())
}

#[test]
fn regression_votes_match_the_scalar_walk_through_partial_blocks() -> Result<()> {
    let x = Matrix::from_shape_fn((1027, 4), |(i, j)| {
        if i % 19 == j {
            f64::NAN
        } else {
            ((i * 23 + j * 7) % (31 + j)) as f64
        }
    });
    let y = Vector::from_shape_fn(x.nrows(), |i| (i as f64).sin());
    let forest = ExtraTreesRegressor::new()
        .with_n_estimators(13)
        .with_random_state(19)
        .fit(&x, &y)?;
    let mut expected = Vector::zeros(x.nrows());
    for t in forest.trees() {
        for (i, &id) in t.apply(&x)?.iter().enumerate() {
            let tree::Node::Leaf(values) = &t.nodes()[id] else {
                panic!("apply returned an internal node");
            };
            expected[i] += values[0];
        }
    }
    expected /= forest.trees().len() as f64;
    for n in [1, 3, 4, 5, 7, 8, 9, 511, 512, 513, 1027] {
        let query = x.slice(ndarray::s![..n, ..]).to_owned();
        assert_eq!(forest.predict(&query)?, expected.slice(ndarray::s![..n]));
    }
    Ok(())
}

#[test]
fn mixed_depth_votes_match_strided_queries_in_every_lane() -> Result<()> {
    let x = Matrix::from_shape_fn((128, 2), |(i, j)| (i >> j) as f64);
    let y = Labels::from_shape_fn(128, |i| if i < 96 { 0 } else { 1 + i % 3 });
    let weights = Vector::from_shape_fn(128, |i| 0.5 + (i % 5) as f64);
    let query = Matrix::from_shape_fn((527, 2), |(i, j)| {
        // Rotate the early leaf through the group. Include missing values
        // and scores that round back to a split threshold in float32.
        if i % 17 == j {
            f64::NAN
        } else if i % 8 == i / 8 % 8 {
            0.
        } else {
            ((95 + i % 33) >> j) as f64 + 0.5 + 1e-10
        }
    });
    let strided = query.t().as_standard_layout().into_owned().reversed_axes();
    assert!(strided.as_slice().is_none());
    for depth in [Some(1), None] {
        let forest = RandomForestClassifier::new()
            .with_n_estimators(11)
            .with_random_state(12)
            .with_max_depth(depth)
            .fit_with_sample_weight(&x, &y, &weights)?;
        assert_eq!(
            forest.predict_proba(&query)?,
            forest.predict_proba(&strided)?
        );
        assert!(forest.predict_proba(&array![[f64::MAX, 0.]]).is_err());
    }
    Ok(())
}

#[test]
fn fractional_draws_truncate_after_population_balance_and_before_normalization() -> Result<()> {
    let x = Matrix::from_shape_fn((12, 1), |(i, _)| i as f64);
    let y = Labels::from_shape_fn(12, |i| usize::from(i != 0));
    let cfg = RandomForestClassifier::new()
        .with_n_estimators(8)
        .with_random_state(5);
    let w = Vector::ones(12);
    for (mode, expected) in [
        (ForestClassWeight::Balanced, 11),
        (ForestClassWeight::BalancedSubsample, 12),
    ] {
        let (fit, draws) = cfg.fit_with_sampling(&x, &y, &w, mode, Some(1.))?;
        assert_eq!(draws, expected);
        let explicit = cfg
            .with_max_samples(Some(expected))
            .fit_with_class_weight(&x, &y, &w, mode)?;
        assert_eq!(fit.apply(&x)?, explicit.apply(&x)?);
        let (negative, draws) = cfg.fit_with_sampling(&x, &y, &(-&w), mode, Some(1.))?;
        assert_eq!(draws, 1);
        let single = cfg
            .with_max_samples(Some(1))
            .fit_with_class_weight(&x, &y, &w, mode)?;
        assert_eq!(negative.predict_proba(&x)?, single.predict_proba(&x)?);
    }
    let target = x.column(0).to_owned();
    let cfg = RandomForestRegressor::new().with_n_estimators(3);
    for fraction in [0., -0.1, 1.1, f64::INFINITY, f64::NAN] {
        assert!(
            cfg.fit_with_sampling(&x, &target, &w, Some(fraction))
                .is_err()
        );
    }
    for invalid in [cfg.with_max_samples(Some(4)), cfg.with_bootstrap(false)] {
        assert!(
            invalid
                .fit_with_sampling(&x, &target, &w, Some(0.5))
                .is_err()
        );
    }
    let huge = Vector::from_elem(12, 1e100);
    assert!(
        cfg.fit_with_sampling(&x, &target, &huge, Some(0.5))
            .is_err()
    );
    Ok(())
}

#[test]
fn reversing_bootstrap_weights_preserves_draws_and_votes() -> Result<()> {
    let x = Matrix::from_shape_fn((48, 3), |(i, j)| ((i * 11 + j * 17) % 23) as f64);
    let y = Labels::from_shape_fn(48, |i| i % 3);
    let w = Vector::from_shape_fn(48, |i| (i % 5) as f64);
    let cfg = RandomForestClassifier::new()
        .with_max_samples(Some(21))
        .with_n_estimators(24)
        .with_random_state(154)
        .with_oob_score(true);
    for mode in [
        ForestClassWeight::None,
        ForestClassWeight::Balanced,
        ForestClassWeight::BalancedSubsample,
    ] {
        let a = cfg.fit_with_class_weight(&x, &y, &w, mode)?;
        let b = cfg.fit_with_class_weight(&x, &y, &(-&w), mode)?;
        assert_eq!(a.apply(&x)?, b.apply(&x)?);
        assert_eq!(a.predict_proba(&x)?, b.predict_proba(&x)?);
        let (a, b) = (
            a.out_of_bag.as_ref().unwrap(),
            b.out_of_bag.as_ref().unwrap(),
        );
        assert_eq!(a.counts, b.counts);
        assert_eq!(a.predictions, b.predictions);
        assert_eq!(a.score, b.score);
    }
    Ok(())
}

#[test]
fn extreme_bootstrap_magnitudes_do_not_change_the_distribution() -> Result<()> {
    let x = Matrix::from_shape_fn((8, 1), |(i, _)| i as f64);
    let y = x.column(0).to_owned();
    let cfg = RandomForestRegressor::new()
        .with_n_estimators(24)
        .with_random_state(42)
        .with_oob_score(true);
    // Each increment rounds up in a sequential CDF, which overflows
    // even though the actual total and the checked reduction are finite.
    let mut w = Vector::from_elem(8, 0.53125 * 2_f64.powi(971));
    w[0] = f64::from_bits(f64::MAX.to_bits() - 4);
    w[7] = 0.;
    assert!(w.sum().is_finite());
    assert!(w.iter().sum::<f64>().is_infinite());
    for weights in [&w, &(-&w)] {
        let fit = cfg.fit_with_sample_weight(&x, &y, weights)?;
        assert_eq!(fit.predict(&x)?, Vector::zeros(8));
    }

    let normal = array![0., 1., 0., 0., 1., 0., 0., 2.];
    let tiny = &normal * -f64::from_bits(1);
    let a = cfg.fit_with_sample_weight(&x, &y, &normal)?;
    let b = cfg.fit_with_sample_weight(&x, &y, &tiny)?;
    assert_eq!(
        a.out_of_bag.as_ref().unwrap().counts,
        b.out_of_bag.as_ref().unwrap().counts
    );
    assert_eq!(a.apply(&x)?, b.apply(&x)?);
    Ok(())
}

#[test]
fn bootstrap_checks_signs_before_division_and_direct_fits_keep_positive_mass() -> Result<()> {
    let x = array![[0.], [1.], [2.]];
    let y = array![2., 5., 17.];
    let cfg = ExtraTreesRegressor::new().with_n_estimators(4);
    let neg = array![0., -1., -0.];
    assert!(cfg.fit_with_sample_weight(&x, &y, &neg).is_err());
    let sampled = cfg.with_bootstrap(true);
    let fit = sampled.fit_with_sample_weight(&x, &y, &neg)?;
    assert_eq!(fit.predict(&x)?, array![5., 5., 5.]);
    for bad in [
        array![f64::MAX, 0., -5e-324],
        array![-f64::MAX, 0., 5e-324],
        array![-f64::MAX, -f64::MAX, 0.],
        array![0., -0., 0.],
        array![0., f64::NEG_INFINITY, -1.],
    ] {
        assert!(sampled.fit_with_sample_weight(&x, &y, &bad).is_err());
    }
    Ok(())
}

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
