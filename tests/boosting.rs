use sklearn_rust::{
    csr::{CsrMatrix, Features},
    ensemble::*,
    *,
};

#[test]
fn absolute_and_pinball_steps_use_in_bag_residual_quantiles() -> Result<()> {
    use BoostingRegressionLoss::{AbsoluteError, Quantile};
    let x = array![[0.], [1.], [2.], [3.]];
    let y = array![0., 1., 3., 5.];
    let cfg = GradientBoostingRegressor::new()
        .with_n_estimators(1)
        .with_learning_rate(1.)
        .with_max_depth(Some(1));
    let rows = Features::from(&x).to_csr()?;
    for (loss, scale) in [(AbsoluteError, 1.), (Quantile(0.5), 0.5)] {
        let plain = cfg.fit_with_loss(&x, &y, None, loss)?;
        assert_eq!(plain.predict(&rows)?, array![0., 0., 3., 3.]);
        assert_eq!(plain.train_score, array![0.75 * scale]);
        let weighted = cfg.fit_with_loss(&rows, &y, Some(&Vector::ones(4)), loss)?;
        assert_eq!(weighted.predict(&x)?, array![0., 3., 3., 3.]);
        assert_eq!(weighted.train_score, array![scale]);
    }
    for q in [0., 1., f64::NAN] {
        assert!(cfg.fit_with_loss(&x, &y, None, Quantile(q)).is_err());
    }
    Ok(())
}

#[test]
fn stage_losses_keep_their_scale_when_weighted_products_overflow_or_underflow() -> Result<()> {
    let x = array![[0.], [1.], [2.], [3.]];
    let rows = Features::from(&x).to_csr()?;
    let mut cfg = GradientBoostingRegressor::new()
        .with_n_estimators(2)
        .with_learning_rate(0.5)
        .with_subsample(0.5)
        .with_random_state(42);
    cfg.options.init_zero = true;
    // Whichever two rows are drawn, each step halves every residual.
    for (target, scale) in [(4., 1.), (4., 4e307), (1., f64::from_bits(1)), (1e154, 8.)] {
        let y = Vector::from_elem(4, target);
        let w = Vector::from_elem(4, scale);
        for features in [Features::from(&x), Features::from(&rows)] {
            let fit = cfg.fit_with_sample_weight(features, &y, &w)?;
            let (held, decrease) = fit.oob.as_ref().unwrap();
            let mut previous = target * target;
            for i in 0..2 {
                let expected = previous / 4.;
                assert!((fit.train_score[i] / expected - 1.).abs() < 1e-14);
                assert_eq!(held[i], fit.train_score[i]);
                assert!((decrease[i] / (previous - expected) - 1.).abs() < 1e-14);
                previous = expected;
            }
        }
    }
    assert!(cfg.fit(&x, &Vector::from_elem(4, 1e155)).is_err());
    Ok(())
}

#[test]
fn unequal_stage_losses_use_the_weighted_mean_without_subsampling() -> Result<()> {
    let x = Matrix::zeros((4, 1));
    let y = array![4., 4., 4.5, 4.5];
    let w = array![2e307, 2e307, 4e307, 4e307];
    let mut cfg = GradientBoostingRegressor::new()
        .with_n_estimators(1)
        .with_learning_rate(0.5);
    cfg.options.init_zero = true;
    let fit = cfg.fit_with_sample_weight(&x, &y, &w)?;
    let prediction = fit.predict(&x)?[0];
    let expected = ((4. - prediction).powi(2) + 2. * (4.5 - prediction).powi(2)) / 3.;
    assert!((fit.train_score[0] - expected).abs() < 1e-14);
    assert!(fit.oob.is_none());
    Ok(())
}

#[test]
fn constant_binary_log_loss_survives_extreme_weight_scales() -> Result<()> {
    let x = Matrix::zeros((4, 1));
    let mut cfg = GradientBoostingClassifier::new().with_n_estimators(1);
    cfg.options.init_zero = true;
    for scale in [f64::from_bits(1), 1., 4e307] {
        let w = Vector::from_elem(4, scale);
        let fit = cfg.fit_with_sample_weight(&x, &array![0, 1, 0, 1], &w)?;
        assert!((fit.train_score[0] - 2. * 2_f64.ln()).abs() < 1e-14);
    }
    Ok(())
}

#[test]
fn shrinkage_halves_the_residual_at_every_stage() -> Result<()> {
    let x = array![[0.], [1.], [2.], [3.]];
    let y = array![1., 1., 3., 3.];
    let fit = GradientBoostingRegressor::new()
        .with_max_depth(Some(1))
        .with_learning_rate(0.5)
        .with_n_estimators(3)
        .fit(&x, &y)?;
    let stages: Vec<_> = fit.staged_predict(x.clone())?.collect();
    assert_eq!(stages[0], array![1.5, 1.5, 2.5, 2.5]);
    assert_eq!(stages[2], fit.predict(&x)?);
    assert_eq!(fit.train_score, array![0.25, 0.0625, 0.015625]);
    assert_eq!(fit.apply(&x)?.dim(), (4, 3));
    Ok(())
}

#[test]
fn newton_updates_use_the_same_pre_stage_probabilities() -> Result<()> {
    let x = array![[0.], [1.], [2.], [3.], [4.], [5.]];
    let cfg = GradientBoostingClassifier::new()
        .with_learning_rate(0.5)
        .with_n_estimators(1);
    let binary = cfg.fit(&x, &array![5, 5, 5, 8, 8, 8])?;
    assert_eq!(
        binary.decision_function(&x)?.column(0),
        array![-1., -1., -1., 1., 1., 1.]
    );
    let y = array![11, 11, 22, 22, 33, 33];
    let multi = cfg.fit(&x, &y)?;
    for ((i, j), &score) in multi.decision_function(&x)?.indexed_iter() {
        let expected = if i / 2 == j { 1. } else { -0.5 };
        assert!((score - expected).abs() < 1e-13);
    }
    assert_eq!(multi.predict(&x)?, y);
    assert_eq!(
        multi.staged_predict_proba(x.clone())?.last().unwrap(),
        multi.predict_proba(&x)?
    );
    assert!(
        cfg.fit_with_sample_weight(&x, &y, &array![1., 1., 0., 0., 0., 0.])
            .is_err()
    );
    Ok(())
}

#[test]
fn leaf_weight_uses_each_stages_in_bag_population() -> Result<()> {
    let x = Matrix::from_shape_fn((8, 1), |(i, _)| i as f64);
    let csr = Features::from(&x).to_csr()?;
    let y = x.column(0).to_owned();
    let cfg = GradientBoostingRegressor::new()
        .with_n_estimators(1)
        .with_min_weight_fraction_leaf(0.5);
    // Two distinct rows always split at half their total. With three
    // rows, no pair of children can have the same weight.
    for (fraction, count) in [(0.25, 2), (0.375, 1)] {
        let fit = cfg.with_subsample(fraction).fit(&csr, &y)?;
        assert_eq!(fit.trees()[0].n_leaves(), count);
    }
    Ok(())
}

#[test]
fn subsampling_reproducibly_holds_out_rows_and_tracks_loss() -> Result<()> {
    let x = Matrix::from_shape_fn((80, 1), |(i, _)| i as f64);
    let y = x.column(0).mapv(|v| (v / 10.).sin());
    let cfg = GradientBoostingRegressor::new()
        .with_random_state(7)
        .with_n_estimators(15)
        .with_subsample(0.65);
    let model = cfg.fit(&x, &y)?;
    let (history, delta) = model.oob.as_ref().unwrap();
    assert_eq!(model.oob, cfg.fit(&x, &y)?.oob);
    assert!(history[14] < history[0]);
    for i in 1..history.len() {
        assert_eq!(history[i - 1] - history[i], delta[i]);
    }
    assert!(cfg.with_learning_rate(0.).fit(&x, &y).is_err());
    assert!(cfg.with_subsample(1.2).fit(&x, &y).is_err());
    Ok(())
}

#[test]
fn weighted_csr_stages_match_dense_across_held_rows_and_classes() -> Result<()> {
    let x = Matrix::from_shape_fn((97, 13), |(i, j)| {
        if (i * j) % 7 == 2 {
            ((i + j) % 11) as f64 - 5.
        } else {
            0.
        }
    });
    let csr = Features::from(&x).to_csr()?;
    let q = Matrix::from_shape_fn((39, 13), |(i, j)| x[[(3 * i + 1) % 97, j]] * 1.5);
    let rows = Features::from(&q).to_csr()?;
    let w = Vector::from_shape_fn(97, |i| (i % 5) as f64 / 2.);
    let y = &x.column(4) - &x.column(9);
    let cfg = GradientBoostingRegressor::new()
        .with_random_state(162)
        .with_n_estimators(8)
        .with_subsample(0.7)
        .with_max_features(MaxFeatures::Count(3));
    let a = cfg.fit_with_sample_weight(&x, &y, &w)?;
    let b = cfg.fit_with_sample_weight(&csr, &y, &w)?;
    assert_eq!(a.train_score, b.train_score);
    assert_eq!(a.oob, b.oob);
    assert_eq!(a.feature_importances(), b.feature_importances());
    assert_eq!(a.apply(&rows)?, b.apply(&q)?);
    let stages = b.staged_predict(rows.clone())?;
    drop(b);
    let predictions: Vec<_> = stages.collect();
    assert_eq!(predictions.len(), 8);
    assert_eq!(predictions[7], a.predict(&rows)?);
    assert_eq!(
        predictions,
        a.staged_predict(q.clone())?.collect::<Vec<_>>()
    );

    let cfg = GradientBoostingClassifier {
        options: cfg.options,
    };
    for k in [2, 4] {
        let labels = Labels::from_shape_fn(97, |i| (i % k) * 10 + 7);
        let a = cfg.fit_with_sample_weight(&x, &labels, &w)?;
        let b = cfg.fit_with_sample_weight(&csr, &labels, &w)?;
        assert_eq!(a.train_score, b.train_score);
        assert_eq!(a.oob, b.oob);
        assert_eq!(a.feature_importances(), b.feature_importances());
        assert_eq!(a.apply(&q)?, b.apply(&rows)?);
        assert_eq!(a.predict(&rows)?, b.predict(&q)?);
        assert_eq!(a.decision_function(&q)?, b.decision_function(&rows)?);
        assert_eq!(a.predict_log_proba(&rows)?, b.predict_log_proba(&q)?);
        let dense: BoostingStages = a.staged_raw_predict(q.clone())?;
        let sparse: BoostingStages<CsrMatrix> = b.staged_raw_predict(rows.clone())?;
        assert!(dense.eq(sparse));
        assert!(
            a.staged_predict_proba(rows.clone())?
                .eq(b.staged_predict_proba(q.clone())?)
        );
        assert_eq!(
            b.staged_predict_proba(rows.clone())?.last().unwrap(),
            a.predict_proba(&q)?
        );
    }
    Ok(())
}

#[test]
fn sparse_queries_validate_before_the_first_stage_and_keep_zeros() -> Result<()> {
    let cfg = GradientBoostingRegressor::new().with_n_estimators(3);
    let x = CsrMatrix::new((4, 1), vec![0, 1, 1, 2, 3], vec![0; 3], vec![-3., 0., 2.])?;
    let y = array![4., 4., 4., 9.];
    let fit = cfg.fit(&x, &y)?;
    // The mean is 5.25. Each step leaves 90% of the remaining residual.
    let stages: Vec<_> = fit.staged_predict(x.clone())?.collect();
    for (i, stage) in stages.iter().enumerate() {
        let remaining = 0.9_f64.powi(i as i32 + 1);
        for (&value, &target) in stage.iter().zip(&y) {
            assert!((value - (target + (5.25 - target) * remaining)).abs() < 2e-15);
        }
    }
    assert_eq!(stages[2], fit.predict(&x)?);
    for bad in [
        CsrMatrix::new((4, 2), vec![0; 5], vec![], vec![])?,
        CsrMatrix::new((4, 1), vec![0, 0, 0, 0, 1], vec![0], vec![f64::MAX])?,
    ] {
        assert!(fit.predict(&bad).is_err());
        assert!(fit.apply(&bad).is_err());
        assert!(fit.staged_predict(bad).is_err());
    }
    assert!(cfg.fit(&x, &array![2.]).is_err());
    assert!(
        cfg.fit_with_sample_weight(&x, &y, &Vector::zeros(4))
            .is_err()
    );
    Ok(())
}

#[test]
fn one_nonzero_needs_no_dense_feature_matrix_for_stages() -> Result<()> {
    let (n, p) = (16_384, 65_536); // 8 GiB if expanded.
    let mut offsets = vec![0; n + 1];
    offsets[n] = 1;
    let x = CsrMatrix::new((n, p), offsets, vec![p - 1], vec![-1.])?;
    let mut y = Vector::zeros(n);
    y[n - 1] = 1.;
    let mut cfg = GradientBoostingRegressor::new()
        .with_n_estimators(2)
        .with_max_depth(Some(1))
        .with_learning_rate(0.5);
    cfg.options.init_zero = true;
    let fit = cfg.fit(&x, &y)?;
    assert_eq!(fit.feature_importances()[p - 1], 1.);
    assert_eq!(fit.staged_predict(x)?.last().unwrap(), y * 0.75);
    Ok(())
}
