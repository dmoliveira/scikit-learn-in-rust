use sklearn_rust::{
    Axis, Labels, Matrix, Result, Vector, array,
    csr::{CsrMatrix, Features},
    ensemble::{AdaBoostClassifier, AdaBoostLoss, AdaBoostRegressor},
    tree::DecisionTreeRegressor,
};

#[test]
fn weighted_stumps_keep_class_order_and_centered_scores() -> Result<()> {
    let x = CsrMatrix::new(
        (5, 1),
        vec![0, 1, 1, 1, 2, 3],
        vec![0; 3],
        vec![-1., 1., 3.],
    )?;
    let cfg = AdaBoostClassifier::new().with_random_state(42);
    let fit =
        cfg.fit_with_sample_weight(&x, &array![9, 9, 9, 2, 9], &array![1., 2., 1., 2., 0.])?;
    assert_eq!(fit.classes(), [2, 9]);
    assert_eq!(fit.estimator_errors(), [0.]);
    assert_eq!(fit.estimator_weights(), [1.]);
    assert_eq!(fit.predict(&x)?, array![9, 9, 9, 2, 2]);
    let q = array![[0.], [1.], [2.]];
    assert_eq!(fit.decision_function(&q)?, array![[2.], [-2.], [-2.]]);
    let p = fit.predict_proba(&q)?;
    assert!((p[[0, 1]] - 1. / (1. + (-2_f64).exp())).abs() < 1e-15);
    let single = cfg.fit(&x, &Labels::from_elem(5, 7))?;
    assert_eq!(single.decision_function(&x)?, Matrix::zeros((5, 1)));
    assert_eq!(single.predict_proba(&x)?, Matrix::ones((5, 1)));
    Ok(())
}

#[test]
fn r2_preserves_repeated_observations_in_the_minimum_leaf_count() -> Result<()> {
    let x = array![[0.], [1.], [2.], [3.], [4.], [5.]];
    let y = array![1., 2., 1., 1., 4., 4.];
    // RandomState(0) consumes a tree seed then six weighted choices.
    let ids = [3, 5, 5, 5, 3, 2];
    let template = DecisionTreeRegressor::new().with_min_samples_leaf(3);
    let explicit = template
        .with_random_state(209652396)
        .fit(&x.select(Axis(0), &ids), &y.select(Axis(0), &ids))?;
    let cfg = AdaBoostRegressor {
        estimator: template,
        ..Default::default()
    }
    .with_n_estimators(1);
    let sparse = Features::from(&x).to_csr()?;
    let fit = cfg.fit(&sparse, &y)?;
    assert_eq!(fit.predict(&x)?, array![1., 1., 1., 1., 1., 4.]);
    assert_eq!(fit.predict(&x)?, explicit.predict(&sparse)?);
    assert_eq!(fit.predict(&sparse)?, cfg.fit(&x, &y)?.predict(&x)?);
    Ok(())
}

#[test]
fn dense_and_sparse_fits_match_through_every_retained_round() -> Result<()> {
    let x = Matrix::from_shape_fn((119, 17), |(i, j)| {
        if (i * j + 3 * i) % 5 == 2 {
            (i * j % 9) as f64 - 4.
        } else {
            0.
        }
    });
    let q = Matrix::from_shape_fn((300, 17), |(i, j)| x[[(i * 7) % 119, j]] * 1.25);
    let rows = Features::from(&x).to_csr()?;
    let query = Features::from(&q).to_csr()?;
    let w = Vector::from_shape_fn(119, |i| (i % 7) as f64 * 0.25);
    for seed in [0, 17, 83] {
        let cfg = AdaBoostClassifier::new()
            .with_n_estimators(7)
            .with_random_state(seed)
            .with_learning_rate(0.6);
        let y = Labels::from_shape_fn(119, |i| {
            if x[[i, 1]] < 0. {
                8
            } else if x[[i, 4]] > 0. {
                27
            } else {
                5
            }
        });
        let a = cfg.fit_with_sample_weight(&x, &y, &w)?;
        let b = cfg.fit_with_sample_weight(&rows, &y, &w)?;
        assert_eq!(a.classes(), [5, 8, 27]);
        assert!(a.estimator_errors().len() > 1);
        assert_eq!(a.estimator_errors(), b.estimator_errors());
        assert_eq!(a.estimator_weights(), b.estimator_weights());
        assert_eq!(a.predict(&query)?, b.predict(&q)?);
        assert_eq!(a.decision_function(&query)?, b.decision_function(&q)?);
        assert_eq!(a.predict_proba(&q)?, b.predict_proba(&query)?);
        for row in a.decision_function(&q)?.rows() {
            assert!(row.sum().abs() < 2e-15);
        }
        let y = &x.column(1) + &x.column(9) * 0.4;
        for loss in [
            AdaBoostLoss::Linear,
            AdaBoostLoss::Square,
            AdaBoostLoss::Exponential,
        ] {
            let cfg = AdaBoostRegressor::new()
                .with_loss(loss)
                .with_random_state(seed)
                .with_n_estimators(7);
            let a = cfg.fit_with_sample_weight(&x, &y, &w)?;
            let b = cfg.fit_with_sample_weight(&rows, &y, &w)?;
            assert_eq!(a.estimator_weights(), b.estimator_weights());
            assert_eq!(a.estimator_errors(), b.estimator_errors());
            assert_eq!(a.predict(&query)?, b.predict(&q)?);
        }
    }
    Ok(())
}

#[test]
fn wide_resampling_uses_row_ids_and_rejects_invalid_inputs() -> Result<()> {
    let (n, p) = (16_384, 65_536);
    let mut offsets = vec![0; n + 1];
    offsets[n] = 1;
    let x = CsrMatrix::new((n, p), offsets, vec![p - 1], vec![1.])?;
    let mut y = Labels::zeros(n);
    y[n - 1] = 1;
    let mut w = Vector::ones(n);
    w[n - 1] = n as f64;
    let a = AdaBoostClassifier::new().fit(&x, &y)?;
    assert_eq!(a.predict(&x)?, y);
    let y = y.mapv(|i| i as f64);
    let reg = AdaBoostRegressor::new();
    let b = reg.fit_with_sample_weight(&x, &y, &w)?;
    assert_eq!(b.predict(&x)?, y);
    let wrong = CsrMatrix::new((1, 1), vec![0; 2], vec![], vec![])?;
    assert!(a.decision_function(&wrong).is_err());
    assert!(b.predict(&wrong).is_err());
    assert!(reg.fit(&x, &array![1.]).is_err());
    assert!(
        reg.fit_with_sample_weight(&x, &y, &Vector::zeros(n))
            .is_err()
    );
    let huge = CsrMatrix::new((2, usize::MAX), vec![0; 3], vec![], vec![])?;
    assert!(reg.fit(&huge, &array![0., 1.]).is_err());
    assert!(reg.fit(&array![[f64::NAN]], &array![1.]).is_err());
    Ok(())
}

#[cfg(feature = "serde")]
#[test]
fn restoring_a_checkpoint_checks_weights_errors_and_class_indices() -> Result<()> {
    use serde_json::{from_value, json, to_value};
    use sklearn_rust::ensemble::{FittedAdaBoostClassifier, FittedAdaBoostRegressor};
    let x = array![[0.], [1.], [2.]];
    let rows = Features::from(&x).to_csr()?;
    let fit = AdaBoostClassifier::new()
        .with_n_estimators(2)
        .fit(&rows, &array![5, 7, 11])?;
    let state = to_value(&fit).unwrap();
    let restored: FittedAdaBoostClassifier = from_value(state.clone()).unwrap();
    assert_eq!(fit.predict(&rows)?, restored.predict(&x)?);
    for (path, value) in [
        ("/classes", json!([11, 5, 7])),
        ("/classes", json!([5, 7])),
        ("/stages/weights/0", json!(0)),
        ("/stages/errors/0", json!(0)),
        ("/stages/errors", json!([0.4])),
        ("/stages/trees", json!([])),
        ("/stages/errors/1", json!(0.9)),
    ] {
        let mut bad = state.clone();
        *bad.pointer_mut(path).unwrap() = value;
        assert!(
            from_value::<FittedAdaBoostClassifier>(bad).is_err(),
            "{path}"
        );
    }
    let constant = Matrix::ones((2, 1));
    let reg = AdaBoostRegressor::new().fit(&constant, &array![0., 2.])?;
    assert_eq!(reg.estimator_weights(), [0.]);
    let mut saved = to_value(&reg).unwrap();
    let restored: FittedAdaBoostRegressor = from_value(saved.clone()).unwrap();
    assert_eq!(restored.predict(&constant)?, array![2., 2.]);
    saved["stages"]["weights"][0] = json!(1.);
    assert!(from_value::<FittedAdaBoostRegressor>(saved).is_err());
    Ok(())
}
