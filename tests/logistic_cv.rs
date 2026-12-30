use sklearn_rust::{
    Axis, Labels, Matrix, Result, Vector, array,
    csr::{CsrMatrix, Features},
    linear_model::{LogisticRegression, LogisticRegressionCV, LogisticScore},
    model_selection::Split,
};

#[test]
fn logistic_grid_checks_penalties_outputs_and_actual_splits() -> Result<()> {
    let limit = isize::MAX as usize / size_of::<f64>();
    for count in [limit + 1, usize::MAX] {
        assert!(LogisticRegressionCV::try_grid(count).is_err());
        assert!(LogisticRegressionCV::grid(count).is_empty());
    }
    assert_eq!(LogisticRegressionCV::try_grid(0)?, Vec::<f64>::new());
    assert_eq!(LogisticRegressionCV::try_grid(3)?, vec![1e4, 1., 1e-4]);

    let y = Labels::from_iter((0..12).map(|i| i % 3));
    let empty = |p| CsrMatrix::new((12, p), vec![0; 13], vec![], vec![]);
    // Multiplying the slopes alone by the class count would still fit.
    let x = empty(limit / 3)?;
    assert_eq!(
        LogisticRegression::new().fit(&x, &y).map(drop),
        Err("too many features for linear model")
    );
    let cv = LogisticRegressionCV {
        cv: usize::MAX,
        alphas: vec![4., 2., 1.],
        l1_ratios: vec![0., 1.],
        store_paths: true,
        ..Default::default()
    };
    let splits: Vec<_> = (0..2)
        .map(|f| Split {
            train: (0..12).filter(|i| i % 2 == f).collect(),
            test: (0..12).filter(|i| i % 2 != f).collect(),
        })
        .collect();
    let x = empty(limit / (2 * 2 * 3 * 3))?;
    assert_eq!(
        cv.fit_with_splits(&x, &y, &splits, None).map(drop),
        Err("logistic validation grid is too large")
    );
    let fit = cv.fit_with_splits(&empty(7)?, &y, &splits, None)?;
    assert_eq!(fit.scores.dim(), (2, 2, 3));
    assert_eq!(fit.coefs_paths.unwrap().dim(), (2, 2, 3, 3, 8));
    Ok(())
}

#[test]
fn slope_subgradients_balance_unpenalized_bias() -> Result<()> {
    let x = Matrix::from_shape_fn((120, 9), |(i, j)| {
        ((i + 1) as f64 * (j + 2) as f64 * 0.073).sin()
    });
    let y = Labels::from_shape_fn(120, |i| {
        usize::from(x[[i, 2]] + 0.4 * x[[i, 7]] + (i as f64).sin() > 0.35)
    });
    let w = Vector::from_shape_fn(120, |i| (i % 4) as f64);
    let cfg = LogisticRegression::new()
        .with_alpha(6.)
        .with_tol(1e-9)
        .with_max_iter(500);
    for ratio in [0.5, 1.] {
        let fit = cfg.fit_elastic(&x, &y, Some(&w), ratio)?;
        let residual = (&fit.predict_proba(&x)?.column(1) - &y.mapv(|v| v as f64)) * &w;
        assert!(residual.sum().abs() < 1e-6);
        let slope = fit.weight_matrix().row(0);
        assert!(slope.iter().any(|&v| v == 0.) && slope[2] > 0.);
        for (&g, &v) in x.t().dot(&residual).iter().zip(slope) {
            let smooth = g + cfg.alpha * (1. - ratio) * v;
            let l1 = cfg.alpha * ratio;
            if v == 0. {
                assert!(smooth.abs() <= l1 + 1e-6);
            } else {
                assert!((smooth + l1 * v.signum()).abs() < 1e-6);
            }
        }
    }
    Ok(())
}

#[test]
fn held_out_loss_uses_only_training_rows_and_matches_independent_fits() -> Result<()> {
    let x = Matrix::from_shape_fn((54, 4), |(i, j)| {
        if (i + j) % 3 == 0 {
            0.
        } else {
            ((i * j + 3 * i) as f64).cos()
        }
    });
    let y = Labels::from_shape_fn(54, |i| [99, 4, 17][i % 3]);
    let w = Vector::from_shape_fn(54, |i| 0.5 + (i % 7) as f64);
    let cfg = LogisticRegressionCV {
        alphas: vec![8., 1.2],
        l1_ratios: vec![0., 0.3],
        cv: 3,
        scoring: LogisticScore::NegLogLoss,
        store_paths: true,
        tol: 1e-8,
        max_iter: 500,
        ..Default::default()
    };
    let fit = cfg.fit_with_sample_weight(&x, &y, &w)?;
    let csr = Features::from(&x).to_csr()?;
    let serial = LogisticRegressionCV {
        parallel_folds: 1,
        ..cfg.clone()
    }
    .fit_with_sample_weight(&csr, &y, &w)?;
    assert_eq!(fit.scores, serial.scores);
    assert_eq!(fit.n_iter, serial.n_iter);
    assert_eq!(fit.coefs_paths, serial.coefs_paths);
    assert_eq!((fit.alpha, fit.l1_ratio), (serial.alpha, serial.l1_ratio));
    for f in 0..3 {
        // Here each class contributes six of its rows to each fold.
        let (test, train): (Vec<_>, Vec<_>) = (0..54).partition(|i| i / 18 == f);
        for (r, &ratio) in cfg.l1_ratios.iter().enumerate() {
            for (a, &alpha) in cfg.alphas.iter().enumerate() {
                let independent = LogisticRegression::new()
                    .with_alpha(alpha)
                    .with_tol(cfg.tol)
                    .with_max_iter(cfg.max_iter)
                    .fit_elastic(
                        &x.select(Axis(0), &train),
                        &y.select(Axis(0), &train),
                        Some(&w.select(Axis(0), &train)),
                        ratio,
                    )?;
                let logp = independent.predict_log_proba(&x)?;
                let value = test
                    .iter()
                    .map(|&i| w[i] * logp[[i, independent.classes().binary_search(&y[i]).unwrap()]])
                    .sum::<f64>()
                    / w.select(Axis(0), &test).sum();
                assert!((value - fit.scores[[f, r, a]]).abs() < 2e-6);
            }
        }
    }
    Ok(())
}

#[test]
fn saturated_mistakes_tie_at_the_probability_floor_across_penalties() -> Result<()> {
    let x = array![
        [-2.],
        [-1.],
        [1.],
        [2.],
        [-1000.],
        [1000.],
        [-1500.],
        [1500.]
    ];
    let y = array![0, 0, 1, 1, 1, 0, 0, 1];
    let split = Split {
        train: vec![0, 1, 2, 3],
        test: vec![4, 5, 6, 7],
    };
    let cfg = LogisticRegressionCV {
        alphas: vec![1., 10.],
        scoring: LogisticScore::NegLogLoss,
        refit: false,
        tol: 1e-8,
        ..Default::default()
    };
    let fit = cfg.fit_with_splits(&x, &y, std::slice::from_ref(&split), None)?;
    let expected = (f64::EPSILON.ln() + (1. - f64::EPSILON).ln()) / 2.;
    assert_eq!(fit.alpha, 1.);
    assert!(fit.scores.iter().all(|&s| s == expected));
    let test = x.select(Axis(0), &split.test);
    let truth = y.select(Axis(0), &split.test);
    assert_eq!(fit.score(&test, &truth, None, cfg.scoring)?, expected);
    // A single confidently wrong prediction has a finite clipped loss
    // even if its unnormalized weighted loss exceeds f64::MAX.
    let heavy = array![1e307, 0., 0., 0.];
    assert_eq!(
        fit.score(&test, &truth, Some(&heavy), cfg.scoring)?,
        f64::EPSILON.ln()
    );
    assert_eq!(
        fit.score(&test, &array![0, 1, 0, 1], None, cfg.scoring)?,
        (1. - f64::EPSILON).ln()
    );
    Ok(())
}

#[test]
fn brier_scores_scale_only_two_classes_and_keep_absent_validation_labels() -> Result<()> {
    // Uniform predictions cost 1/4 for binary targets, 2/3 for three classes.
    // Every validation label is the same, so class count must come from fit.
    let x = Matrix::zeros((9, 1));
    for (classes, expected) in [(2, -0.25), (3, -2. / 3.)] {
        let y = Labels::from_shape_fn(9, |i| if i < 6 { i % classes } else { 0 });
        let split = Split {
            train: (0..6).collect(),
            test: vec![8, 6, 7],
        };
        let cfg = LogisticRegressionCV {
            scoring: LogisticScore::NegBrierScore,
            fit_intercept: false,
            refit: false,
            alphas: vec![3., 1.],
            ..Default::default()
        };
        let fit = cfg.fit_with_splits(&x, &y, &[split], None)?;
        assert!(fit.scores.iter().all(|&s| (s - expected).abs() < 1e-15));
        assert_eq!(fit.alpha, 3.);
        assert!((fit.score(&x, &y, None, cfg.scoring)? - expected).abs() < 1e-15);
    }
    Ok(())
}

#[test]
fn ranking_keeps_margin_order_after_probability_saturation() -> Result<()> {
    let x = array![[-2.], [-1.], [1.], [2.], [1e5], [9e4], [9e4], [8e4], [7e4]];
    let y = array![4, 4, 9, 9, 9, 4, 9, 4, 9];
    let w = array![1., 1., 1., 1., 2., 1., 1., 2., 0.];
    let split = Split {
        train: vec![0, 1, 2, 3],
        test: vec![6, 8, 5, 7, 4],
    };
    let csr = Features::from(&x).to_csr()?;
    let test = x.select(Axis(0), &split.test);
    let labels = y.select(Axis(0), &split.test);
    let weights = w.select(Axis(0), &split.test);
    // The second threshold admits a positive and a negative together.
    // Of nine weighted pairs, eight win outright and one ties.
    for (scoring, expected) in [
        (LogisticScore::AveragePrecision, 11. / 12.),
        (LogisticScore::RocAuc, 17. / 18.),
    ] {
        let cfg = LogisticRegressionCV {
            scoring,
            refit: false,
            fit_intercept: false,
            alphas: vec![1., 10.],
            ..Default::default()
        };
        for design in [Features::from(&x), Features::from(&csr)] {
            let fit = cfg.fit_with_splits(design, &y, std::slice::from_ref(&split), Some(&w))?;
            assert!(fit.predict_proba(&test)?.column(1).iter().all(|&p| p == 1.));
            assert!(fit.scores.iter().all(|&s| (s - expected).abs() < 1e-14));
            assert_eq!(fit.alpha, 1.);
            assert!((fit.score(&test, &labels, Some(&weights), scoring)? - expected).abs() < 1e-14);
            assert!(fit.score(&test, &Labels::zeros(5), None, scoring).is_err());
        }
    }
    Ok(())
}

#[test]
fn ranking_requires_binary_models_and_auc_needs_both_validation_classes() -> Result<()> {
    let x = Matrix::zeros((12, 2));
    let y = Labels::from_shape_fn(12, |i| i % 2);
    let mut w = Vector::ones(12);
    w[1] = 0.;
    w[3] = 0.;
    let mut cfg = LogisticRegressionCV {
        cv: 3,
        scoring: LogisticScore::AveragePrecision,
        alphas: vec![1.],
        ..Default::default()
    };
    let fit = cfg.fit_with_sample_weight(&x, &y, &w)?;
    assert_eq!(fit.scores[[0, 0, 0]], 0.);
    assert_eq!(fit.scores[[1, 0, 0]], 0.5);
    assert_eq!(fit.score(&x, &y, None, LogisticScore::RocAuc)?, 0.5);
    cfg.scoring = LogisticScore::RocAuc;
    assert!(cfg.fit_with_sample_weight(&x, &y, &w).is_err());
    let multi = Labels::from_shape_fn(12, |i| i % 3);
    assert!(cfg.fit(&x, &multi).is_err());
    Ok(())
}

#[test]
fn fold_errors_follow_stratified_order() {
    let x = Matrix::zeros((6, 1));
    let y = array![0, 1, 0, 1, 0, 1];
    // Fold 0 has no validation mass; fold 1 removes all weight for class 0.
    let w = array![0., 0., 1., 1., 0., 1.];
    let mut cfg = LogisticRegressionCV::new([1.]);
    cfg.cv = 3;
    cfg.parallel_folds = 0;
    assert!(cfg.fit(&x, &y).is_err());
    for width in [1, 2, usize::MAX] {
        cfg.parallel_folds = width;
        assert_eq!(
            cfg.fit_with_sample_weight(&x, &y, &w).unwrap_err(),
            "invalid logistic validation mass or score"
        );
    }
}

#[test]
fn fold_winner_averaging_and_ties_are_deterministic() -> Result<()> {
    let x = Matrix::zeros((12, 2));
    let y = array![4, 4, 9, 4, 4, 9, 4, 4, 9, 4, 4, 9];
    let cfg = LogisticRegressionCV {
        cv: 3,
        refit: false,
        alphas: vec![7., 1.],
        l1_ratios: vec![1., 0.],
        tol: 1e-9,
        ..Default::default()
    };
    let fit = cfg.fit(&x, &y)?;
    let serial = LogisticRegressionCV {
        parallel_folds: 1,
        ..cfg.clone()
    }
    .fit(&x, &y)?;
    assert_eq!(fit.intercept_vec(), serial.intercept_vec());
    assert_eq!((fit.alpha, fit.l1_ratio), (serial.alpha, serial.l1_ratio));
    assert!(fit.coefs_paths.is_none());
    assert!((fit.alpha - 7.).abs() < 1e-12 && fit.l1_ratio == 1.);
    // Training class counts are (5,3), (5,3), (6,2). Average the three
    // fitted log odds, which differ from the log odds of all 12 rows.
    let expected = (2. * (3_f64 / 5.).ln() + (2_f64 / 6.).ln()) / 3.;
    assert!((fit.intercept_vec()[0] - expected).abs() < 1e-7);
    assert_eq!(fit.model.n_iter(), 0);
    assert!(
        LogisticRegressionCV {
            l1_ratios: vec![1.1],
            ..cfg
        }
        .fit(&x, &y)
        .is_err()
    );
    Ok(())
}
