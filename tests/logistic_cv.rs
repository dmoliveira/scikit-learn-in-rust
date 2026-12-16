use sklearn_rust::{
    Axis, Labels, Matrix, Result, Vector, array,
    csr::Features,
    linear_model::{LogisticRegression, LogisticRegressionCV, LogisticScore},
    model_selection::Split,
};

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

#[test]
fn a_tie_across_both_axes_prefers_the_first_penalty_even_if_seen_later() -> Result<()> {
    let x = array![[-1.], [1.], [0.5]];
    let y = array![0, 1, 1];
    let split = Split {
        train: vec![0, 1],
        test: vec![2],
    };
    for refit in [false, true] {
        let cfg = LogisticRegressionCV {
            alphas: vec![2., 0.5],
            l1_ratios: vec![1., 0.],
            fit_intercept: false,
            refit,
            store_paths: true,
            ..Default::default()
        };
        let fit = cfg.fit_with_splits(&x, &y, std::slice::from_ref(&split), None)?;
        // At the larger penalty L1 sets the slope to zero. The two
        // off-diagonal choices tie, so a row-major argmax would be wrong.
        assert_eq!(fit.scores, array![[[0., 1.], [1., 1.]]]);
        assert_eq!((fit.alpha, fit.l1_ratio), (2., 0.));
        if !refit {
            let winner = fit.coefs_paths.as_ref().unwrap()[[0, 1, 0, 0, 0]];
            assert_eq!(fit.weight_matrix()[[0, 0]], winner);
        }
    }
    Ok(())
}

#[test]
fn unrepresentable_log_loss_totals_do_not_turn_distinct_penalties_into_a_tie() -> Result<()> {
    let x = array![[-1.], [1.], [8e307]];
    let y = array![0, 1, 0];
    // The held-out observation has tiny mass in the full-data refit.
    let weight = array![1., 1., 1e-308];
    let split = Split {
        train: vec![0, 1],
        test: vec![2],
    };
    for store_paths in [false, true] {
        let cfg = LogisticRegressionCV {
            alphas: vec![0.8, 1.],
            scoring: LogisticScore::NegLogLoss,
            fit_intercept: false,
            store_paths,
            ..Default::default()
        };
        let fit = cfg.fit_with_splits(&x, &y, &vec![split.clone(); 5], Some(&weight))?;
        for row in fit.scores.outer_iter() {
            assert!(row[[0, 0]].is_finite() && row[[0, 0]] < row[[0, 1]]);
            assert!(row[[0, 1]] < -f64::MAX / 5.);
        }
        assert_eq!(fit.alpha, 1.);
    }
    Ok(())
}

#[test]
fn identical_fold_winners_keep_extreme_penalties_and_valid_ratios() -> Result<()> {
    let x = Matrix::zeros((3, 1));
    let y = array![0, 1, 1];
    let split = Split {
        train: vec![0, 1],
        test: vec![2],
    };
    let folds = vec![split; 11];
    for alpha in [f64::from_bits(1), 1., f64::MAX] {
        let cfg = LogisticRegressionCV {
            alphas: vec![alpha],
            l1_ratios: vec![1.],
            refit: false,
            ..Default::default()
        };
        for count in [3, 9, 11] {
            let fit = cfg.fit_with_splits(&x, &y, &folds[..count], None)?;
            assert_eq!((fit.alpha, fit.l1_ratio), (alpha, 1.));
        }
    }
    Ok(())
}
