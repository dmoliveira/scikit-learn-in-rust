use sklearn_rust::{
    Matrix, Result, Vector, array,
    csr::Features,
    linear_model::{
        LogisticRegression, Ridge, SGDClassifier, SGDRegressor, SgdLoss, SgdOptions, SgdPenalty,
        SgdRate, SolverStop,
    },
};

fn near(actual: f64, expected: f64, tolerance: f64) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "{actual:e} vs {expected:e} (tolerance {tolerance:e})"
    );
}

#[test]
fn ridge_centers_duplicate_and_constant_columns_before_solving() -> Result<()> {
    let offset = 1e15 + 1.;
    let t = Vector::from_shape_fn(256, |i| if i % 2 == 0 { -2. } else { 2. });
    let x = Matrix::from_shape_fn(
        (t.len(), 3),
        |(i, j)| {
            if j == 2 { offset } else { offset + t[i] }
        },
    );
    let y = 5. + 3. * &t;
    // By symmetry each active slope is 3 * ||t||² / (2 * ||t||² + alpha).
    let fit = Ridge::new(1024.).fit(&x, &y)?;
    for (&b, expected) in fit.coef.iter().zip([1., 1., 0.]) {
        near(b, expected, 1e-12);
    }
    for (&prediction, &v) in fit.predict(&x)?.iter().zip(&t) {
        near(prediction, 5. + 2. * v, 0.25);
    }
    Ok(())
}

#[test]
fn sparse_ridge_reports_augmented_residuals_per_target() -> Result<()> {
    let x = array![[1., 0.], [0., 2.]];
    let csr = Features::from(&x).to_csr()?;
    let y = array![[2., 0., 2.], [5., 0., 0.]];
    let weights = array![4., 4.];
    // Dividing through by max(weight) leaves damping 1, hence the
    // normal equations for the first target are diag(2,5) b = (2,10).
    let solve =
        |limit| Ridge::new(4.).solve_lsqr(&csr, y.view(), Some(&weights), false, 1e-12, limit);
    assert!(solve(0).is_err());
    for limit in [1, 2] {
        let (fit, reports) = solve(limit)?;
        assert_eq!(reports.len(), 3);
        let report = reports[0];
        assert_eq!(report.n_iter, limit);
        let b = fit.coef.row(0);
        let r = &y.column(0) - &x.dot(&b);
        let g = x.t().dot(&r) - b;
        near(report.residual_norm, (r.dot(&r) + b.dot(&b)).sqrt(), 1e-12);
        near(report.normal_residual_norm, g.dot(&g).sqrt(), 1e-12);
        if limit == 1 {
            assert_eq!(report.stop_reason, SolverStop::IterationLimit);
            assert!(report.normal_residual_norm > 1.);
        } else {
            assert_eq!(report.stop_reason, SolverStop::Converged);
            near(b[0], 1., 1e-12);
            near(b[1], 2., 1e-12);
        }
        assert_eq!(reports[1].stop_reason, SolverStop::Converged);
        assert_eq!(reports[1].n_iter, 0);
        assert_eq!(reports[2].stop_reason, SolverStop::Converged);
        assert_eq!(reports[2].n_iter, 1);
    }
    Ok(())
}

#[test]
fn lsqr_does_not_mistake_underflow_for_a_zero_target() -> Result<()> {
    let csr = Features::from(&array![[1.]]).to_csr()?;
    for scale in [1e-200, 1e200] {
        // The norm is representable even when its square is not.
        let y = array![[scale]];
        let (fit, reports) = Ridge::new(1.).solve_lsqr(&csr, y.view(), None, false, 1e-12, 1)?;
        assert_eq!(reports[0].stop_reason, SolverStop::Converged);
        assert_eq!(reports[0].n_iter, 1);
        near(fit.coef[[0, 0]] / scale, 0.5, 1e-14);
        near(reports[0].residual_norm / scale, 1. / 2_f64.sqrt(), 1e-14);
    }
    Ok(())
}

#[test]
fn binary_logistic_distinguishes_stationarity_budget_and_stalled_search() -> Result<()> {
    let x = array![[-1., -1., 3.], [1., 1., 3.]];
    let labels = array![0, 1];
    // Symmetry reduces stationarity to alpha*b = 2/(1+exp(2b)).
    let cfg = LogisticRegression::new()
        .with_alpha(1. / 3_f64.ln())
        .with_tol(1e-10);
    let short = cfg.with_max_iter(1).fit(&x, &labels)?;
    assert_eq!(short.stop_reason(), SolverStop::IterationLimit);
    assert_eq!(short.n_iter(), 1);
    assert!(!short.converged);
    let b = short.weight_matrix()[[0, 0]];
    near(
        short.gradient_norm,
        (cfg.alpha * b / 2. - 1. / (1. + (2. * b).exp())).abs(),
        1e-14,
    );
    let fit = cfg.fit(&x, &labels)?;
    assert_eq!(fit.stop_reason(), SolverStop::Converged);
    assert!(fit.converged && fit.gradient_norm <= cfg.tol);
    near(fit.predict_proba(&x)?[[1, 1]], 0.75, 1e-10);

    // Even the smallest backtracking trial overshoots the optimum logit ln(2).
    let stalled = cfg.with_fit_intercept(false).fit_with_sample_weight(
        &array![[1e20], [1e20]],
        &labels,
        &array![1., 2.],
    )?;
    assert_eq!(stalled.stop_reason(), SolverStop::Stalled);
    assert!(!stalled.converged && stalled.n_iter() == 0);
    near(stalled.loss, 2_f64.ln(), 1e-15);
    Ok(())
}

#[test]
fn multinomial_loss_and_gradient_keep_the_winning_class_tail() -> Result<()> {
    // For three scaled basis rows the normalized first descent direction has
    // diagonal 2/(3√2), off-diagonal -1/(3√2). Thus each winning gap is 40.
    let scale = 40. * 2_f64.sqrt();
    let x = Matrix::eye(3) * scale;
    let fit = LogisticRegression::new()
        .with_fit_intercept(false)
        .with_alpha(0.)
        .with_max_iter(1)
        .with_tol(1e-16)
        .fit(&x, &array![0, 1, 2])?;
    let tail = 2. * (-40_f64).exp();
    assert_eq!(fit.stop_reason(), SolverStop::IterationLimit);
    near(fit.loss, tail.ln_1p(), 1e-30);
    near(fit.gradient_norm, scale * tail / (3. * (1. + tail)), 1e-29);
    near(fit.predict_log_proba(&x)?[[0, 0]], -tail.ln_1p(), 1e-30);
    near(fit.predict_log_proba(&(&x * 25.))?[[0, 1]], -1000., 1e-11);
    Ok(())
}

#[test]
fn repeated_sgd_row_has_geometric_error_and_unambiguous_last_epoch() -> Result<()> {
    let x = array![[1., 1., 0.]];
    let y = array![3.];
    let weights = array![1.5];
    let mut cfg = SGDRegressor {
        options: SgdOptions {
            fit_intercept: false,
            learning_rate: SgdRate::Constant(0.125),
            alpha: 1.,
            max_iter: 2,
            n_iter_no_change: 1,
            ..Default::default()
        },
        ..Default::default()
    };
    // Effective curvature is 1 + 1.5*||x||² = 4. The prediction error
    // relative to the penalized optimum 9/4 halves on every visit.
    for (tol, reason) in [
        (Some(1e-8), SolverStop::IterationLimit),
        (Some(10.), SolverStop::Converged),
        (None, SolverStop::FixedEpochs),
    ] {
        cfg.options.tol = tol;
        let fit = cfg.fit_with_sample_weight(&x, &y, &weights)?;
        assert_eq!(fit.n_iter(), 2);
        assert_eq!(fit.stop_reason(), reason);
        near(fit.predict(&x)?[0], 2.25 * (1. - 0.5_f64.powi(2)), 1e-14);
    }
    let mut online = cfg.partial_fit(&x, &y, Some(&weights))?;
    online.partial_fit(&x, &y, Some(&weights))?;
    assert_eq!(online.stop_reason(), SolverStop::PartialFit);
    assert_eq!(online.samples_seen(), 2);
    near(online.predict(&x)?[0], 2.25 * 0.75, 1e-14);
    Ok(())
}

#[test]
fn sgd_classification_requires_every_binary_fit_to_stop() -> Result<()> {
    let x = array![[1.], [1.], [0.]];
    let cfg = SGDClassifier {
        loss: SgdLoss::SquaredError,
        options: SgdOptions {
            learning_rate: SgdRate::Constant(0.25),
            penalty: SgdPenalty::None,
            fit_intercept: false,
            shuffle: false,
            max_iter: 2,
            tol: Some(0.01),
            n_iter_no_change: 1,
            ..Default::default()
        },
        ..Default::default()
    };
    // The first class has conflicting targets on duplicate rows; the last
    // class still improves on those rows, where both targets are negative.
    assert_eq!(
        cfg.fit(&x, &array![1, 0, 0])?.stop_reason(),
        SolverStop::Converged
    );
    assert_eq!(
        cfg.fit(&x, &array![0, 1, 2])?.stop_reason(),
        SolverStop::IterationLimit
    );
    Ok(())
}

#[test]
fn sgd_log_loss_retains_both_binary_tails() -> Result<()> {
    let fit = SGDClassifier {
        loss: SgdLoss::LogLoss,
        options: SgdOptions {
            fit_intercept: false,
            shuffle: false,
            learning_rate: SgdRate::Constant(2.),
            penalty: SgdPenalty::None,
            max_iter: 1,
            ..Default::default()
        },
        ..Default::default()
    }
    .fit(&array![[0.], [1.]], &array![0, 1])?;
    // A single nonzero update from p = 1/2 sets the slope to exactly one.
    let probabilities = fit.predict_proba(&array![[40.], [-710.]])?;
    for (p, gap) in [
        (probabilities[[0, 0]], 40_f64),
        (probabilities[[1, 1]], 710.),
    ] {
        near(p / (-gap).exp(), 1., 1e-14);
    }
    Ok(())
}

#[test]
fn opposite_sgd_weights_do_not_undo_an_update() -> Result<()> {
    let x = array![[1.], [1.]];
    let sparse = Features::from(&x).to_csr()?;
    let model = SGDRegressor {
        options: SgdOptions {
            penalty: SgdPenalty::None,
            learning_rate: SgdRate::Constant(0.5),
            fit_intercept: false,
            shuffle: false,
            ..Default::default()
        },
        ..Default::default()
    };
    for design in [Features::from(&x), Features::from(&sparse)] {
        let target = array![1., 1.];
        let weights = array![1., -1.];
        let mut fit = model.partial_fit(design, &target, Some(&weights))?;
        // The second residual is 1/2, so the negative step removes only 1/4.
        assert_eq!(fit.coef[0], 0.25);
        fit.partial_fit(design, &target, Some(&weights))?;
        assert_eq!(fit.coef[0], 7. / 16.);
        assert_eq!(fit.samples_seen(), 4);
        let before = fit.coef.clone();
        assert!(
            fit.partial_fit(design, &target, Some(&array![1., -f64::MAX]))
                .is_err()
        );
        assert_eq!(fit.samples_seen(), 4);
        assert_eq!(fit.coef, before);
    }
    Ok(())
}

#[test]
fn invalid_weights_and_zero_budgets_are_errors() {
    let x = array![[-1.], [1.]];
    let y = array![-1., 1.];
    let labels = array![0, 1];
    let signed = array![-1., 2.];
    assert!(
        Ridge::new(1.)
            .fit_with_sample_weight(&x, &y, &signed)
            .is_err()
    );
    assert!(
        LogisticRegression::new()
            .fit_with_sample_weight(&x, &labels, &signed)
            .is_err()
    );
    for w in [
        array![1.],
        array![0., 0.],
        array![f64::NAN, 1.],
        array![1., f64::INFINITY],
    ] {
        assert!(Ridge::new(1.).fit_with_sample_weight(&x, &y, &w).is_err());
        assert!(
            LogisticRegression::new()
                .fit_with_sample_weight(&x, &labels, &w)
                .is_err()
        );
        assert!(
            SGDRegressor::default()
                .fit_with_sample_weight(&x, &y, &w)
                .is_err()
        );
        assert!(
            SGDClassifier::default()
                .fit_with_sample_weight(&x, &labels, &w)
                .is_err()
        );
    }
    assert!(
        LogisticRegression::new()
            .with_max_iter(0)
            .fit(&x, &labels)
            .is_err()
    );
    let mut sgd = SGDRegressor::default();
    sgd.options.max_iter = 0;
    assert!(sgd.fit(&x, &y).is_err());
}
