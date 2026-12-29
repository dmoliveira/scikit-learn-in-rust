use sklearn_rust::{
    Axis, Labels, Matrix, Result, Vector, array,
    csr::Features,
    linear_model::{
        LogisticModel,
        LogisticPreconditioner::{CenteredDiagonal, Identity},
        LogisticRegression, SolverStop,
    },
};

// Independent evaluation in the supplied coordinates, including the bias.
fn check_objective(model: &LogisticModel, x: &Matrix, y: &Labels, weights: &Vector, alpha: f64) {
    let beta = model.weight_matrix().row(0);
    let bias = model.intercept_vec()[0];
    let mut loss = 0.5 * alpha * beta.dot(&beta);
    let mut grad = beta.mapv(|v| alpha * v);
    let mut intercept = 0.;
    for (i, row) in x.rows().into_iter().enumerate() {
        if weights[i] == 0. {
            continue;
        }
        let z = row.dot(&beta) + bias;
        let target = f64::from(y[i] == 41);
        let residual = weights[i] * ((1. + (-z).exp()).recip() - target);
        loss += weights[i] * (z.exp().ln_1p() - target * z);
        intercept += residual;
        grad.scaled_add(residual, &row);
    }
    let norm = grad.iter().fold(intercept.abs(), |v, g| v.max(g.abs())) / weights.sum();
    assert!((model.loss - loss / weights.sum()).abs() < 2e-13);
    assert!((model.gradient_norm - norm).abs() < 2e-13);
}

fn largest(a: &Matrix, b: &Matrix) -> f64 {
    assert_eq!(a.dim(), b.dim());
    (a - b).mapv(f64::abs).fold(0., |a, &b| a.max(b))
}

#[test]
fn a_small_scaled_gradient_does_not_signal_convergence() -> Result<()> {
    let x = array![[1000.], [-1000.], [1000.], [-1000.]];
    let y = array![41, 7, 41, 7];
    let csr = Features::from(&x).to_csr()?;
    let cfg = LogisticRegression::new().with_max_iter(1).with_tol(0.5);
    let fit = cfg.fit_with_preconditioner(&csr, &y, None, 0., None, CenteredDiagonal)?;
    let d_squared: f64 = 2. / 1_000_001.;
    // The first direction is -D² g. The line search accepts the unit step.
    assert_eq!(fit.evaluations, 2);
    assert_eq!(fit.model.weight_matrix()[[0, 0]], 500. * d_squared);
    assert!(fit.model.gradient_norm * d_squared.sqrt() < cfg.tol);
    assert!(fit.model.gradient_norm > 200.);
    assert!(!fit.model.converged);
    assert_eq!(fit.model.stop_reason(), SolverStop::IterationLimit);
    check_objective(&fit.model, &x, &y, &Vector::ones(4), cfg.alpha);
    Ok(())
}

#[test]
fn unrepresentable_scatter_falls_back_at_a_stationary_start() -> Result<()> {
    let x = array![[1e200], [-1e200], [1e200], [-1e200]];
    let csr = Features::from(&x).to_csr()?;
    let fit = LogisticRegression::new().fit_with_preconditioner(
        &csr,
        &array![0, 0, 1, 1],
        None,
        0.,
        None,
        CenteredDiagonal,
    )?;
    assert_eq!(fit.preconditioner, Identity);
    assert_eq!((fit.evaluations, fit.model.gradient_norm), (1, 0.));
    assert_eq!(fit.model.stop_reason(), SolverStop::Converged);
    Ok(())
}

#[test]
fn original_gradient_controls_stopping_with_weighted_rare_and_constant_columns() -> Result<()> {
    let n = 128;
    let mut x = Matrix::from_shape_fn((n, 8), |(i, j)| match j {
        0 => 1.,
        1 => 0.,
        2 => f64::from(i == 1),
        3 => f64::from(i != 2),
        4 => ((i * 3) % 11) as f64 / 2. - 2.,
        _ => f64::from((i + j) % 3 == 0),
    });
    x.row_mut(0).fill(f64::MAX);
    let y = Labels::from_shape_fn(n, |i| if (i * 17 + 9) % 31 < 13 { 7 } else { 41 });
    let w = Vector::from_shape_fn(n, |i| (i % 7) as f64 / 3.);
    let cfg = LogisticRegression::new()
        .with_max_iter(800)
        .with_alpha(0.7)
        .with_tol(1e-10);
    let reference = cfg.fit_with_sample_weight(&x, &y, &w)?;
    assert!(reference.converged);
    let query = x.slice(ndarray::s![1.., ..]).to_owned();
    for order in [(0..n).collect::<Vec<_>>(), (0..n).rev().collect()] {
        let rows = x.select(Axis(0), &order);
        let csr = Features::from(&rows).to_csr()?;
        let labels = y.select(Axis(0), &order);
        let weights = w.select(Axis(0), &order);
        let fit =
            cfg.fit_with_preconditioner(&csr, &labels, Some(&weights), 0., None, CenteredDiagonal)?;
        assert_eq!(fit.preconditioner, CenteredDiagonal);
        assert!(fit.evaluations > fit.model.n_iter);
        let model = fit.model;
        assert_eq!(model.stop_reason(), SolverStop::Converged);
        assert!(model.gradient_norm <= cfg.tol);
        check_objective(&model, &rows, &labels, &weights, cfg.alpha);
        assert!((reference.loss - model.loss).abs() < 1e-11);
        assert!(largest(reference.weight_matrix(), model.weight_matrix()) < 1e-6);
        assert!((model.intercept_vec()[0] - reference.intercept_vec()[0]).abs() < 1e-6);
        assert_eq!(model.weight_matrix()[[0, 1]], 0.);
        let p = model.predict_proba(&query)?;
        assert!(largest(&reference.predict_proba(&query)?, &p) < 1e-7);
        let batch = Features::from(&query).to_csr()?;
        assert_eq!(model.predict_proba(&batch)?, p);
        for (i, chunk) in query.axis_chunks_iter(Axis(0), 13).enumerate() {
            assert_eq!(
                model.predict_proba(&chunk.to_owned())?,
                p.slice(ndarray::s![13 * i..13 * i + chunk.nrows(), ..])
            );
        }
        let start = Some((model.weight_matrix(), model.intercept_vec()));
        let warm = cfg.fit_with_preconditioner(
            &csr,
            &labels,
            Some(&weights),
            0.,
            start,
            CenteredDiagonal,
        )?;
        assert_eq!((warm.model.n_iter, warm.evaluations), (0, 1));
        assert_eq!(warm.model.loss, model.loss);
        assert_eq!(warm.model.gradient_norm, model.gradient_norm);
        assert_eq!(warm.model.weight_matrix(), model.weight_matrix());
        let short = cfg.with_max_iter(1).fit_with_preconditioner(
            &csr,
            &labels,
            Some(&weights),
            0.,
            None,
            CenteredDiagonal,
        )?;
        assert_eq!(short.model.stop_reason(), SolverStop::IterationLimit);
        check_objective(&short.model, &rows, &labels, &weights, cfg.alpha);
        #[cfg(feature = "serde")]
        {
            let json = serde_json::to_string(&model).unwrap();
            let restored: LogisticModel = serde_json::from_str(&json).unwrap();
            assert_eq!(restored.weight_matrix(), model.weight_matrix());
            assert_eq!(restored.intercept_vec(), model.intercept_vec());
            assert_eq!(restored.predict_proba(&query)?, p);
        }
    }
    Ok(())
}

#[test]
fn fallback_matches_fit_from_and_invalid_inputs_still_fail() -> Result<()> {
    let x = array![
        [1., 0.],
        [0., -1.],
        [0., 0.],
        [0., 3.],
        [2., 1.],
        [-1., -2.]
    ];
    let csr = Features::from(&x).to_csr()?;
    let y = array![7, 7, 41, 41, 7, 41];
    let multi = array![7, 8, 41, 41, 7, 8];
    let cfg = LogisticRegression::new().with_tol(1e-8).with_max_iter(200);
    let sparse = Features::from(&csr);
    for (spec, features, labels, ratio, request) in [
        (cfg, sparse, &y, 0., Identity),
        (cfg, Features::from(&x), &y, 0., CenteredDiagonal),
        (cfg, sparse, &multi, 0., CenteredDiagonal),
        (
            cfg.with_fit_intercept(false),
            sparse,
            &y,
            0.,
            CenteredDiagonal,
        ),
        (cfg.with_alpha(0.), sparse, &y, 0., CenteredDiagonal),
        (cfg, sparse, &y, 0.2, CenteredDiagonal),
        (cfg, sparse, &y, 1., CenteredDiagonal),
    ] {
        let plain = spec.fit_from(features, labels, None, ratio, None)?;
        let checked = spec.fit_with_preconditioner(features, labels, None, ratio, None, request)?;
        assert_eq!(checked.preconditioner, Identity);
        assert_eq!(checked.model.weight_matrix(), plain.weight_matrix());
        assert_eq!(checked.model.intercept_vec(), plain.intercept_vec());
        assert_eq!(checked.model.loss, plain.loss);
        assert_eq!(checked.model.gradient_norm, plain.gradient_norm);
        assert_eq!(checked.model.stop_reason(), plain.stop_reason());
        assert_eq!(checked.model.n_iter, plain.n_iter);
    }
    for w in [
        array![1.],
        Vector::zeros(6),
        Vector::from_elem(6, -1.),
        Vector::from_elem(6, f64::NAN),
    ] {
        assert!(
            cfg.fit_with_preconditioner(&csr, &y, Some(&w), 0., None, CenteredDiagonal)
                .is_err()
        );
    }
    assert!(
        cfg.fit_with_preconditioner(&csr, &y, None, 1.1, None, CenteredDiagonal)
            .is_err()
    );
    assert!(
        cfg.fit_with_preconditioner(
            &csr,
            &y,
            None,
            0.,
            Some((&x, &array![1.])),
            CenteredDiagonal
        )
        .is_err()
    );
    Ok(())
}

#[test]
fn balanced_fit_uses_effective_weights_for_centering() -> Result<()> {
    let x = array![[2., 0.], [0., 1.], [0., 1.], [1., 0.], [1., 1.], [0., 0.]];
    let csr = Features::from(&x).to_csr()?;
    let y = array![7, 41, 7, 7, 7, 41];
    let cfg = LogisticRegression {
        balanced: true,
        tol: 1e-10,
        ..Default::default()
    };
    let fit = cfg.fit_with_preconditioner(&csr, &y, None, 0., None, CenteredDiagonal)?;
    let weights = array![0.75, 1.5, 0.75, 0.75, 0.75, 1.5];
    let raw = LogisticRegression {
        balanced: false,
        ..cfg
    }
    .fit_with_preconditioner(&csr, &y, Some(&weights), 0., None, CenteredDiagonal)?;
    assert_eq!(fit.model.weight_matrix(), raw.model.weight_matrix());
    assert_eq!(fit.model.intercept_vec(), raw.model.intercept_vec());
    assert_eq!(fit.evaluations, raw.evaluations);
    check_objective(&fit.model, &x, &y, &weights, cfg.alpha);
    Ok(())
}
