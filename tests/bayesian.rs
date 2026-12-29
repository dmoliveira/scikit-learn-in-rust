use sklearn_rust::{
    Axis, Matrix, Result, Vector, array,
    linear_model::{ARDRegression, BayesianOptions, BayesianRidge, Ridge},
};

#[test]
fn permuting_rows_cannot_create_a_slope_in_a_centered_null_direction() -> Result<()> {
    // 2*x0 + x1 is one in every observation. Centering makes v a null
    // direction, so the posterior must retain its zero mean and prior variance.
    let x = array![[0., 1., -1., 1.], [0., 1., 1., 0.], [1., -1., -1., 0.]];
    let y = array![0., 1., 2.];
    for width in [3, 4] {
        let mut v = Vector::zeros(width);
        v[0] = 2.;
        v[1] = 1.;
        let mut query = Matrix::zeros((2, width));
        query.row_mut(1).assign(&v);
        let x = x.slice(ndarray::s![.., ..width]).to_owned();
        for weights in [Vector::ones(3), array![1.25, 2., 1.5]] {
            let mut first = None;
            for order in [
                [0, 1, 2],
                [0, 2, 1],
                [1, 0, 2],
                [1, 2, 0],
                [2, 0, 1],
                [2, 1, 0],
            ] {
                let fit = BayesianRidge::default().fit_with_sample_weight(
                    &x.select(Axis(0), &order),
                    &y.select(Axis(0), &order),
                    &weights.select(Axis(0), &order),
                )?;
                let contrast = v.dot(&fit.coef);
                assert!(contrast.abs() < 1e-10, "{width}, {order:?}: {contrast}");
                let means = fit.predict(&query)?;
                let expected = *first.get_or_insert(means[0]);
                assert!(means.iter().all(|m| (m - expected).abs() < 1e-10));
                let covariance = fit.covariance();
                let prior = v.dot(&covariance.dot(&v));
                assert!((prior * fit.lambda[0] - 5.).abs() < 1e-10);
                let residual = (fit.predict(&x)? - &y) * &weights;
                let normal = x.t().dot(&residual) + &fit.coef * (fit.lambda[0] / fit.alpha);
                assert!(normal.iter().all(|v| v.abs() < 1e-10));
                assert!(residual.sum().abs() < 1e-10);
            }
        }
    }
    Ok(())
}

#[test]
fn a_resolved_small_singular_value_can_still_affect_a_regularized_fit() -> Result<()> {
    let cfg = BayesianRidge {
        options: BayesianOptions {
            fit_intercept: false,
            max_iter: 1,
            ..Default::default()
        },
        alpha_init: Some(1.),
        lambda_init: Some(1e-32),
    };
    let b = 1e-16;
    let x = array![[1., 0.], [0., b]];
    let fit = cfg.fit(&x, &array![0., 1.])?;
    let expected = b * b / (b * b + fit.lambda[0] / fit.alpha);
    assert!(expected > 0.01);
    assert!((fit.predict(&x)?[1] - expected).abs() < 1e-12);
    Ok(())
}

#[test]
fn zero_weight_rows_are_validated_then_excluded_before_taking_moments() -> Result<()> {
    let cfg = BayesianRidge {
        options: BayesianOptions {
            compute_score: true,
            ..Default::default()
        },
        ..Default::default()
    };
    let reference = cfg.fit(&array![[0.], [1.]], &array![1., 2.])?;
    let query = array![[0.], [0.5], [1.]];
    for order in [[0, 1, 2], [2, 0, 1], [0, 2, 1]] {
        let x = array![[0.], [1.], [-f64::MAX]].select(ndarray::Axis(0), &order);
        let weights = array![1., 1., 0.].select(ndarray::Axis(0), &order);
        for ignored in [10., 1e158, -f64::MAX] {
            let y = array![1., 2., ignored].select(ndarray::Axis(0), &order);
            let fit = cfg.fit_with_sample_weight(&x, &y, &weights)?;
            assert_eq!(fit.alpha, reference.alpha);
            assert_eq!(fit.lambda, reference.lambda);
            assert_eq!(fit.coef, reference.coef);
            assert_eq!(fit.scores, reference.scores);
            assert_eq!(
                fit.predict_with_std(&query)?,
                reference.predict_with_std(&query)?
            );
            assert_eq!(fit.predict_one(&[0.5])?, 1.5);
        }
        let y = array![1., 2., f64::NAN].select(ndarray::Axis(0), &order);
        assert!(cfg.fit_with_sample_weight(&x, &y, &weights).is_err());
        assert!(
            cfg.fit_with_sample_weight(&x, &Vector::ones(3), &Vector::zeros(3))
                .is_err()
        );
    }
    Ok(())
}

#[test]
fn appending_unused_columns_preserves_variance_in_observed_directions() -> Result<()> {
    let cfg = BayesianRidge {
        options: BayesianOptions {
            fit_intercept: false,
            ..Default::default()
        },
        alpha_init: Some(1.),
        lambda_init: Some(1.),
    };
    let near = |actual: f64, expected: f64| {
        assert!(
            (actual / expected - 1.).abs() < 1e-12,
            "{actual:e} vs {expected:e}"
        );
    };
    for b in [2., 2f64.powi(32)] {
        for p in [2, 3, 9] {
            let x = Matrix::from_shape_fn((2, p), |(i, j)| if i == j { b } else { 0. });
            let fit = cfg.fit(&x, &array![b, b])?;
            let var = (fit.lambda[0] + fit.alpha * b * b).recip();
            let cov = fit.covariance();
            let (_, std) = fit.predict_with_std(&x)?;
            for i in 0..2 {
                near(cov[[i, i]], var);
                near(std[i], (fit.alpha.recip() + b * b * var).sqrt());
            }
            assert_eq!(cov[[0, 1]], 0.);
            if p > 2 {
                let mut q = Matrix::zeros((2, p));
                q[[0, 2]] = 1.;
                q[[1, 0]] = b;
                q[[1, 2]] = -2.;
                let (_, sd) = fit.predict_with_std(&q)?;
                near(cov[[2, 2]], fit.lambda[0].recip());
                near(sd[0].powi(2), fit.alpha.recip() + fit.lambda[0].recip());
                near(
                    sd[1].powi(2),
                    fit.alpha.recip() + b * b * var + 4. / fit.lambda[0],
                );
            }
        }
    }
    Ok(())
}

#[test]
fn weighted_evidence_matches_repeated_rows_and_an_equivalent_ridge() -> Result<()> {
    let x = array![[0., 2.], [2., 1.], [1., 3.], [3., 0.], [400., 900.]];
    let y = array![1., 3., 2., 4.2, -400.];
    let w = array![1., 2., 3., 1., 0.];
    let cfg = BayesianRidge {
        options: BayesianOptions {
            compute_score: true,
            ..Default::default()
        },
        ..Default::default()
    };
    let fit = cfg.fit_with_sample_weight(&x, &y, &w)?;
    let duplicated = array![
        [0., 2.],
        [2., 1.],
        [2., 1.],
        [1., 3.],
        [1., 3.],
        [1., 3.],
        [3., 0.]
    ];
    let ys = array![1., 3., 3., 2., 2., 2., 4.2];
    let ordinary = cfg.fit(&duplicated, &ys)?;
    let ridge = Ridge::new(fit.lambda[0] / fit.alpha).fit(&duplicated, &ys)?;
    assert_eq!(fit.n_iter + 1, fit.scores.len());
    assert!((ordinary.alpha - fit.alpha).abs() < 1e-8);
    assert!((&ridge.coef - &fit.coef).iter().all(|v| v.abs() < 1e-10));
    let mean = fit.x_offset().clone().insert_axis(sklearn_rust::Axis(0));
    let (_, std) = fit.predict_with_std(&mean)?;
    assert!((std[0].powi(2) * fit.alpha - 1.).abs() < 1e-12);
    assert!(
        cfg.fit_with_sample_weight(&x, &y, &Vector::zeros(5))
            .is_err()
    );
    Ok(())
}

#[test]
fn posterior_inverts_precision_including_wide_null_space() -> Result<()> {
    for (n, p) in [(5, 12), (24, 6)] {
        let x = Matrix::from_shape_fn((n, p), |(i, j)| ((i * 7 + i * j + 3 * j) as f64).cos());
        let y = Vector::from_shape_fn(n, |i| (i as f64).sin());
        let options = BayesianOptions {
            max_iter: 3,
            tol: 0.,
            fit_intercept: false,
            ..Default::default()
        };
        let bayes = BayesianRidge {
            options,
            ..Default::default()
        }
        .fit(&x, &y)?;
        let ard = ARDRegression {
            options,
            threshold_lambda: 1e12,
        }
        .fit(&x, &y)?;
        for fit in [bayes, ard] {
            let mut precision = x.t().dot(&x) * fit.alpha;
            for j in 0..p {
                precision[[j, j]] += fit.lambda[j % fit.lambda.len()];
            }
            let cov = fit.covariance();
            let error = precision.dot(&cov) - Matrix::eye(p);
            assert!(error.iter().all(|v| v.abs() < 1e-8));
            let (_, std) = fit.predict_with_std(&x)?;
            for (i, q) in x.rows().into_iter().enumerate() {
                let expected = q.dot(&cov.dot(&q)) + fit.alpha.recip();
                assert!((expected - std[i].powi(2)).abs() < 1e-10);
            }
        }
    }
    Ok(())
}

#[test]
fn ard_can_drop_every_feature_and_keep_the_intercept() -> Result<()> {
    let x = array![[1., 1.], [2., 0.], [3., 1.], [4., 0.]];
    let fit = ARDRegression {
        threshold_lambda: 0.1,
        ..Default::default()
    }
    .fit(&x, &array![0., 1., 1., 0.])?;
    assert!(fit.active_features().is_empty());
    assert_eq!(fit.covariance().dim(), (0, 0));
    let (pred, std) = fit.predict_with_std(&x)?;
    assert_eq!(pred, Vector::from_elem(4, 0.5));
    assert_eq!(std, Vector::from_elem(4, fit.alpha.recip().sqrt()));
    Ok(())
}

#[test]
fn constant_targets_allow_collinear_and_singleton_designs() -> Result<()> {
    for x in [
        array![[-1., -1.], [1., 1.], [-1., -1.], [1., 1.]],
        array![[2., 2.], [6., 6.], [8., 8.]],
        array![[9., -3., 0.]],
        array![[1.], [2.]],
    ] {
        let y = Vector::from_elem(x.nrows(), 8.);
        for fit in [
            BayesianRidge::default().fit(&x, &y)?,
            ARDRegression::default().fit(&x, &y)?,
        ] {
            let (mean, std) = fit.predict_with_std(&x)?;
            assert_eq!(mean, y);
            assert!(std.iter().all(|&s| s.is_finite() && s > 0.));
        }
    }
    Ok(())
}

#[test]
fn wide_fit_preserves_uncertainty_without_constructing_a_full_covariance() -> Result<()> {
    let mut x = Matrix::zeros((4, 20_000));
    x.column_mut(0).assign(&array![-1., 0., 2., 3.]);
    let fit = BayesianRidge::default().fit(&x, &array![-1., 0.2, 1.7, 3.])?;
    let mut q = Matrix::zeros((1, x.ncols()));
    q[[0, 0]] = fit.x_offset()[0];
    q[[0, 19_999]] = 2.;
    let (_, std) = fit.predict_with_std(&q)?;
    assert!((std[0].powi(2) - fit.alpha.recip() - 4. / fit.lambda[0]).abs() < 1e-10);
    Ok(())
}
