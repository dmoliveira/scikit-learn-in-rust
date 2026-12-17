use sklearn_rust::{
    Matrix, Result, Vector, array,
    csr::Features,
    linear_model::{
        ElasticNet, GammaRegressor, GlmOptions, Link, PoissonRegressor, Ridge, TweedieRegressor,
    },
    metrics::native::{
        d2_tweedie_score, mean_gamma_deviance, mean_poisson_deviance, mean_tweedie_deviance,
        mean_tweedie_deviance_with_sample_weight, r2_score,
    },
};

#[test]
fn weighted_group_rates_and_scale_invariance() -> Result<()> {
    // A saturated two-group model has fitted means equal to the respective
    // weighted group means for every power. Ignore the zero-exposure row.
    let x = array![[0.], [0.], [1.], [1.], [2.]];
    let y = array![1., 3., 2., 6., 500.];
    let w = array![1., 3., 1., 1., 0.];
    let sparse = Features::from(&x).to_csr()?;
    for power in [0., 1., 1.5, 2., 3.] {
        let model = TweedieRegressor {
            power,
            options: GlmOptions {
                alpha: 0.,
                tol: 1e-9,
                ..Default::default()
            },
            ..Default::default()
        };
        let fit = model.fit_with_sample_weight(&sparse, &y, &w)?;
        let z = fit.predict(&array![[0.], [1.]])?;
        assert!(
            (z[0] - 2.5).abs() < 2e-6 && (z[1] - 4.).abs() < 2e-6,
            "{fit:?}"
        );
        let scaled = model.fit_with_sample_weight(&x, &y, &(&w * 16.))?;
        assert_eq!(fit.coef, scaled.coef);
        assert_eq!(fit.intercept, scaled.intercept);
        let reversed = model.fit_with_sample_weight(&sparse, &y, &(-&w))?;
        assert_eq!(fit.coef, reversed.coef);
        assert_eq!(fit.intercept, reversed.intercept);
        assert_eq!(fit.loss, reversed.loss);
        let score = fit.score_with_sample_weight(&x, &y, &w)?;
        assert!(score > 0.);
        assert_eq!(
            score,
            reversed.score_with_sample_weight(&sparse, &y, &(-&w))?
        );
        let resumed = model.fit_from(&x, &y, Some(&w), Some(&fit))?;
        assert!(resumed.loss <= fit.loss + 1e-12);
    }
    Ok(())
}

#[test]
fn deviance_checks_original_weight_signs_before_division() -> Result<()> {
    let y = array![1., 2., 3.];
    let prediction = array![1., 1., 1.];
    let loss = |w: &Vector| mean_tweedie_deviance_with_sample_weight(&y, &prediction, 0., w);
    let tiny = f64::from_bits(1);
    let w = array![-0., -tiny, -2. * tiny];
    assert_eq!(loss(&w)?, 3.);
    assert_eq!(loss(&(-&w))?, 3.);
    for invalid in [
        array![0., -0., 0.],
        array![f64::MAX, -tiny, 0.],
        array![-f64::MAX, 0., tiny],
        array![0., -f64::MAX, -f64::MAX],
        array![-1., 1., 0.],
        array![-1., f64::NEG_INFINITY, 0.],
    ] {
        assert!(loss(&invalid).is_err());
    }
    Ok(())
}

#[test]
fn gaussian_glms_recover_ridge_and_coordinate_descent() -> Result<()> {
    let x = Matrix::from_shape_fn((120, 8), |(i, j)| ((i * (j + 1) + j) as f64).sin());
    let y = &x.column(3) * 1.8 - &x.column(6) * 0.2 + 2.;
    let options = GlmOptions {
        alpha: 0.18,
        tol: 1e-10,
        ..Default::default()
    };
    let ridge = Ridge::new(options.alpha * x.nrows() as f64).fit(&x, &y)?;
    let glm = TweedieRegressor {
        options,
        ..Default::default()
    }
    .fit(&x, &y)?;
    assert!((&ridge.coef - &glm.coef).iter().all(|v| v.abs() < 1e-7));
    for l1_ratio in [0.25, 0.85, 1.] {
        let sparse = Features::from(&x).to_csr()?;
        let glm = TweedieRegressor {
            options: GlmOptions {
                l1_ratio,
                ..options
            },
            ..Default::default()
        }
        .fit(&sparse, &y)?;
        let cd = ElasticNet::new()
            .with_alpha(options.alpha)
            .with_l1_ratio(l1_ratio)
            .with_tol(1e-10)
            .fit(&x, &y)?;
        assert!(glm.gradient_norm < 1e-7);
        assert!((&cd.coef - &glm.coef).iter().all(|v| v.abs() < 1e-7));
        assert!((cd.intercept - glm.intercept).abs() < 1e-7);
        assert!(glm.coef.iter().filter(|&&v| v == 0.).count() >= 6);
    }
    Ok(())
}

#[test]
fn poisson_l1_satisfies_the_active_and_zero_gradient_conditions() -> Result<()> {
    let x = Matrix::from_shape_fn((90, 6), |(i, j)| ((i + 3 * j + i * j) as f64).cos());
    let y = Vector::from_shape_fn(90, |i| (1.3 * x[[i, 2]] - 0.7 * x[[i, 0]]).exp().round());
    let options = GlmOptions {
        alpha: 0.2,
        l1_ratio: 0.75,
        tol: 1e-9,
        ..Default::default()
    };
    let fit = PoissonRegressor(options).fit(&x, &y)?;
    let error = fit.predict(&x)? - &y;
    assert!(error.mean().unwrap().abs() < 1e-7);
    let grad = x.t().dot(&error) / 90. + &fit.coef * 0.05;
    assert!(fit.coef.iter().any(|&v| v == 0.));
    for (&v, &g) in fit.coef.iter().zip(&grad) {
        if v == 0. {
            assert!(g.abs() <= 0.15 + 1e-7);
        } else {
            assert!((g + 0.15 * v.signum()).abs() < 1e-7);
        }
    }
    Ok(())
}

#[test]
fn distinct_targets_do_not_cancel_in_the_square_root_deviance() -> Result<()> {
    // The two inputs have the same rounded square root. The leading
    // deviance term at one is the squared residual, up to O(epsilon^3).
    let y = array![1.];
    let mu = array![1_f64.next_up()];
    let loss = mean_tweedie_deviance(&y, &mu, 1.5)?;
    assert!((loss / f64::EPSILON.powi(2) - 1.).abs() < 1e-15);
    assert_eq!(mean_tweedie_deviance(&y, &y, 1.5)?, 0.);
    assert_eq!(mean_tweedie_deviance(&array![0.], &array![4.], 1.5)?, 8.);
    let close = array![1., 1_f64.next_up()];
    assert_eq!(d2_tweedie_score(&close, &close, 1.5)?, 1.);
    Ok(())
}

#[test]
fn large_tweedie_residuals_can_have_finite_deviance() -> Result<()> {
    // y dominates mu by hundreds of bits. The rounded results are
    // 4*y/sqrt(mu) at power 1.5 and y/mu² at power 3.
    for (power, actual, predicted, expected) in [(1.5, 1023, 400, 825), (3., 900, 300, 300)] {
        let y = array![2_f64.powi(actual)];
        let mu = array![2_f64.powi(predicted)];
        let loss = mean_tweedie_deviance(&y, &mu, power)?;
        assert!((loss / 2_f64.powi(expected) - 1.).abs() < 1e-15);
        assert!(mean_tweedie_deviance(&y, &array![f64::MIN_POSITIVE], power).is_err());
    }
    for (power, mu) in [(1.5, 16.), (3., 1.)] {
        let loss = mean_tweedie_deviance(&array![f64::MAX], &array![mu], power)?;
        assert!((loss / f64::MAX - 1.).abs() < 1e-15);
    }
    Ok(())
}

#[test]
fn deviance_limits_and_target_domains() -> Result<()> {
    let y = array![0.5, 1., 2.5, 7.];
    let mu = array![1., 1., 5., 3.5];
    assert!((d2_tweedie_score(&y, &mu, 0.)? - r2_score(&y, &mu)?).abs() < 1e-13);
    for p in [1., 2.] {
        let exact = mean_tweedie_deviance(&y, &mu, p)?;
        assert!((mean_tweedie_deviance(&y, &mu, p + 1e-10)? - exact).abs() < 1e-9);
        assert_eq!(mean_tweedie_deviance(&y, &y, p)?, 0.);
    }
    assert_eq!(mean_poisson_deviance(&array![0.], &array![3.])?, 6.);
    let tiny = mean_gamma_deviance(&array![1.], &array![1. + 1e-10])?;
    assert!((tiny / 1e-20 - 1.).abs() < 1e-5);
    assert!(mean_gamma_deviance(&array![0.], &array![1.]).is_err());
    let x = array![[1.], [2.], [3.]];
    assert!(
        GammaRegressor::default()
            .fit(&x, &array![2., 0., 1.])
            .is_err()
    );
    assert!(
        PoissonRegressor::default()
            .fit(&x, &array![-1., 0., 1.])
            .is_err()
    );
    assert!(
        PoissonRegressor::default()
            .fit_with_sample_weight(&x, &Vector::ones(3), &Vector::zeros(3))
            .is_err()
    );
    let cfg = TweedieRegressor {
        power: 2.,
        link: Link::Identity,
        ..Default::default()
    };
    assert!(
        cfg.fit(&x, &array![1., 1.1, 1.2])?
            .predict(&x)?
            .iter()
            .all(|&v| v > 0.)
    );
    Ok(())
}
