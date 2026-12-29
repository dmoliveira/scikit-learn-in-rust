use sklearn_rust::{
    Matrix, Result, Vector, array,
    csr::Features,
    linear_model::{
        ElasticNet, GammaRegressor, GlmOptions, Link, PoissonRegressor, Ridge, TweedieRegressor,
    },
    metrics::native::{
        d2_tweedie_score, d2_tweedie_score_with_sample_weight, mean_gamma_deviance,
        mean_poisson_deviance, mean_tweedie_deviance, mean_tweedie_deviance_with_sample_weight,
        r2_score,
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
fn translated_mean_forecast_has_zero_deviance_explained_in_every_order() -> Result<()> {
    for offset in [0., 2f64.powi(52)] {
        for low in 0..4 {
            for high in (0..4).filter(|&i| i != low) {
                let p = Vector::from_elem(4, offset + 1.);
                let mut y = p.clone();
                y[low] -= 1.;
                y[high] += 1.;
                let d2 = d2_tweedie_score(&y, &p, 0.)?;
                assert!(d2.abs() < 1e-14);
                assert!((d2 - r2_score(&y, &p)?).abs() < 1e-14);
                let reversed = |v: Vector| v.slice_move(ndarray::s![..;-1]);
                let extra = |v: &Vector| reversed(array![v[0], v[1], v[2], v[3], 9e100]);
                for sign in [1., -1.] {
                    let w = reversed(array![sign, sign, sign, sign, 0.]);
                    let score =
                        d2_tweedie_score_with_sample_weight(&extra(&y), &extra(&p), 0., &w)?;
                    assert!(score.abs() < 1e-14);
                }
            }
        }
    }
    let c = array![1., 1., 1.];
    assert!(d2_tweedie_score(&c, &c, 0.)?.is_nan());
    assert_eq!(d2_tweedie_score(&c, &(&c + 1.), 0.)?, f64::NEG_INFINITY);
    let a = 2f64.powi(52);
    // The exact center a + 1/2 lies between two representable values.
    assert_eq!(
        d2_tweedie_score(&array![a, a + 1.], &array![a, a], 0.)?,
        -1.
    );
    Ok(())
}

#[test]
fn power_three_halves_resolves_adjacent_targets_and_predictions() -> Result<()> {
    let e = f64::EPSILON;
    for k in [-600, -100, 0, 100, 600] {
        let scale = 2f64.powi(k);
        let y = array![1., 1. + e, 1. + 2. * e] * scale;
        // To first order near mu = y, unit deviance is (mu-y)^2/y^1.5.
        let expected = e * e * scale.sqrt() / 3.;
        assert_eq!(mean_tweedie_deviance(&y, &y, 1.5)?, 0.);
        for j in [0, 2] {
            let mut p = y.clone();
            p[1] = y[j];
            let loss = mean_tweedie_deviance(&y, &p, 1.5)?;
            assert!((loss / expected - 1.).abs() < 2e-14, "{loss} vs {expected}");
            assert!((d2_tweedie_score(&y, &p, 1.5)? - 0.5).abs() < 2e-14);
            for sign in [2., -2.] {
                let w = Vector::from_elem(3, sign);
                let loss = mean_tweedie_deviance_with_sample_weight(&y, &p, 1.5, &w)?;
                let score = d2_tweedie_score_with_sample_weight(&y, &p, 1.5, &w)?;
                assert!((loss / expected - 1.).abs() < 2e-14);
                assert!((score - 0.5).abs() < 2e-14);
            }
        }
    }
    assert_eq!(mean_tweedie_deviance(&array![0.], &array![4.], 1.5)?, 8.);
    Ok(())
}

#[test]
fn inverse_gaussian_deviance_scales_before_squaring() -> Result<()> {
    for k in [500, 600, 1000] {
        let y = array![2f64.powi(k)];
        let mu = array![1.];
        let expected = y[0] - 2. + 1. / y[0];
        assert_eq!(mean_tweedie_deviance(&y, &y, 3.)?, 0.);
        let loss = mean_tweedie_deviance(&y, &mu, 3.)?;
        assert!((loss / expected - 1.).abs() < 2e-14);
        let weighted = mean_tweedie_deviance_with_sample_weight(&y, &mu, 3., &array![3.])?;
        assert!((weighted / expected - 1.).abs() < 2e-14);
    }
    let e = f64::EPSILON;
    let near = mean_tweedie_deviance(&array![1. + e], &array![1.], 3.)?;
    assert!((near / (e * e) - 1.).abs() < 2e-14);
    assert!(mean_tweedie_deviance(&array![0.], &array![1.], 3.).is_err());
    assert!(mean_tweedie_deviance(&array![1.], &array![0.], 3.).is_err());
    assert!(mean_tweedie_deviance(&array![1.], &array![1e-200], 3.).is_err());
    Ok(())
}

#[test]
fn weighted_squared_deviance_preserves_logical_order_and_d2() -> Result<()> {
    // Negative strides and NaN padding distinguish logical order from
    // memory order. Integers and eighths give an exact independent sum.
    let strided = |v: &Vector| {
        let mut padded = Vector::from_elem(v.len() * 2, f64::NAN);
        padded.slice_mut(ndarray::s![..;-2]).assign(v);
        padded.slice_move(ndarray::s![..;-2])
    };
    for n in [7, 8, 9, 255, 256, 257, 4099] {
        let y = Vector::from_shape_fn(n, |i| (i % 29) as f64 / 8.);
        let p = Vector::from_shape_fn(n, |i| y[i] + (i % 9) as f64 / 8. - 0.5);
        let w = Vector::from_shape_fn(n, |i| (i % 5) as f64);
        let squares: f64 = (0..n).map(|i| w[i] * ((i % 9) as f64 - 4.).powi(2)).sum();
        let expected = squares / (64. * w.sum());
        let loss = |y, p, w| mean_tweedie_deviance_with_sample_weight(y, p, 0., w);
        let score = |y, p, w| d2_tweedie_score_with_sample_weight(y, p, 0., w);
        let packed = loss(&y, &p, &w)?;
        assert!((packed - expected).abs() < 1e-14);
        let d2 = score(&y, &p, &w)?;
        let (ys, ps, ws, neg) = (strided(&y), strided(&p), strided(&w), -&w);
        for (a, b, c) in [(&ys, &p, &w), (&y, &ps, &w), (&y, &p, &ws), (&y, &p, &neg)] {
            assert_eq!(loss(a, b, c)?.to_bits(), packed.to_bits());
            assert_eq!(score(a, b, c)?.to_bits(), d2.to_bits());
        }
    }
    Ok(())
}

#[test]
fn masks_exclude_unrepresentable_residuals_but_not_invalid_inputs() -> Result<()> {
    let mut y = array![-f64::MAX, -f64::MAX, 2., 3.];
    let mut p = array![f64::MAX, f64::MAX, 5., 4.];
    // The second row has nonzero weight but its normalized weight is zero.
    let w = array![0., -f64::from_bits(1), -8., -8.];
    let loss = |y: &Vector, p: &Vector| mean_tweedie_deviance_with_sample_weight(y, p, 0., &w);
    assert_eq!(loss(&y, &p)?, 5.);
    p[2] = f64::MAX;
    assert!(loss(&y, &p).is_err());
    p[2] = 5.;
    p[0] = f64::INFINITY;
    assert!(loss(&y, &p).is_err());
    p[0] = 1.;
    y[1] = f64::NAN;
    assert!(loss(&y, &p).is_err());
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
