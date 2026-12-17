use sklearn_rust::{
    Matrix, Result, Vector, array,
    csr::Features,
    linear_model::{
        ElasticNet, GammaRegressor, GlmOptions, LinearModel, Link, PoissonRegressor, Ridge,
        TweedieRegressor,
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
fn log_link_cancels_products_before_exponentiating_the_remaining_offset() -> Result<()> {
    let x = array![[f64::MAX, 1., -f64::MAX], [1e80, 2., -1e80]];
    let start = LinearModel {
        coef: array![2., 0.5, 2.],
        intercept: -0.25,
    };
    let y = array![0.25_f64.exp(), 0.75_f64.exp()];
    let sparse = Features::from(&x).to_csr()?;
    for power in [1., 2.] {
        let cfg = TweedieRegressor {
            power,
            options: GlmOptions {
                alpha: 0.,
                ..Default::default()
            },
            ..Default::default()
        };
        let mut fit = cfg.fit_from(&x, &y, None, Some(&start))?;
        assert_eq!(fit.n_iter, 0);
        assert_eq!(fit.loss, 0.);
        assert_eq!(fit.predict(&sparse)?, y);
        assert_eq!(fit.score(&x, &y)?, 1.);
        for term in [-1e5, 1e5] {
            assert!(fit.predict(&array![[term, 0., 0.]]).is_err());
        }
        fit.model.coef[2] = f64::NAN;
        assert!(fit.predict(&x).is_err());
    }
    Ok(())
}

#[test]
fn a_small_exposure_keeps_its_share_of_a_positive_mean() -> Result<()> {
    let x = Matrix::zeros((2, 1));
    for power in [1., 2.] {
        let family = TweedieRegressor {
            power,
            ..Default::default()
        };
        for exponent in [54, 150, 512, 900, 1023] {
            let tiny = 2_f64.powi(-exponent);
            for (y, w) in [
                (array![1., tiny], array![tiny, 1.]),
                (array![tiny, 1.], array![1., tiny]),
            ] {
                let fit = family.fit_with_sample_weight(&x, &y, &w)?;
                assert!(fit.converged);
                let means = fit.predict(&x)?;
                assert!((means[0] / (2. * tiny) - 1.).abs() < 1e-13);
                assert!(fit.score_with_sample_weight(&x, &y, &(-&w))?.abs() < 1e-12);
            }
        }
    }
    Ok(())
}

#[test]
fn finite_exposure_weighted_deviances_can_exceed_the_unit_loss_range() -> Result<()> {
    let huge = 2_f64.powi(1023);
    let y = array![huge, 1.];
    let w = array![1. / huge, 1.];
    let loss = |power, mu| mean_tweedie_deviance_with_sample_weight(&y, &array![mu, 1.], power, &w);
    assert_eq!(loss(1., 1.)?, 2. * (huge.ln() - 1.));
    assert_eq!(loss(2., 2. / huge)?, huge);
    assert!(loss(2., 0.25 / huge).is_err());
    // The first unweighted Gamma residual overflows, yet both the
    // weighted objective and its gradient fit at the initial mean.
    let tiny = 1. / huge;
    let fit = GammaRegressor::default().fit_with_sample_weight(
        &Matrix::zeros((2, 1)),
        &array![16., tiny],
        &array![tiny / 16., 1.],
    )?;
    assert_eq!(fit.intercept, (2. * tiny).ln());
    assert!((fit.loss - 2_f64.ln()).abs() < 1e-13);
    assert!(fit.converged);
    Ok(())
}

#[test]
fn nearby_rates_have_positive_second_order_loss() -> Result<()> {
    for exponent in [-900, -11, 0, 500, 900] {
        let y = 2_f64.powi(exponent);
        for power in [1., 1.5, 2.] {
            // For a one-ulp relative error r, unit deviance is
            // y^(2-p) r² up to a relative O(r) correction.
            let expected = y.powf(2. - power) * f64::EPSILON.powi(2);
            let got = mean_tweedie_deviance(&array![y], &array![y.next_up()], power)?;
            assert!((got / expected - 1.).abs() < 2e-15, "{exponent} {power}");
        }
    }
    Ok(())
}

#[test]
fn d2_uses_the_residual_to_the_unrounded_baseline() -> Result<()> {
    // At this spacing every tested deviance agrees with the quadratic
    // term to within a few ulps. Predicting the first rate everywhere
    // costs (1 + w) times the loss at the weighted mean.
    for exponent in [-1022, -11, 0, 500, 1023] {
        let a = 2_f64.powi(exponent);
        let y = array![a, a.next_up()];
        let mu = array![a, a];
        for power in [0., 1., 1.5, 2., 3.] {
            assert!((d2_tweedie_score(&y, &mu, power)? + 1.).abs() < 1e-13);
            for w in [1., 2., 5., 13.] {
                let d2 = d2_tweedie_score_with_sample_weight(&y, &mu, power, &array![-1., -w])?;
                assert!((d2 + w).abs() < 1e-13, "{exponent} {power} {w}: {d2}");
            }
        }
    }
    Ok(())
}

#[test]
fn deviance_ratios_cancel_extreme_common_response_units() -> Result<()> {
    let y = array![1., 2., 5., 7.];
    let mu = array![2., 1., 4., 6.];
    let w = array![1., 3., 0., 2.];
    for power in [1., 2.] {
        let expected = d2_tweedie_score_with_sample_weight(&y, &mu, power, &w)?;
        for unit in [f64::from_bits(1), f64::MIN_POSITIVE, 2_f64.powi(1021)] {
            let score =
                d2_tweedie_score_with_sample_weight(&(&y * unit), &(&mu * unit), power, &w)?;
            assert!((score - expected).abs() < 1e-13);
        }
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
