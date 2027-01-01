use sklearn_rust::{
    Axis, Matrix, Result, Vector, array,
    csr::Features,
    linear_model::{
        Lars, LarsCV, LarsOptions, Lasso, LassoLars, LassoLarsCV, LassoLarsIC, LinearRegression,
    },
};

fn close(a: &Vector, b: &Vector, tol: f64) {
    assert!((a - b).mapv(f64::abs).sum() < tol, "{a} != {b}");
}

fn samples() -> (Matrix, Vector) {
    let mut x = Matrix::from_shape_fn((63, 9), |(i, j)| {
        if (i + j * 3) % 7 < 3 {
            0.
        } else {
            ((i + 2) as f64 * (j + 4) as f64 * 0.39).sin() + 0.25
        }
    });
    for mut row in x.rows_mut() {
        row[2] += 0.52 * row[6];
    }
    let y = &x.column(2) * 1.8 - &x.column(7) * 2.3
        + &x.column(6) * 0.12
        + Vector::from_shape_fn(x.nrows(), |i| 4. + 0.31 * (2.7 * i as f64).cos());
    (x, y)
}

#[test]
fn seeded_response_jitter_matches_explicit_noise_before_centering() -> Result<()> {
    let x = array![
        [1., 2.],
        [2., -1.],
        [0., 1.],
        [-1., 3.],
        [1., 0.],
        [0., -2.]
    ];
    let csr = Features::from(&x).to_csr()?;
    let y = array![1., 1., -1., 2., 2., -1.];
    // NumPy RandomState(11).uniform(0, 0.125, 6).
    let perturbed = &y
        + &array![
            0.02253371110959615,
            0.002434405185953073,
            0.057902315812293076,
            0.09061674114901848,
            0.05252545057346593,
            0.0606783872709728
        ];
    for features in [Features::from(&x), Features::from(&csr)] {
        let lar = Lars::new();
        let lasso = LassoLars::new().with_alpha(0.05);
        for (fit, expected) in [
            (
                lar.fit_with_jitter(features, &y, 0.125, 11)?,
                lar.fit(features, &perturbed)?,
            ),
            (
                lasso.fit_with_jitter(features, &y, 0.125, 11)?,
                lasso.fit(features, &perturbed)?,
            ),
        ] {
            assert_eq!(fit.coefficients(), expected.coefficients());
            assert_eq!(fit.alphas, expected.alphas);
            assert_eq!(fit.intercept, expected.intercept);
        }
        assert_eq!(
            lar.fit_with_jitter(features, &y, 0., 7)?.coef,
            lar.fit(features, &y)?.coef
        );
        for bad in [f64::NAN, f64::INFINITY, -1.] {
            assert!(lasso.fit_with_jitter(features, &y, bad, 0).is_err());
        }
    }
    Ok(())
}

#[test]
fn drop_first_feature_then_reenter_with_opposite_sign() -> Result<()> {
    // Gram / n = [[5,2],[2,1]]; Xᵀy / n = [1,.8]. The first slope
    // crosses zero at α=.6, then enters again at α=.2.
    let x = array![[-3., -1.], [-1., -1.], [1., 1.], [3., 1.]];
    let y = array![-0.2, -1.4, 1.4, 0.2];
    let fit = LassoLars::new().with_alpha(0.).fit(&x, &y)?;
    close(&fit.alphas, &array![1., 2. / 3., 0.6, 0.2, 0.], 1e-12);
    assert_eq!(fit.knots[2].active, [1]);
    assert_eq!(fit.active(), [1, 0]);
    close(&fit.coef, &array![-0.6, 2.], 1e-12);
    close(&fit.model_at(0.4)?.coef, &array![0., 0.4], 1e-12);
    close(&fit.model_at(0.1)?.coef, &array![-0.3, 1.3], 1e-12);
    let positive = LassoLars::new()
        .with_alpha(0.)
        .with_positive(true)
        .fit(&x, &y)?;
    close(&positive.coef, &array![0., 0.8], 1e-12);
    let lar = Lars::new().fit(&x, &y)?;
    assert_eq!(lar.active(), [0, 1]);
    close(&lar.alphas, &array![1., 2. / 3., 0.], 1e-12);
    close(&lar.coef, &fit.coef, 1e-12);
    Ok(())
}

#[test]
fn entire_lasso_path_obeys_stationarity_and_matches_coordinate_descent() -> Result<()> {
    let (x, y) = samples();
    let csr = Features::from(&x).to_csr()?;
    for positive in [false, true] {
        let cfg = LassoLars::new().with_positive(positive);
        let fit = cfg.with_alpha(0.).fit(&csr, &y)?;
        let grid = fit.alphas.as_slice().unwrap();
        assert_eq!(*grid.last().unwrap(), 0.);
        for pair in grid.windows(2) {
            assert!(pair[0] > pair[1]);
            let alpha = 0.35 * pair[0] + 0.65 * pair[1];
            let model = fit.model_at(alpha)?;
            let residual = &y - model.predict(&x)?;
            let corr = x.t().dot(&residual) / y.len() as f64;
            assert!(residual.sum().abs() < 1e-10);
            for (&b, &c) in model.coef.iter().zip(&corr) {
                if positive {
                    assert!(b >= -1e-12);
                }
                if b.abs() > 1e-10 {
                    assert!((c - b.signum() * alpha).abs() < 1e-10);
                } else {
                    assert!((if positive { c } else { c.abs() }) <= alpha + 1e-10);
                }
            }
            let direct = cfg.with_alpha(alpha).fit(&x, &y)?;
            close(&model.coef, &direct.coef, 1e-10);
            let cd = Lasso::new()
                .with_alpha(alpha)
                .with_tol(1e-12)
                .with_positive(positive)
                .fit(&x, &y)?;
            close(&model.coef, &cd.coef, 1e-8);
        }
    }
    Ok(())
}

#[test]
fn validation_uses_interpolated_residuals_not_interpolated_losses() -> Result<()> {
    let (x, y) = samples();
    let csr = Features::from(&x).to_csr()?;
    let cfg = LassoLarsCV {
        cv: 4,
        alphas: vec![0.3, 0.001, 0.01, 0.05, 0.5, 0.03],
    };
    let fit = cfg.select(&csr, &y, LarsOptions::default(), 1000)?;
    for (f, test) in [0..16, 16..32, 32..48, 48..63].into_iter().enumerate() {
        let ids: Vec<_> = (0..63).filter(|i| !test.contains(i)).collect();
        let a = x.select(Axis(0), &ids);
        let b = y.select(Axis(0), &ids);
        for (i, &alpha) in fit.cv_alphas.iter().enumerate() {
            let cd = Lasso::new().with_alpha(alpha).with_tol(1e-12).fit(&a, &b)?;
            let r = cd.predict(&x)? - &y;
            let loss = test.clone().map(|j| r[j] * r[j]).sum::<f64>() / test.len() as f64;
            assert!((loss - fit.mse_path[[i, f]]).abs() < 1e-9);
        }
    }
    let auto = LarsCV::default().select(&x, &y, LarsOptions::default(), 1000)?;
    assert!(auto.cv_alphas.len() > x.ncols());
    assert_eq!(auto.cv_alphas[0], 0.);
    let best = auto.mse_path.mean_axis(Axis(1)).unwrap();
    let i = auto
        .cv_alphas
        .iter()
        .position(|v| *v == auto.alpha)
        .unwrap();
    assert_eq!(best[i], best.iter().copied().fold(f64::INFINITY, f64::min));
    Ok(())
}

#[test]
fn information_criterion_uses_unpenalized_noise_and_active_count() -> Result<()> {
    let (x, y) = samples();
    let least = LinearRegression.fit(&x, &y)?;
    let r = &y - least.predict(&x)?;
    let sigma2 = r.dot(&r) / (y.len() - x.ncols() - 1) as f64;
    for bic in [false, true] {
        let fit = LassoLarsIC {
            bic,
            ..Default::default()
        }
        .select(&x, &y, LarsOptions::default())?;
        assert!((fit.noise_variance - sigma2).abs() < 1e-12);
        let n = y.len() as f64;
        let base = n * (std::f64::consts::TAU * sigma2).ln();
        for (&a, &score) in fit.alphas.iter().zip(&fit.criterion) {
            let direct = LassoLars::new().with_alpha(a).fit(&x, &y)?;
            let r = direct.predict(&x)? - &y;
            let df = direct.coef.iter().filter(|v| v.abs() > 1e-9).count() as f64;
            let expected = base + r.dot(&r) / sigma2 + df * if bic { n.ln() } else { 2. };
            assert!((score - expected).abs() < 1e-8);
        }
    }
    Ok(())
}

#[test]
fn ties_rank_deficiency_and_empty_support() -> Result<()> {
    let x = array![
        [1., 1., 1., 0.],
        [1., 1., -1., 0.],
        [-1., -1., 1., 0.],
        [-1., -1., -1., 0.]
    ];
    let y = array![2., 0., 0., -2.];
    let path = LassoLars::new().with_alpha(0.).fit(&x, &y)?;
    assert_eq!(path.n_iter(), 1);
    assert_eq!(path.active(), [0, 2]);
    close(&path.predict(&x)?, &y, 1e-12);
    assert_eq!(path.coefficients().dim(), (4, 2));
    assert!(LassoLarsIC::default().fit(&x, &y).is_err());
    assert!(LassoLars::new().with_alpha(-1.).fit(&x, &y).is_err());
    assert!(Lars::new().with_n_nonzero_coefs(0).fit(&x, &y).is_err());
    let blank = LassoLars::new().with_alpha(3.).fit(&x, &y)?;
    assert!(blank.active().is_empty());
    assert_eq!(blank.alphas, array![3.]);
    Ok(())
}
