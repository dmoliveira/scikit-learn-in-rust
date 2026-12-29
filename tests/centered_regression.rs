use sklearn_rust::{
    Axis, Matrix, Result, Vector, array,
    csr::Features,
    linear_model::{LinearRegression, Ridge, RidgeCV, SolverStop},
};

fn near(actual: f64, expected: f64) {
    assert!((actual - expected).abs() <= 1e-12, "{actual} vs {expected}");
}

#[test]
fn a_constant_column_is_zero_in_both_lsqr_products() -> Result<()> {
    for value in [3., 0.1, 1e130] {
        let x = Matrix::from_elem((3, 1), value);
        let csr = Features::from(&x).to_csr()?;
        for y in [array![0., 0., 1.], array![1., 0., 0.], array![0., 1., 0.]] {
            for design in [Features::from(&x), Features::from(&csr)] {
                for model in [
                    LinearRegression.fit(design, &y)?,
                    LinearRegression.fit_with_sample_weight(design, &y, &array![7., 7., 7.])?,
                ] {
                    assert_eq!(model.coef[0], 0.);
                    near(model.predict_one(&[value])?, 1. / 3.);
                    let pred = model.predict(design)?;
                    for &v in &pred {
                        near(v, 1. / 3.);
                    }
                    near((&pred - &y).mapv(|r| r * r).sum(), 2. / 3.);
                }
            }
        }
    }
    // The constant still carries the bias in a through-origin fit.
    let x = array![[3., 0.], [3., 1.], [3., 2.], [0., 8.]];
    let y = array![[6.], [9.], [12.], [-8.]];
    let w = array![2., 1., 3., 0.];
    let csr = Features::from(&x).to_csr()?;
    for intercept in [false, true] {
        let model = LinearRegression.solve(&csr, y.view(), Some(&w), intercept, 1e-12)?;
        near(model.coef[[0, 0]], if intercept { 0. } else { 2. });
        near(model.coef[[0, 1]], 3.);
        near(model.intercept[0], if intercept { 6. } else { 0. });
    }
    let x = array![[1e-100], [2e-100], [3e-100]];
    let csr = Features::from(&x).to_csr()?;
    let model = LinearRegression.fit(&csr, &array![1., 2., 3.])?;
    near(model.coef[0] * 1e-100, 1.);
    Ok(())
}

#[test]
fn weighted_centers_keep_the_fraction_between_adjacent_floats() -> Result<()> {
    for base in [0., 2f64.powi(50), 2f64.powi(52)] {
        let ridge = Ridge::new(0.75);
        let repeated = ridge.fit(
            &array![[base], [base + 1.], [base + 1.], [base + 1.]],
            &array![0., 1., 1., 1.],
        )?;
        near(repeated.coef[0], 0.5);
        for (a, b) in [(0., 1.), (1., 0.)] {
            let x = array![[0.], [base + a], [base + b]];
            let y = array![[1e300, -1e300], [a, base + a], [b, base + b]];
            let w = array![0., 1. + 2. * a, 1. + 2. * b];
            let csr = Features::from(&x).to_csr()?;
            // Centered covariance and feature sum of squares both equal 3/4.
            for data in [Features::from(&x), Features::from(&csr)] {
                let ols = LinearRegression.solve(data, y.view(), Some(&w), true, 1e-12)?;
                let shrunk = ridge.solve(data, y.view(), Some(&w), true)?;
                for j in 0..2 {
                    near(ols.coef[[j, 0]], 1.);
                    near(shrunk.coef[[j, 0]], repeated.coef[0]);
                }
            }
            let positive = LinearRegression.solve_positive(&x, y.view(), Some(&w), true)?;
            near(positive.coef[[0, 0]], 1.);
            near(positive.coef[[1, 0]], 1.);
        }
    }
    Ok(())
}

#[test]
fn a_positive_row_survives_underflow_of_its_squared_scale() -> Result<()> {
    let unit = array![[0.], [1.]];
    let expected = Ridge::new(1.).solve(&unit, unit.view(), None, false)?;
    near(expected.coef[[0, 0]], 0.5);
    for b in [2f64.powi(500), 2f64.powi(530), 2f64.powi(600)] {
        for order in [[0, 1], [1, 0]] {
            let x = array![[0.], [b]].select(Axis(0), &order);
            let csr = Features::from(&x).to_csr()?;
            let ridge = Ridge::new(b);
            for small in [0., b.recip()] {
                let w = array![b, small].select(Axis(0), &order);
                let dense = ridge.solve(&x, x.view(), Some(&w), false)?;
                let (sparse, reports) =
                    ridge.solve_lsqr(&csr, x.view(), Some(&w), false, 1e-12, 10)?;
                let signal = f64::from(small > 0.);
                for model in [dense, sparse] {
                    near(model.coef[[0, 0]], signal * expected.coef[[0, 0]]);
                    let residual = signal * (1. - model.coef[[0, 0]]);
                    near(reports[0].residual_norm, residual.hypot(model.coef[[0, 0]]));
                    near(
                        reports[0].normal_residual_norm,
                        (residual - model.coef[[0, 0]]).abs(),
                    );
                }
                assert_eq!(reports[0].stop_reason, SolverStop::Converged);
                assert_eq!(reports[0].n_iter, usize::from(small > 0.));
            }
            let zero = Vector::zeros(2);
            assert!(ridge.solve(&x, x.view(), Some(&zero), false).is_err());
            assert!(
                ridge
                    .solve_lsqr(&csr, x.view(), Some(&zero), false, 1e-12, 10)
                    .is_err()
            );
        }
    }
    Ok(())
}

#[test]
fn almost_unit_leverage_matches_refitting_without_the_observation() -> Result<()> {
    let b = 2f64.powi(27);
    for order in [[0, 1, 2], [2, 1, 0]] {
        let x = array![[0.], [1.], [b]].select(Axis(0), &order);
        let y = array![0., 1., b / 2.].select(Axis(0), &order);
        let csr = Features::from(&x).to_csr()?;
        for data in [Features::from(&x), Features::from(&csr)] {
            for store in [false, true] {
                let mut search = RidgeCV::new([0.5, 2., 8.]);
                search.store_cv_results = store;
                let fit = search.fit(data, &y)?;
                assert_eq!(fit.alpha[0], 0.5);
                assert_eq!(fit.cv_results.is_some(), store);
                for (a, &alpha) in search.alphas.iter().enumerate() {
                    let mut mse = 0.;
                    for (i, j, k) in [(0, 1, 2), (1, 0, 2), (2, 0, 1)] {
                        let dx = x[[k, 0]] - x[[j, 0]];
                        let slope = dx * (y[k] - y[j]) / (dx * dx + 2. * alpha);
                        let estimate =
                            (y[j] + y[k]) / 2. + slope * (x[[i, 0]] - (x[[j, 0]] + x[[k, 0]]) / 2.);
                        let exact = (y[i] - estimate).powi(2);
                        // Subtracting predictions near 2^26 costs a few 1e-8
                        // in small residuals; large errors use relative bounds.
                        if let Some(errors) = &fit.cv_results {
                            let got = errors[[i, 0, a]];
                            assert!(
                                (got - exact).abs() < 6e-8 + 2e-14 * exact,
                                "{got} vs {exact}"
                            );
                        }
                        mse += exact / 3.;
                    }
                    assert!((fit.scores[[a, 0]] + mse).abs() < 6e-8 + 2e-14 * mse);
                }
            }
        }
    }
    Ok(())
}

#[test]
fn a_small_deleted_residual_survives_even_when_one_minus_leverage_exceeds_sqrt_eps() -> Result<()> {
    let b = 2f64.powi(13);
    let x = array![[0.], [1.], [b]];
    let y = array![0., 1., b / 2.];
    let csr = Features::from(&x).to_csr()?;
    for w in [array![1., 1., 1.], array![1., 3., 2.]] {
        // Match the penalty to the centered sum of squares on the two
        // retained rows. Their slope is 1/2, so only the intercept remains.
        let alpha = w[0] * w[1] / (w[0] + w[1]);
        let intercept: f64 = 0.5 * w[1] / (w[0] + w[1]);
        let mut grid = RidgeCV::new([alpha]);
        grid.store_cv_results = true;
        for data in [Features::from(&x), Features::from(&csr)] {
            let fit = grid.fit_with_sample_weight(data, &y, &w)?;
            let error = fit.cv_results.unwrap()[[2, 0, 0]];
            assert!((error - w[2] * intercept.powi(2)).abs() < 1e-10, "{error}");
        }
    }
    Ok(())
}

#[test]
fn centered_products_match_for_complete_and_implicit_csr_columns() -> Result<()> {
    // Exercise both sample and feature eigensystems and the blocked path.
    for (n, p) in [(8, 13), (22, 4), (529, 17)] {
        let x = Matrix::from_shape_fn((n, p), |(i, j)| match j {
            0 => 2f64.powi(52) + (i % 3) as f64,
            1 => 1e100,
            _ if (i + j) % 3 == 0 => ((i + 7 * j) as f64).sin(),
            _ => 0.,
        });
        let mut local = x.clone();
        local.column_mut(0).mapv_inplace(|v| v - 2f64.powi(52));
        local.column_mut(1).fill(0.);
        let y = Matrix::from_shape_fn((n, 2), |(i, j)| {
            (i % 3) as f64 + (i as f64 + j as f64).cos()
        });
        let w = Vector::from_shape_fn(n, |i| (1 + i % 3) as f64);
        let mut grid = RidgeCV::new([0.5, 5.]);
        grid.store_cv_results = true;
        let reference = grid.solve(&local, y.view(), Some(&w))?;
        let csr = Features::from(&x).to_csr()?;
        for data in [Features::from(&x), Features::from(&csr)] {
            let fit = grid.solve(data, y.view(), Some(&w))?;
            assert_eq!(fit.alpha, reference.alpha);
            assert!(
                (&fit.coef - &reference.coef)
                    .iter()
                    .all(|v| v.abs() < 1e-10)
            );
            assert!(
                (fit.cv_results.unwrap() - reference.cv_results.as_ref().unwrap())
                    .iter()
                    .all(|v| v.abs() < 1e-9)
            );
        }
    }
    Ok(())
}
