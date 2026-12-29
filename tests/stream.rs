use sklearn_rust::{linear_model::*, preprocessing::StandardScaler, *};

#[test]
fn duplicate_slopes_share_the_penalty_even_when_the_diagonal_shift_rounds_away() -> Result<()> {
    for b in [4., 2f64.powi(27)] {
        let x = array![[b, b], [-b, -b]];
        let y = array![b, -b];
        let mut stats = RidgeStats::from_batch(&array![[b, b]], &array![b])?;
        stats.partial_fit(&array![[-b, -b]], &array![-b])?;
        for alpha in [0.125, 1., 32., 2048.] {
            let ridge = Ridge::new(alpha);
            let expected = 2. * b * b / (4. * b * b + alpha);
            for fit in [
                stats.solve(alpha)?,
                ridge.fit(&x, &y)?,
                ridge.fit_with_sample_weight(&x, &y, &array![1., 1.])?,
            ] {
                for &slope in &fit.coef {
                    assert!((slope - expected).abs() < 1e-13);
                }
                assert!(fit.predict_one(&[1., -1.])?.abs() < 1e-13);
                assert!((fit.predict(&x)?[0] / b - 2. * expected).abs() < 1e-13);
            }
        }
    }
    // Nonadjacent duplicates have different raw means. A third direction
    // with a different scale must remain independently identifiable.
    let b = 2f64.powi(27);
    let x = array![
        [b, 1., b + 3.],
        [-b, 1., 3. - b],
        [b, -1., b + 3.],
        [-b, -1., 3. - b]
    ];
    let y = array![b + 1., 1. - b, b - 1., -1. - b];
    let fit = RidgeStats::from_batch(&x, &y)?.solve(1.)?;
    assert_eq!(fit.coef[0], fit.coef[2]);
    assert!((fit.coef[1] - 0.8).abs() < 1e-13);
    assert!((fit.intercept + 1.5).abs() < 1e-13);
    Ok(())
}

#[test]
fn statistics_and_predictions_advance_together_after_a_rejected_ridge_batch() -> Result<()> {
    let mut stats = RidgeStats::from_batch(&array![[0., 0.]], &array![0.])?;
    let b = 2f64.powi(27);
    let x = array![[b, 2. * b], [-b, -2. * b], [b, 2. * b], [-b, -2. * b]];
    let y = array![b, -b, b, -b];
    assert!(stats.partial_fit_and_solve(&x, &y, 1.).is_err());
    assert_eq!(stats.count(), 1);
    assert_eq!(stats.solve(1.)?.coef, array![0., 0.]);
    // Batch fitting still has access to the original design for an SVD.
    let batch = Ridge::new(1.).fit(&x, &y)?;
    assert!((batch.coef[0] - 0.2).abs() < 1e-12);
    assert!((batch.coef[1] - 0.4).abs() < 1e-12);
    let fit = stats.partial_fit_and_solve(&array![[0., 1.], [0., -1.]], &array![1., -1.], 2.)?;
    assert_eq!(stats.count(), 3);
    assert_eq!(fit.coef, array![0., 0.5]);
    assert_eq!(stats.solve(2.)?.coef, fit.coef);
    Ok(())
}

#[test]
fn ridge_centers_before_rounding_the_absolute_mean() -> Result<()> {
    let b = 2f64.powi(52);
    for (x0, y0) in [(0., b), (b, 0.), (b, b), (-b, b)] {
        for order in [[0., 1.], [1., 0.]] {
            let x = Matrix::from_shape_fn((2, 2), |(i, j)| if j == 0 { x0 + order[i] } else { 3. });
            let y = Vector::from_iter(order.map(|v| y0 + v));
            for alpha in [0.125, 0.5, 2.] {
                let fit = Ridge::new(alpha).fit(&x, &y)?;
                assert!((fit.coef[0] - 0.5 / (0.5 + alpha)).abs() < 1e-12);
                assert_eq!(fit.coef[1], 0.);
            }
            let mut state = RidgeStats::from_batch(&x, &y)?;
            state.partial_fit(&array![[x0 + 2., 3.]], &array![y0 + 2.])?;
            assert!((state.solve(0.5)?.coef[0] - 0.8).abs() < 1e-12);
        }
    }
    let fit = Ridge::new(0.5).fit(&array![[b], [b + 1.]], &array![0., 1.])?;
    assert_eq!(fit.intercept, -b / 2. + 0.25);
    // No centering can recover a difference lost before fitting.
    assert_eq!(2. * b, 2. * b + 1.);
    let fit = Ridge::new(0.5).fit(&array![[2. * b], [2. * b + 1.]], &array![0., 1.])?;
    assert_eq!(fit.coef[0], 0.);
    Ok(())
}

#[test]
fn ridge_singleton_merges_retain_fractional_means() -> Result<()> {
    let b = 2f64.powi(52);
    let mut state = RidgeStats::from_batch(&array![[b]], &array![0.])?;
    state.partial_fit(&array![[b + 1.]], &array![1.])?;
    assert!(state.partial_fit(&array![[1e200]], &array![1.]).is_err());
    assert_eq!(state.count(), 2);
    state.partial_fit(&array![[b + 2.]], &array![2.])?;
    assert!((state.solve(0.5)?.coef[0] - 0.8).abs() < 1e-12);
    Ok(())
}

#[test]
fn parallel_shards_match_an_uneven_stream() -> Result<()> {
    let mut x = Matrix::from_shape_fn((16_391, 4), |(i, j)| ((i * (j + 1)) as f64).sin());
    let y = x.dot(&array![1., 2., 3., 4.]) + 8.;
    let batch = RidgeStats::from_batch(&x, &y)?.solve(1.)?;
    let mut state = None;
    for (a, b) in x
        .axis_chunks_iter(Axis(0), 1000)
        .zip(y.axis_chunks_iter(Axis(0), 1000))
    {
        let stats = RidgeStats::from_batch(&a.to_owned(), &b.to_owned())?;
        match state {
            None => state = Some(stats),
            Some(ref mut s) => s.merge(&stats)?,
        }
    }
    assert!(
        (batch.coef - state.unwrap().solve(1.)?.coef)
            .mapv(f64::abs)
            .sum()
            < 1e-10
    );
    x[[16_390, 0]] = f64::NAN;
    assert!(RidgeStats::from_batch(&x, &y).is_err());
    Ok(())
}

#[test]
fn blocked_ridge_matches_svd_with_large_offsets_and_a_short_final_block() -> Result<()> {
    let mut x = Matrix::from_shape_fn((3013, 17), |(i, j)| {
        if j == 3 {
            12.
        } else {
            1e6 + ((i * (j + 1)) as f64).sin()
        }
    });
    let mut y = Vector::from_shape_fn(x.nrows(), |i| 2. * x[[i, 5]] - x[[i, 11]] + 4.);
    let cfg = Ridge::new(0.25);
    let reference = cfg.solve(&x, y.view().insert_axis(Axis(1)), None, true)?;
    let strided = x.t().as_standard_layout().into_owned().reversed_axes();
    for design in [&x, &strided] {
        let model = cfg.fit(design, &y)?;
        assert!((&model.coef - &reference.coef.row(0)).mapv(f64::abs).sum() < 1e-8);
        let error = model.predict(design)? - reference.predict(design)?.column(0);
        assert!(error.iter().all(|v| v.abs() < 1e-7));
    }
    let fit = cfg.fit(&x, &y)?;
    y[0] = f64::NEG_INFINITY;
    assert!(cfg.fit(&x, &y).is_err());
    x[[3012, 16]] = f64::INFINITY;
    assert!(fit.predict(&x).is_err());
    Ok(())
}

#[test]
fn shards_match_batch_with_offset_and_constant_column() -> Result<()> {
    let x = array![[1001., 5.], [1002., 5.], [1003., 5.], [1004., 5.]];
    let y = array![5., 8., 11., 14.];
    let mut scaler = StandardScaler::fit(&x.select(Axis(0), &[0]))?;
    let mut state = RidgeStats::from_batch(&x.select(Axis(0), &[0]), &array![5.])?;
    let rest = x.select(Axis(0), &[1, 2, 3]);
    scaler.partial_fit(&rest)?;
    state.partial_fit(&rest, &array![8., 11., 14.])?;
    let z = scaler.transform(&x)?;
    assert!(z.column(0).mean().unwrap().abs() < 1e-12);
    assert!((z.column(0).dot(&z.column(0)) - 4.).abs() < 1e-12);
    assert!(z.column(1).iter().all(|&v| v == 0.));
    for alpha in [0.01, 1., 100.] {
        let expected = Ridge::new(alpha).fit(&x, &y)?.predict(&x)?;
        assert!(
            (state.solve(alpha)?.predict(&x)? - expected)
                .mapv(f64::abs)
                .sum()
                < 1e-9
        );
    }
    assert!(state.partial_fit(&array![[1.]], &array![1.]).is_err());
    assert!(state.solve(-1.).is_err());
    Ok(())
}

#[test]
fn minimum_norm_and_input_checks() -> Result<()> {
    let x = array![[1., 2.], [2., 4.], [3., 6.]];
    let model = LinearRegression.fit(&x, &array![6., 11., 16.])?;
    assert!((model.coef - array![1., 2.]).mapv(f64::abs).sum() < 1e-10);
    assert!(LinearRegression.fit(&x, &array![0.]).is_err());
    assert!(StandardScaler::fit(&array![[f64::NAN]]).is_err());
    assert!(StandardScaler::fit(&Matrix::zeros((0, 2))).is_err());
    Ok(())
}
