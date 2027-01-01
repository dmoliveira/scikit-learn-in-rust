use sklearn_rust::{Matrix, Result, Vector, array, linear_model::RidgeStats};

fn close(a: &Vector, b: &Vector) {
    assert!((a - b).iter().all(|v| v.abs() < 1e-12), "{a:?} != {b:?}");
}

#[test]
fn factor_sign_changes_predictions_but_target_shifts_pass_through() -> Result<()> {
    let x = array![[8., 9.], [9., 8.], [11., 12.], [12., 11.]];
    let y = array![2., 2., 8., 8.];
    let q = array![[10., 10.], [11., 11.], [12., 9.]];
    let stats = RidgeStats::from_batch(&x, &y)?;
    let shifted = RidgeStats::from_batch(&x, &(&y + 7.))?;
    for (sign, slope, expected) in [
        (1., 9. / 14., array![5., 44. / 7., 79. / 14.]),
        (-1., 0.9, array![5., 6.8, 5.9]),
    ] {
        let d = array![[1., sign]];
        let model = stats.solve_with_factor(2., &d, 4.)?;
        close(&model.coef, &array![slope, slope]);
        close(&model.predict(&q)?, &expected);
        close(
            &shifted.solve_with_factor(2., &d, 4.)?.predict(&q)?,
            &(&expected + 7.),
        );
    }
    assert_eq!(stats.count(), 4);
    Ok(())
}

#[test]
fn merged_wide_design_with_constant_and_duplicate_columns() -> Result<()> {
    let mut stats =
        RidgeStats::from_batch(&array![[1., 1., 0., 7.], [2., 2., 3., 7.]], &array![8., 9.])?;
    stats.partial_fit(&array![[4., 4., 0., 7.]], &array![14.])?;
    let d = array![[1., 0., 0., 1.], [0., 0., 1., 0.], [1., 0., 0., 1.]];
    let other = array![[0., 0., 1., 0.], [-1., 0., 0., -1.], [1., 0., 0., 1.]];
    let fit = stats.solve_with_factor(2., &d, 3.)?;
    assert_ne!(fit.coef[0], fit.coef[1]);
    assert_ne!(fit.coef[3], 0.);
    close(&fit.coef, &stats.solve_with_factor(2., &other, 3.)?.coef);
    close(
        &stats.solve(5.)?.coef,
        &stats.solve_with_factor(2., &Matrix::eye(4), 3.)?.coef,
    );
    let plain = stats.solve(2.)?;
    for (factor, strength) in [
        (d, 0.),
        (Matrix::zeros((0, 4)), 1.),
        (Matrix::zeros((2, 4)), 4.),
    ] {
        let model = stats.solve_with_factor(2., &factor, strength)?;
        assert_eq!(model.coef, plain.coef);
        assert_eq!(model.intercept, plain.intercept);
    }
    Ok(())
}

#[test]
fn validate_even_inactive_factors_and_reject_overflow() -> Result<()> {
    let stats = RidgeStats::from_batch(&array![[-1.], [1.]], &array![-1., 1.])?;
    let solve = |alpha, d, strength| stats.solve_with_factor(alpha, &array![[d]], strength);
    for bad in [-1., f64::INFINITY, f64::NAN] {
        assert!(solve(bad, 1., 1.).is_err());
        assert!(solve(1., 1., bad).is_err());
    }
    assert!(solve(0., 1., 1.).is_err());
    assert!(solve(1., f64::NAN, 0.).is_err());
    assert!(solve(1., f64::MAX, 1.).is_err());
    assert!(
        stats
            .solve_with_factor(1., &Matrix::zeros((2, 2)), 0.)
            .is_err()
    );
    let scaled = solve(1., 1e160, 1e-320)?;
    assert!((scaled.coef[0] - 2. / (3. + (1e-320_f64.sqrt() * 1e160).powi(2))).abs() < 1e-14);
    Ok(())
}
