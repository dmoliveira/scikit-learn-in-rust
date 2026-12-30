use sklearn_rust::{
    Axis, Matrix, Result, Vector, array,
    linear_model::{Ridge, RidgeStats},
    preprocessing::StandardScaler,
};

#[test]
fn standardized_solve_uses_training_scales_and_accepts_raw_queries() -> Result<()> {
    let x = array![[0., 0., 7.], [0., 2000., 7.], [2., 0., 7.], [2., 2000., 7.]];
    let y = array![6., 12., 10., 16.];
    let mut stats =
        RidgeStats::from_batch(&array![[0., 0., 7.], [0., 2000., 7.]], &array![6., 12.])?;
    stats.partial_fit(&array![[2., 0., 7.], [2., 2000., 7.]], &array![10., 16.])?;
    let raw = stats.solve(4.)?;
    let model = stats.solve_standardized(4.)?;
    let scaler = StandardScaler::fit(&x)?;
    let z = scaler.transform(&x)?;
    let oracle = Ridge::new(4.).fit(&z, &y)?;
    let query = array![[3., 500., 7.]];
    for (observed, expected) in model.predict(&x)?.iter().zip(oracle.predict(&z)?) {
        assert!((observed - expected).abs() < 1e-13);
    }
    assert!(
        (model.predict(&query)?[0] - oracle.predict(&scaler.transform(&query)?)?[0]).abs() < 1e-13
    );
    assert!((model.predict_one(&[3., 500., 7.])? - 12.25).abs() < 1e-13);
    assert!((model.intercept - 8.5).abs() < 1e-13);
    assert_eq!(model.coef[2], 0.);
    assert!((raw.predict(&x)?[0] - model.predict(&x)?[0]).abs() > 1.49);
    assert_eq!(stats.count(), 4);
    assert_eq!(stats.solve(4.)?.coef, raw.coef);
    assert_eq!(
        stats.solve(4.)?.intercept.to_bits(),
        raw.intercept.to_bits()
    );
    Ok(())
}

#[test]
fn different_units_and_merge_orders_match_explicit_scaling() -> Result<()> {
    // Two columns carry the same standardized direction in different units.
    let x = Matrix::from_shape_fn((63, 4), |(i, j)| match j {
        0 => 37. + (i % 7) as f64,
        1 => 100. - 128. * (i % 9) as f64,
        2 => 256. * (i % 7) as f64 - 99.,
        _ => 12.,
    });
    let y = Vector::from_shape_fn(63, |i| 7. + ((i * 17 % 31) as f64) / 4.);
    let z_fit = StandardScaler::fit(&x)?;
    let z = z_fit.transform(&x)?;
    let query = array![[45., -1700., 1999., 12.], [36., 17., -100., 12.]];
    let batch = RidgeStats::from_batch(&x, &y)?;
    let shard = |range: std::ops::Range<usize>| {
        let ids: Vec<_> = range.collect();
        RidgeStats::from_batch(&x.select(Axis(0), &ids), &y.select(Axis(0), &ids))
    };
    let mut uneven = shard(0..8)?;
    uneven.merge(&shard(8..27)?)?;
    uneven.merge(&shard(27..63)?)?;
    let mut branch = shard(8..27)?;
    branch.merge(&shard(27..63)?)?;
    let mut binary_merge = shard(0..8)?;
    binary_merge.merge(&branch)?;
    let mut online = shard(0..1)?;
    for i in 1..63 {
        online.partial_fit(&x.row(i).insert_axis(Axis(0)).to_owned(), &array![y[i]])?;
    }
    let mut converted = x.clone();
    converted.column_mut(1).mapv_inplace(|v| v * 4096.);
    let converted_stats = RidgeStats::from_batch(&converted, &y)?;
    let mut converted_query = query.clone();
    converted_query.column_mut(1).mapv_inplace(|v| v * 4096.);
    for alpha in [0.25, 1., 64.] {
        let expected = Ridge::new(alpha)
            .fit(&z, &y)?
            .predict(&z_fit.transform(&query)?)?;
        for (state, features) in [
            (&batch, &query),
            (&uneven, &query),
            (&binary_merge, &query),
            (&online, &query),
            (&converted_stats, &converted_query),
        ] {
            let fit = state.solve_standardized(alpha)?;
            for (observed, &value) in fit.predict(features)?.iter().zip(&expected) {
                assert!((observed - value).abs() < 2e-12);
            }
            assert_eq!(fit.coef[3], 0.);
            assert!((fit.coef[0] - 256. * fit.coef[2]).abs() < 2e-13);
        }
    }
    Ok(())
}

#[test]
fn constants_extreme_scales_and_unresolved_systems() -> Result<()> {
    let offset = 2_f64.powi(52);
    let x = array![[offset], [offset + 1.]];
    let mut nearly_constant = RidgeStats::from_batch(&array![[offset]], &array![0.])?;
    nearly_constant.partial_fit(&array![[offset + 1.]], &array![1.])?;
    assert_eq!(StandardScaler::fit(&x)?.scale(), array![1.]);
    let fit = nearly_constant.solve_standardized(0.5)?;
    assert_eq!(fit.coef, array![0.5]);
    assert_eq!(fit.intercept, -offset / 2. + 0.25);
    assert_eq!(fit.predict(&x)?, array![0.25, 0.75]);

    let small = 2_f64.powi(-480);
    let large = 2_f64.powi(480);
    let x = array![
        [-small, -large],
        [-small, large],
        [small, -large],
        [small, large]
    ];
    let state = RidgeStats::from_batch(&x, &array![-5., -1., 1., 5.])?;
    let fit = state.solve_standardized(4.)?;
    assert!((fit.coef[0] * small - 1.5).abs() < 1e-14);
    assert!((fit.coef[1] * large - 1.).abs() < 1e-14);
    assert!((fit.predict_one(&[small, large])? - 2.5).abs() < 1e-14);

    let fixed = RidgeStats::from_batch(&array![[5., -8.], [5., -8.]], &array![4., 2.])?;
    assert_eq!(fixed.solve_standardized(1.)?.coef, array![0., 0.]);
    assert_eq!(fixed.solve_standardized(1.)?.intercept, 3.);
    for bad in [0., -1., f64::INFINITY, f64::NAN] {
        assert!(fixed.solve_standardized(bad).is_err());
    }
    let singular = RidgeStats::from_batch(&array![[1., -1.], [-1., 1.]], &array![1., -1.])?;
    assert!(singular.solve_standardized(f64::from_bits(1)).is_err());
    assert!(singular.solve_standardized(1.).is_ok());
    Ok(())
}
