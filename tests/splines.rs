use sklearn_rust::{
    Matrix, Result, array,
    preprocessing::{SplineExtrapolation as Extrap, SplineKnots, SplineTransformer},
};

#[test]
fn tied_quantile_extremes_use_the_nearest_nonempty_span() -> Result<()> {
    let x = array![
        [0., 0., 5.],
        [1., 0., 5.],
        [2., 0., 5.],
        [2., 1., 5.],
        [2., 2., 5.]
    ];
    let q = array![
        [1., 1., 5.],
        [2., 0., 5.],
        [3., -1., 5.],
        [f64::NAN, f64::NAN, f64::NAN]
    ];
    for degree in 0..=3 {
        for count in 3..=5 {
            let cfg = SplineTransformer {
                knots: SplineKnots::Quantile,
                missing_zeros: true,
                ..SplineTransformer::new(count, degree)
            };
            for fit in [
                cfg.fit(&x)?,
                cfg.fit_with_sample_weight(&x, &array![1., 1., 1., 1., 1.])?,
            ] {
                let h = count + degree - 1;
                let z = fit.transform(&q)?;
                assert_eq!(z.dim(), (4, 3 * h));
                assert_eq!(z, fit.transform_sparse(&q)?.to_dense());
                assert_eq!(z.row(1), z.row(2));
                for (i, row) in z.rows().into_iter().enumerate() {
                    for (j, block) in row.as_slice().unwrap().chunks(h).enumerate() {
                        let expected = f64::from(i != 3 && j != 2);
                        assert!((block.iter().sum::<f64>() - expected).abs() < 1e-12);
                    }
                }
                if degree == 1 && count == 3 {
                    assert_eq!(z.row(1).to_vec(), [0., 1., 0., 0., 1., 0., 0., 0., 0.]);
                }
            }
        }
    }
    Ok(())
}

#[test]
fn extrapolation_uses_the_nonempty_interval_before_dropping_bias() -> Result<()> {
    let x = array![[0., 0.], [1., 0.], [2., 0.], [2., 1.], [2., 2.]];
    let q = array![[2., 0.], [3., -1.]];
    for extrapolation in [Extrap::Linear, Extrap::Continue] {
        let fit = SplineTransformer {
            knots: SplineKnots::Quantile,
            include_bias: false,
            extrapolation,
            ..SplineTransformer::new(3, 1)
        }
        .fit(&x)?;
        let expected = array![[0., 1., 0., 1.], [-0.5, 1.5, 0., 1.5]];
        assert_eq!(fit.transform(&q)?, expected);
        assert_eq!(fit.transform_sparse(&q)?.to_dense(), expected);
    }
    Ok(())
}

#[test]
fn quadratic_basis_and_tangent_extension() -> Result<()> {
    let cfg = SplineTransformer {
        extrapolation: Extrap::Linear,
        ..SplineTransformer::new(3, 2)
    };
    let fit = cfg.fit(&array![[0.], [2.]])?;
    let query = array![[-1.], [0.], [0.5], [1.], [2.], [3.]];
    let z = fit.transform(&query)?;
    assert_eq!(
        z,
        array![
            [1.5, -0.5, 0., 0.],
            [0.5, 0.5, 0., 0.],
            [0.125, 0.75, 0.125, 0.],
            [0., 0.5, 0.5, 0.],
            [0., 0., 0.5, 0.5],
            [0., 0., -0.5, 1.5]
        ]
    );
    assert_eq!(fit.transform_sparse(&query)?.to_dense(), z);
    Ok(())
}

#[test]
fn linear_extension_uses_each_columns_own_end_intervals() -> Result<()> {
    let cfg = SplineTransformer {
        extrapolation: Extrap::Linear,
        knots: SplineKnots::Explicit(array![[0., 0.], [1., 3.], [2., 4.]]),
        ..SplineTransformer::new(3, 1)
    };
    let fit = cfg.fit(&array![[0., 0.], [2., 4.]])?;
    let z = fit.transform(&array![[3., -3.], [-1., 5.]])?;
    assert_eq!(
        z,
        array![[0., -1., 2., 2., -1., 0.], [2., -1., 0., 0., -1., 2.]]
    );
    Ok(())
}

#[test]
fn periodic_nonuniform_knots_wrap_without_duplicate_csr_indices() -> Result<()> {
    let cfg = SplineTransformer {
        knots: SplineKnots::Explicit(array![[0.], [3.], [8.], [24.]]),
        extrapolation: Extrap::Periodic,
        ..Default::default()
    };
    let query = Matrix::from_shape_fn((72, 1), |(i, _)| i as f64 - 24.);
    let fit = cfg.fit(&query)?;
    let z = fit.transform(&query)?;
    let csr = fit.transform_sparse(&query)?;
    assert_eq!(z, csr.to_dense());
    assert_eq!(z.ncols(), 3);
    for i in 0..72 {
        assert_eq!(z.row(i), z.row(i % 24));
        assert!((z.row(i).sum() - 1.).abs() < 1e-14);
        assert!(z.row(i).iter().all(|&v| v >= 0.));
    }
    Ok(())
}

#[test]
fn weighted_knots_missing_values_and_dropped_bias() -> Result<()> {
    let x = array![[-100., 5.], [0., 5.], [2., 5.], [4., f64::NAN], [9., 5.]];
    let cfg = SplineTransformer {
        knots: SplineKnots::Quantile,
        include_bias: false,
        missing_zeros: true,
        ..SplineTransformer::new(3, 1)
    };
    let fit = cfg.fit_with_sample_weight(&x, &array![0., 1., 4., 1., 1.])?;
    assert_eq!(fit.knots()[0], [-2., 0., 2., 9., 16.]);
    let z = fit.transform(&array![
        [0., 9.],
        [1., 5.],
        [2., 5.],
        [f64::NAN, 5.],
        [9., 5.]
    ])?;
    assert_eq!(
        z,
        array![
            [1., 0., 0., 0.],
            [0.5, 0.5, 0., 0.],
            [0., 1., 0., 0.],
            [0., 0., 0., 0.],
            [0., 0., 0., 0.]
        ]
    );
    Ok(())
}

#[test]
fn large_design_has_local_support_independent_of_width() -> Result<()> {
    let fit = SplineTransformer::new(100_001, 3).fit(&array![[0.], [1.]])?;
    let x = Matrix::from_shape_fn((25_000, 1), |(i, _)| (i as f64 + 0.125) / 25_000.);
    let sparse = fit.transform_sparse(&x)?;
    assert_eq!(sparse.shape(), (25_000, 100_003));
    assert_eq!(sparse.nnz(), 100_000);
    for i in 0..x.nrows() {
        assert!((sparse.row(i).map(|(_, v)| v).sum::<f64>() - 1.).abs() < 2e-14);
    }
    Ok(())
}

#[test]
fn reject_unordered_knots_and_disallowed_queries() -> Result<()> {
    let x = array![[0.], [1.]];
    let mut cfg = SplineTransformer {
        extrapolation: Extrap::Error,
        ..Default::default()
    };
    let fit = cfg.fit(&x)?;
    assert!(fit.transform(&array![[-0.1]]).is_err());
    assert!(fit.transform_sparse(&array![[f64::NAN]]).is_err());
    cfg.knots = SplineKnots::Explicit(array![[0.], [0.], [1.]]);
    assert!(cfg.fit(&x).is_err());
    cfg.knots = SplineKnots::Uniform;
    cfg.extrapolation = Extrap::Periodic;
    cfg.degree = cfg.n_knots;
    assert!(cfg.fit(&x).is_err());
    Ok(())
}
