use sklearn_rust::{
    Matrix, Result, array,
    csr::{CsrMatrix, Features},
    preprocessing::{QuantileOutput, QuantileTransformer},
};

#[test]
fn averaged_jumps_ties_and_clipped_tails() -> Result<()> {
    let x = array![[1.], [2.], [2.], [2.], [3.], [4.], [6.], [10.], [f64::NAN]];
    let fit = QuantileTransformer::new(9).fit(&x)?;
    assert_eq!(
        fit.quantiles().column(0),
        array![1., 1.5, 2., 2., 2.5, 3.5, 5., 8., 10.]
    );
    let query = array![[-8.], [2.], [4.], [11.], [f64::NAN]];
    let z = fit.transform(&query)?;
    assert_eq!(z[[0, 0]], 0.);
    assert_eq!(z[[1, 0]], 2.5 / 8.);
    assert_eq!(z[[3, 0]], 1.);
    assert!(z[[4, 0]].is_nan());
    let inverse = fit.inverse_transform(&z)?;
    assert_eq!(inverse[[0, 0]], 1.);
    assert_eq!(inverse[[1, 0]], 2.);
    assert!((inverse[[2, 0]] - 4.).abs() < 1e-12);
    assert_eq!(inverse[[3, 0]], 10.);
    assert!(inverse[[4, 0]].is_nan());
    Ok(())
}

#[test]
fn inverse_uses_the_fitted_knots_when_a_product_rounds_up() -> Result<()> {
    let x = Matrix::from_shape_fn((11, 1), |(i, _)| if i < 3 { -1e15 } else { 0. });
    let model = QuantileTransformer::new(11).fit(&x)?;
    // The third knot is 3 * 0.1, one ULP above 0.3. But 0.3 * 10 rounds
    // to 3, so taking floor alone would put this query in the zero plateau.
    let knot = model.references()[3];
    assert_eq!(knot.next_down(), 0.3);
    let query = array![[0.3], [knot], [knot.next_up()]];
    let values = model.inverse_transform(&query)?;
    assert_eq!(values.column(0), array![-0.5551115123125783, 0., 0.]);
    Ok(())
}

#[test]
fn weighted_jumps_distinguish_exact_and_adjacent_masses() -> Result<()> {
    let cfg = QuantileTransformer::new(3);
    let x = array![[0.], [5.], [100.], [105.]];
    for scale in [1., 1. / 12., f64::MIN_POSITIVE, 2_f64.powi(1000)] {
        for (second, median) in [
            (scale.next_down(), 100.),
            (scale, 52.5),
            (scale.next_up(), 5.),
        ] {
            let fit = cfg.fit_with_sample_weight(&x, &array![scale, second, scale, scale])?;
            assert_eq!(fit.quantiles().column(0), array![0., median, 105.]);
        }
    }
    // A single subnormal moves the exact median to either side of a jump.
    let tiny = f64::from_bits(1);
    for (a, b, median) in [(tiny, 0., 5.), (0., tiny, 100.), (tiny, tiny, 52.5)] {
        let fit = cfg.fit_with_sample_weight(&x, &array![a, 1., 1., b])?;
        assert_eq!(fit.quantiles()[[1, 0]], median);
    }
    Ok(())
}

#[test]
fn weighted_landmarks_equal_integer_replication() -> Result<()> {
    let x = array![[-99., 1.], [1., 5.], [3., 6.], [9., 5.], [55., 55.]];
    let repeated = array![[1., 5.], [1., 5.], [3., 6.], [9., 5.]];
    let cfg = QuantileTransformer::new(17);
    let fit = cfg.fit_with_sample_weight(&x, &array![0., 2., 1., 1., 0.])?;
    assert_eq!(fit.quantiles(), cfg.fit(&repeated)?.quantiles());
    assert!(
        cfg.fit_with_sample_weight(&x, &array![1., -1., 1., 1., 1.])
            .is_err()
    );
    assert!(
        cfg.fit_with_sample_weight(&x, &array![0., 0., 0., 0., 0.])
            .is_err()
    );
    Ok(())
}

#[test]
fn normal_scores_are_finite_monotone_and_invertible_in_range() -> Result<()> {
    let cfg = QuantileTransformer {
        output_distribution: QuantileOutput::Normal,
        ..QuantileTransformer::new(5)
    };
    let x = array![[0.], [2.], [4.], [6.], [8.]];
    let fit = cfg.fit(&x)?;
    let z = fit.transform(&x)?;
    assert!(z.iter().all(|v| v.is_finite()) && z.iter().is_sorted());
    assert!((z[[0, 0]] + 5.19933758).abs() < 1e-7);
    assert!((z[[1, 0]] + 0.67448975).abs() < 1e-8);
    assert!((fit.inverse_transform(&z)? - x).mapv(f64::abs).sum() < 1e-8);
    Ok(())
}

#[test]
fn sparse_zeros_are_counted_without_becoming_stored_entries() -> Result<()> {
    let x = array![[0., 4.], [0., 0.], [0., 2.], [8., 0.]];
    let csr = Features::from(&x).to_csr()?;
    let cfg = QuantileTransformer::new(5);
    let fit = cfg.fit(&csr)?;
    assert_eq!(fit.quantiles(), cfg.fit(&x)?.quantiles());
    let stored = fit.transform_sparse(&csr)?;
    assert_eq!(stored.nnz(), csr.nnz());
    assert_eq!(stored.to_dense(), fit.transform(&x)?);
    let signed = CsrMatrix::new(
        (5, 1),
        vec![0, 0, 1, 2, 2, 3],
        vec![0; 3],
        vec![-4., 0., 7.],
    )?;
    assert!(cfg.fit(&signed).is_err());
    let ignore = QuantileTransformer {
        ignore_implicit_zeros: true,
        ..cfg
    }
    .fit(&signed)?;
    let z = ignore.transform_sparse(&signed)?;
    assert_eq!(z.nnz(), 3);
    assert_eq!(z.to_dense().column(0), array![0., 0., 0.5, 0., 1.]);
    assert_eq!(
        ignore.inverse_transform_sparse(&z)?.to_dense(),
        signed.to_dense()
    );
    Ok(())
}

#[test]
fn large_implicit_zero_runs_and_seeded_subsampling() -> Result<()> {
    let (n, p) = (100_000, 20_000);
    let csr = CsrMatrix::new(
        (n, p),
        (0..=n).collect(),
        (0..n).map(|i| i % p).collect(),
        vec![2.; n],
    )?;
    let fit = QuantileTransformer::new(7).fit(&csr)?;
    assert_eq!(fit.quantiles().sum(), 2. * p as f64);
    assert_eq!(fit.transform_sparse(&csr)?.nnz(), n);
    let data = Matrix::from_shape_fn((200, 2), |(i, j)| (i * (j + 1)) as f64);
    let cfg = QuantileTransformer {
        subsample: Some(20),
        seed: 17,
        ..QuantileTransformer::new(13)
    };
    let sampled = cfg.fit(&data)?;
    assert_eq!(
        sampled.quantiles().column(0).mapv(|v| 2. * v),
        sampled.quantiles().column(1)
    );
    assert_eq!(sampled.quantiles(), cfg.fit(&data)?.quantiles());
    Ok(())
}
