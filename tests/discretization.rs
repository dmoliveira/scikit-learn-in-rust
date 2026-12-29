use sklearn_rust::{
    Matrix, Result, array,
    preprocessing::{BinStrategy, KBinsDiscretizer, QuantileMethod},
};

#[test]
fn virtual_indices_keep_percentile_rounding_and_right_hand_ties() -> Result<()> {
    for (method, bins, expected, edge) in [
        (
            QuantileMethod::Weibull,
            3,
            vec![0., 0., 1., 1., 2.],
            1.0000000000000004,
        ),
        (
            QuantileMethod::Hazen,
            6,
            vec![0., 1., 1., 2., 3., 3., 4., 4., 5.],
            1.,
        ),
    ] {
        let x = Matrix::from_shape_fn((expected.len(), 1), |(i, _)| i as f64);
        let mut cfg = KBinsDiscretizer::new(bins);
        cfg.quantile_method = method;
        let fit = cfg.fit(&x)?;
        assert_eq!(fit.bin_edges()[0][1], edge);
        assert_eq!(fit.transform(&x)?.column(0).to_vec(), expected);
        let q = array![[edge.next_down()], [edge], [edge.next_up()]];
        assert_eq!(fit.transform(&q)?, array![[0.], [1.], [1.]]);
        let hot = Matrix::from_shape_fn((3, bins), |(i, j)| f64::from(j == usize::from(i > 0)));
        assert_eq!(fit.transform_one_hot(&q)?, hot);
        assert_eq!(fit.transform_sparse(&q)?.to_dense(), hot);
    }
    Ok(())
}

#[test]
fn weighted_bin_endpoints_and_median_are_independent_of_mass_units() -> Result<()> {
    let x = array![
        [-1.],
        [0.],
        [1.],
        [2.],
        [3.],
        [4.],
        [5.],
        [100.],
        [101.],
        [102.],
        [103.],
        [104.],
        [105.],
        [999.]
    ];
    for scale in [1., 1. / 12., 1. / 16., f64::EPSILON, f64::from_bits(1)] {
        let mut w = x.column(0).mapv(|_| scale);
        w[0] = 0.;
        w[13] = 0.;
        let mut cfg = KBinsDiscretizer::new(2);
        let fit = cfg.fit_with_sample_weight(&x, &w)?;
        assert_eq!(fit.bin_edges()[0], [0., 52.5, 105.]);
        assert_eq!(fit.transform(&array![[60.]])?[[0, 0]], 1.);
        cfg.quantile_method = QuantileMethod::InvertedCdf;
        assert_eq!(
            cfg.fit_with_sample_weight(&x, &w)?.bin_edges()[0],
            [0., 5., 105.]
        );
    }
    Ok(())
}

#[test]
fn per_column_counts_endpoints_and_constant_blocks() -> Result<()> {
    let x = array![[0., 0., 1.], [1., 1., 1.], [2., 1., 1.], [3., 1., 1.]];
    let fit = KBinsDiscretizer::default().fit_with_options(&x, None, Some(&[2, 4, 3]))?;
    assert_eq!(fit.n_bins().collect::<Vec<_>>(), [2, 3, 1]);
    assert_eq!(fit.bin_edges()[1], [0., 0.5, 1., 1.]);
    let test = array![[-8., 0., 8.], [1.5, 0.5, 1.], [4., 1., -9.]];
    let codes = fit.transform(&test)?;
    assert_eq!(codes, array![[0., 0., 0.], [1., 1., 0.], [1., 2., 0.]]);
    let csr = fit.transform_sparse(&test)?;
    assert_eq!(csr.nnz(), test.len());
    assert_eq!(csr.to_dense(), fit.transform_one_hot(&test)?);
    let recovered = fit.inverse_one_hot(&csr)?;
    assert_eq!(recovered.column(0), array![0.75, 2.25, 2.25]);
    assert_eq!(recovered.column(1), array![0.25, 0.75, 1.]);
    assert!(recovered.column(2).iter().all(|v| v.is_nan()));
    Ok(())
}

#[test]
fn weights_move_quantiles_and_centroids_but_skip_zero_mass_extremes() -> Result<()> {
    let x = array![[-99.], [0.], [2.], [9.], [11.], [98.]];
    let w = array![0., 1., 3., 2., 2., 0.];
    let mut cfg = KBinsDiscretizer::new(2);
    for (strategy, boundary) in [
        (BinStrategy::Uniform, 5.5),
        (BinStrategy::Quantile, 5.5),
        (BinStrategy::KMeans, 5.75),
    ] {
        cfg.strategy = strategy;
        let fit = cfg.fit_with_sample_weight(&x, &w)?;
        assert_eq!(fit.bin_edges()[0], [0., boundary, 11.]);
        assert_eq!(fit.transform(&array![[boundary]])?[[0, 0]], 1.);
    }
    cfg.strategy = BinStrategy::Quantile;
    cfg.quantile_method = QuantileMethod::InvertedCdf;
    assert_eq!(
        cfg.fit_with_sample_weight(&x, &w)?.bin_edges()[0],
        [0., 2., 11.]
    );
    cfg.quantile_method = QuantileMethod::Linear;
    assert!(cfg.fit_with_sample_weight(&x, &w).is_err());
    Ok(())
}

#[test]
fn sampling_reuses_the_same_draws_for_all_features() -> Result<()> {
    let x = Matrix::from_shape_fn((1001, 2), |(i, j)| (i * (j + 1)) as f64);
    let cfg = KBinsDiscretizer {
        seed: 67,
        subsample: Some(37),
        ..KBinsDiscretizer::new(5)
    };
    let fit = cfg.fit(&x)?;
    assert_eq!(fit.bin_edges(), cfg.fit(&x)?.bin_edges());
    assert!(
        fit.bin_edges()[0]
            .iter()
            .zip(&fit.bin_edges()[1])
            .all(|(a, b)| 2. * a == *b)
    );
    Ok(())
}

#[test]
fn wide_sparse_indicators_decode_without_dense_expansion() -> Result<()> {
    let cfg = KBinsDiscretizer {
        strategy: BinStrategy::Uniform,
        ..KBinsDiscretizer::new(100_000)
    };
    let fit = cfg.fit(&array![[0., -1.], [1., 1.]])?;
    let query = Matrix::from_shape_fn((20_000, 2), |(i, _)| i as f64 / 20_000.);
    let z = fit.transform_sparse(&query)?;
    assert_eq!(z.shape(), (20_000, 200_000));
    assert_eq!(z.nnz(), 40_000);
    assert!(
        (fit.inverse_one_hot(&z)? - &query)
            .iter()
            .all(|v| v.abs() <= 1.01e-5)
    );
    Ok(())
}

#[test]
fn invalid_codes_weights_and_bin_counts_are_errors() -> Result<()> {
    let x = array![[1.], [2.]];
    let cfg = KBinsDiscretizer::new(2);
    assert!(cfg.fit_with_options(&x, None, Some(&[1])).is_err());
    assert!(cfg.fit_with_options(&x, None, Some(&[2, 3])).is_err());
    assert!(cfg.fit_with_sample_weight(&x, &array![0., 0.]).is_err());
    let fit = cfg.fit(&x)?;
    for v in [-1., 0.3, 2.] {
        assert!(fit.inverse_transform(&array![[v]]).is_err());
    }
    for v in [array![[0., 0.]], array![[1., 1.]], array![[0., 0.4]]] {
        assert!(fit.inverse_one_hot(&v).is_err());
    }
    Ok(())
}
