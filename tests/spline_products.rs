use rand::{Rng, SeedableRng, rngs::StdRng};
use sklearn_rust::{
    Matrix, Result, array,
    preprocessing::{SplineTransformer, row_tensor_product},
};

#[test]
fn rectangular_blocks_follow_right_index_first() -> Result<()> {
    let mut rng = StdRng::seed_from_u64(1076);
    for p in 1..=7 {
        for q in 1..=6 {
            let a = Matrix::from_shape_fn((13, p), |_| rng.random_range(-2.0..2.0));
            let b = Matrix::from_shape_fn((q, 13), |_| rng.random_range(-2.0..2.0)).reversed_axes();
            let actual = row_tensor_product(&a, &b)?;
            assert_eq!(actual.dim(), (13, p * q));
            for ((i, j), &v) in actual.indexed_iter() {
                assert_eq!(v, a[[i, j / q]] * b[[i, j % q]]);
            }
        }
    }
    Ok(())
}

#[test]
fn training_means_are_independent_of_query_batch() -> Result<()> {
    let train = array![[0., 0.], [0., 1.], [1., 0.], [1., 1.]];
    let cfg = SplineTransformer::new(2, 1);
    let fit = cfg.fit_interactions(&train, &[(0, 1)], true)?;
    let query = array![[0.75, 0.25]];
    let batch = array![[0., 1.], [0.75, 0.25], [0.5, 0.9]];
    let result = fit.transform(&batch)?;
    assert_eq!(result.row(0), array![-0.25, 0.25, 0.25, -0.25]);
    assert_eq!(result.row(1), array![-0.0625, 0.0625, 0.0625, -0.0625]);
    assert_eq!(result.row(1), fit.transform(&query)?.row(0));
    assert!(result.row(2).iter().all(|&v| v == 0.));
    let correlated = array![[0., 0.], [1., 1.]];
    let other = cfg.fit_interactions(&correlated, &[(0, 1)], true)?;
    assert_eq!(other.transform(&correlated)?.column(0).mean(), Some(0.25));
    Ok(())
}

#[test]
fn selected_order_matches_marginal_splines() -> Result<()> {
    let x = Matrix::from_shape_fn((23, 3), |(i, j)| ((i * (j + 3)) % 17) as f64);
    let pairs = [(2, 0), (1, 2), (0, 2)];
    for center in [true, false] {
        for include_bias in [true, false] {
            let mut cfg = SplineTransformer::new(5, 3);
            cfg.include_bias = include_bias;
            let basis = cfg.fit(&x)?.transform(&x)?;
            let k = basis.ncols() / 3;
            let fit = cfg.fit_interactions(&x, &pairs, center)?;
            assert_eq!(fit.n_features_out(), 3 * k * k);
            let out = fit.transform(&x)?;
            for ((i, j), &value) in out.indexed_iter() {
                let (a, b) = pairs[j / (k * k)];
                let column = |c| {
                    basis[[i, c]]
                        - if center {
                            basis.column(c).mean().unwrap()
                        } else {
                            0.
                        }
                };
                let expected = column(a * k + j / k % k) * column(b * k + j % k);
                assert!((value - expected).abs() < 1e-14);
            }
        }
    }
    Ok(())
}

#[test]
fn bad_shapes_indices_and_nonfinite_products() -> Result<()> {
    let x = array![[0., 0.], [1., 1.]];
    let cfg = SplineTransformer::new(2, 1);
    for pairs in [&[][..], &[(1, 1)], &[(2, 0)], &[(0, usize::MAX)]] {
        assert!(cfg.fit_interactions(&x, pairs, false).is_err());
    }
    assert!(
        SplineTransformer::new(usize::MAX / 32, 1)
            .fit_interactions(&x, &[(0, 1)], false)
            .is_err()
    );
    let fit = cfg.fit_interactions(&x, &[(0, 1)], true)?;
    assert!(fit.transform(&array![[1.]]).is_err());
    assert!(fit.transform(&array![[1., f64::NAN]]).is_err());
    assert!(row_tensor_product(&x, &array![[1.]]).is_err());
    assert!(row_tensor_product(&x, &Matrix::zeros((2, 0))).is_err());
    assert!(row_tensor_product(&array![[f64::MAX]], &array![[2.]]).is_err());
    assert!(row_tensor_product(&array![[0.]], &array![[f64::INFINITY]]).is_err());
    Ok(())
}
