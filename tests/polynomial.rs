use sklearn_rust::{
    Result, array,
    csr::{CsrMatrix, Features},
    preprocessing::*,
};

#[test]
fn ordered_terms_and_exponents_agree() -> Result<()> {
    let x = array![[2., 3.], [1., -1.]];
    let poly = PolynomialFeatures::default().fit(&x)?;
    assert_eq!(
        poly.feature_names(None)?,
        ["1", "x0", "x1", "x0^2", "x0 x1", "x1^2"]
    );
    assert!(poly.feature_names(Some(&["a".into()])).is_err());
    assert_eq!(
        poly.transform(&x)?,
        array![[1., 2., 3., 4., 6., 9.], [1., 1., -1., 1., -1., 1.]]
    );
    assert_eq!(
        poly.powers()?,
        array![[0, 0], [1, 0], [0, 1], [2, 0], [1, 1], [0, 2]]
    );
    assert_eq!(
        PolynomialFeatures::new(0).fit(&x)?.transform(&x)?,
        array![[1.], [1.]]
    );
    Ok(())
}

#[test]
fn names_group_repeated_indices_not_repeated_labels() -> Result<()> {
    let fit = PolynomialFeatures {
        min_degree: 3,
        include_bias: false,
        ..PolynomialFeatures::new(3)
    }
    .fit(&array![[2., 3.]])?;
    assert_eq!(
        fit.feature_names(Some(&["a".into(), "a".into()]))?,
        ["a^3", "a^2 a", "a a^2", "a^3"]
    );
    Ok(())
}

#[test]
fn sparse_combinatorial_ranks_equal_dense_expansion() -> Result<()> {
    let x = array![
        [0., -2., 0., 0., 3.],
        [1., 0., 2., 3., 0.],
        [0., 0., 0., 0., 0.]
    ];
    let sparse = Features::Dense(&x).to_csr()?;
    for degree in 1..=6 {
        for interaction_only in [true, false] {
            let fit = PolynomialFeatures {
                degree,
                min_degree: degree.min(2),
                interaction_only,
                include_bias: degree % 2 == 0,
            }
            .fit(&sparse)?;
            assert_eq!(
                fit.transform_sparse(&sparse)?.to_dense(),
                fit.transform(&x)?
            );
        }
    }
    Ok(())
}

#[test]
#[cfg(target_pointer_width = "64")]
fn huge_sparse_expansion_does_not_allocate_by_output_width() -> Result<()> {
    let x = CsrMatrix::new((1, 100_000), vec![0, 2], vec![0, 99_999], vec![2., 3.])?;
    let fit = PolynomialFeatures::default().fit(&x)?;
    assert_eq!(fit.n_features_out(), 5_000_150_001);
    let z = fit.transform_sparse(&x)?;
    assert_eq!(z.nnz(), 6);
    assert_eq!(z.row(0).last(), Some((5_000_150_000, 9.)));
    assert!(PolynomialFeatures::new(10).fit(&x).is_err());
    // This plan fits, but even the string headers would overflow isize.
    let wide = CsrMatrix::new((1, 1_500_000_000), vec![0, 0], vec![], vec![])?;
    let fit = PolynomialFeatures::default().fit(&wide)?;
    assert!(fit.feature_names(None).is_err());
    assert_eq!(fit.transform_sparse(&wide)?.nnz(), 1);
    assert_eq!(
        PolynomialFeatures::new(0).fit(&wide)?.feature_names(None)?,
        ["1"]
    );
    Ok(())
}

#[test]
fn custom_functions_validate_inverse_and_schema() -> Result<()> {
    let x = array![[0., 1.], [2., 3.]];
    let transform = FunctionTransformer::new(|x| Ok(x.mapv(f64::ln_1p)))
        .with_inverse(|z| Ok(z.mapv(f64::exp_m1)))
        .fit(&x)?;
    let roundtrip = transform.inverse_transform(&transform.transform(&x)?)?;
    assert!((&roundtrip - &x).iter().all(|v| v.abs() < 1e-12));
    assert!(transform.transform(&array![[1.]]).is_err());
    assert!(
        FunctionTransformer::new(|x| Ok(x + 1.))
            .with_inverse(|z| Ok(z + 1.))
            .fit(&x)
            .is_err()
    );
    Ok(())
}

#[test]
fn inverse_probe_checks_only_the_selected_rows_and_requires_the_full_shape() {
    use sklearn_rust::Matrix;

    for n in 1..=401 {
        let x = Matrix::from_shape_fn((n, 2), |(i, _)| i as f64);
        // Smallest stride that needs no more than 100 probes.
        let step = (1..).find(|step| step * 100 >= n).unwrap();
        let ids: Vec<_> = (0..n).filter(|i| i % step == 0).collect();
        for changed in [0, 1, n / 2, n - 1, n] {
            let fit = FunctionTransformer::new(|sample| {
                assert_eq!(sample.nrows(), ids.len());
                assert!(sample.nrows() <= 100);
                let seen: Vec<_> = sample.column(0).iter().map(|&x| x as usize).collect();
                assert_eq!(seen, ids);
                Ok(sample.clone())
            })
            .with_inverse(|z| {
                let mut restored = z.clone();
                for mut row in restored.rows_mut() {
                    if row[0] == changed as f64 {
                        row[1] += 1.;
                    }
                }
                Ok(restored)
            })
            .fit(&x);
            assert_eq!(fit.is_err(), ids.contains(&changed));
        }
        assert!(
            FunctionTransformer::new(|sample| Ok(sample.clone()))
                .with_inverse(|z| Ok(Matrix::zeros((z.nrows(), 1))))
                .fit(&x)
                .is_err()
        );
    }
}
