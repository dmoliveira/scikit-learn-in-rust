use sklearn_rust::{
    Matrix, Result, array,
    csr::{CsrMatrix, Features},
    random_projection::{
        GaussianRandomProjection, SparseRandomProjection, johnson_lindenstrauss_min_dim,
    },
};

#[test]
fn automatic_dimension_is_checked_against_observations_and_width() -> Result<()> {
    assert_eq!(johnson_lindenstrauss_min_dim(1_000_000, 0.5)?, 663);
    assert_eq!(johnson_lindenstrauss_min_dim(1_000_000, 0.1)?, 11_841);
    assert!(johnson_lindenstrauss_min_dim(0, 0.1).is_err());
    assert!(johnson_lindenstrauss_min_dim(10, 1.).is_err());
    assert!(johnson_lindenstrauss_min_dim(10, 1e-250).is_err());
    let x = Matrix::zeros((9, 512));
    let fit = SparseRandomProjection {
        eps: 0.5,
        ..Default::default()
    }
    .fit(&x)?;
    assert_eq!(fit.n_components(), 105);
    assert!(GaussianRandomProjection::default().fit(&x).is_err());
    assert!(GaussianRandomProjection::new(0).fit(&x).is_err());
    assert!(
        SparseRandomProjection {
            density: Some(f64::NAN),
            ..SparseRandomProjection::new(3)
        }
        .fit(&x)
        .is_err()
    );
    Ok(())
}

#[test]
fn dense_sparse_and_reconstructed_coordinates_agree() -> Result<()> {
    let x = Matrix::from_shape_fn((31, 23), |(i, j)| {
        if (i + 2 * j) % 5 == 0 {
            (i as f64 - 3.) / (j + 1) as f64
        } else {
            0.
        }
    });
    let csr = Features::from(&x).to_csr()?;
    for model in [
        GaussianRandomProjection::new(9).fit(&csr)?,
        SparseRandomProjection::new(9).fit(&x)?,
        SparseRandomProjection {
            density: Some(1.),
            ..SparseRandomProjection::new(9)
        }
        .fit(&csr)?,
    ] {
        let z = model.transform(&x)?;
        let sparse = model.transform(&csr)?;
        assert!((&z - &sparse).iter().all(|v| v.abs() < 1e-12));
        if let Features::Sparse(_) = model.components() {
            let output = model.transform_sparse(&csr)?;
            assert_eq!(sparse, output.to_dense());
        }
        let rebuilt = model.inverse_transform(&Features::from(&z).to_csr()?)?;
        let again = model.transform(&rebuilt)?;
        assert!((&z - &again).iter().all(|v| v.abs() < 1e-10));
        assert!(rebuilt.iter().zip(&x).any(|(a, b)| (a - b).abs() > 1e-3));
        assert!(model.transform(&z).is_err());
        assert!(model.inverse_transform(&x).is_err());
    }
    Ok(())
}

#[test]
fn rounded_axes_replace_cached_columns_and_inverse() -> Result<()> {
    let eye = Matrix::eye(17);
    let csr = Features::from(&eye).to_csr()?;
    for fit in [
        GaussianRandomProjection::new(5).fit(&eye)?,
        SparseRandomProjection::new(5).fit(&csr)?,
    ] {
        let original = fit.transform(&csr)?;
        let old_inverse = fit.inverse_components()?.clone();
        let rounded = fit.into_f32_components()?;
        let expected = original.mapv(|v| f64::from(v as f32));
        assert_ne!(expected, original);
        assert_eq!(rounded.transform(&csr)?, expected);
        assert_eq!(rounded.transform(&eye)?, expected);
        if let Features::Sparse(_) = rounded.components() {
            assert_eq!(rounded.transform_sparse(&csr)?.to_dense(), expected);
        }
        let inverse = rounded.inverse_components()?;
        assert_ne!(inverse, &old_inverse);
        assert!(inverse.iter().all(|&v| v == f64::from(v as f32)));
        let reconstructed = rounded.inverse_transform(&expected)?;
        let again = rounded.transform(&reconstructed)?;
        assert!((&again - &expected).iter().all(|v| v.abs() < 1e-6));
    }
    Ok(())
}

#[test]
fn sparse_index_scales_with_draws_even_for_a_billion_columns() -> Result<()> {
    let p = 1_000_000_000;
    let raw = CsrMatrix::new((2, p), vec![0, 0, 1], vec![100], vec![1.])?;
    let cfg = SparseRandomProjection {
        density: Some(1e-7),
        seed: 19,
        ..SparseRandomProjection::new(64)
    };
    let fit = cfg.fit(&raw)?;
    let Features::Sparse(axes) = fit.components() else {
        panic!("expected CSR")
    };
    assert!((5_000..8_000).contains(&axes.nnz()));
    let (j, w) = axes.row(0).next().unwrap();
    let query = CsrMatrix::new((2, p), vec![0, 0, 1], vec![j], vec![3.])?;
    let z = fit.transform_sparse(&query)?;
    assert_eq!(z.row(0).count(), 0);
    assert_eq!(z.row(1).next(), Some((0, 3. * w)));
    assert_eq!(z.to_dense(), fit.transform(&query)?);
    Ok(())
}

#[test]
fn zero_rank_map_and_exact_cancellation_are_well_defined() -> Result<()> {
    let x = array![[2., -3., 4.]];
    let zero = SparseRandomProjection {
        density: Some(1e-14),
        ..SparseRandomProjection::new(2)
    }
    .fit(&x)?;
    assert_eq!(zero.inverse_components()?, &Matrix::zeros((3, 2)));
    assert_eq!(
        zero.inverse_transform(&array![[1., 2.]])?,
        Matrix::zeros((1, 3))
    );
    let fit = SparseRandomProjection {
        density: Some(0.999),
        ..SparseRandomProjection::new(1)
    }
    .fit(&x)?;
    let Features::Sparse(axes) = fit.components() else {
        panic!("expected CSR")
    };
    let mut first = axes.row(0);
    let (i, a) = first.next().unwrap();
    let (j, b) = first.next().unwrap();
    let row = CsrMatrix::new((1, 3), vec![0, 2], vec![i, j], vec![b, -a])?;
    assert_eq!(fit.transform_sparse(&row)?.nnz(), 0);
    Ok(())
}
