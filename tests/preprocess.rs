use sklearn_rust::{
    csr::CsrMatrix,
    feature_selection::VarianceThreshold,
    impute::{SimpleImputer, Strategy},
};
use sklearn_rust::{preprocessing::*, *};

#[test]
fn learn_imputation_and_feature_mask_only_from_training_rows() -> Result<()> {
    let nan = f64::NAN;
    let x = array![[1., nan, 0.1], [2., nan, 0.1], [12., nan, 0.1]];
    let q = array![[nan, 99., 400.]];
    let imputer = SimpleImputer::new(Strategy::Median).fit(&x)?;
    let mask = VarianceThreshold(0.).fit(&imputer.transform(&x)?)?;
    assert_eq!(mask.transform(&imputer.transform(&q)?)?, array![[2.]]);
    assert!(VarianceThreshold(0.).fit(&Matrix::ones((10, 2))).is_err());
    assert!(imputer.transform(&array![[nan]]).is_err());
    Ok(())
}

#[test]
fn normalize_extremes_without_overflow() -> Result<()> {
    let v = array![[3e300, 4e300], [3e-300, 4e-300], [0., 0.]];
    let normalized = Normalizer(Norm::L2).transform(&v)?;
    assert!(
        (normalized - array![[0.6, 0.8], [0.6, 0.8], [0., 0.]])
            .mapv(f64::abs)
            .sum()
            < 1e-12
    );
    assert_eq!(
        Binarizer(1.).transform(&array![[-1., 1., 2.]])?,
        array![[0., 0., 1.]]
    );
    Ok(())
}

#[test]
fn sparse_row_transforms_skip_implicit_zeros() -> Result<()> {
    let x = CsrMatrix::new(
        (4, 100_000_000),
        vec![0, 2, 2, 4, 5],
        vec![1, 99_999_999, 2, 3, 0],
        vec![3e300, -4e300, 3e-300, 4e-300, 0.],
    )?;
    for (norm, first, second) in [
        (Norm::L1, 3. / 7., 4. / 7.),
        (Norm::L2, 0.6, 0.8),
        (Norm::Max, 0.75, 1.),
    ] {
        let out = Normalizer(norm).transform_sparse(&x);
        assert_eq!(out.shape(), x.shape());
        let (offsets, indices, values) = out.into_parts();
        assert_eq!(offsets, [0, 2, 2, 4, 5]);
        assert_eq!(indices, [1, 99_999_999, 2, 3, 0]);
        for (actual, expected) in values.iter().zip([first, -second, first, second, 0.]) {
            assert!((actual - expected).abs() < 1e-15);
        }
    }
    let mask = Binarizer(3e-300).transform_sparse(&x)?;
    assert_eq!(mask.shape(), x.shape());
    assert_eq!(
        mask.into_parts(),
        (vec![0, 1, 1, 2, 2], vec![1, 3], vec![1., 1.])
    );
    for threshold in [-1., f64::NAN, f64::INFINITY] {
        assert!(Binarizer(threshold).transform_sparse(&x).is_err());
    }
    Ok(())
}

#[test]
fn extrema_merge_and_round_trip_outside_training_range() -> Result<()> {
    let x = array![[-1., 0.], [1., 0.]];
    let mut range = MinMaxScaler::fit(&x)?;
    let mut abs = MaxAbsScaler::fit(&x)?;
    let more = array![[3., 0.]];
    range.partial_fit(&more)?;
    abs.partial_fit(&more)?;
    let q = array![[5., 2.]];
    assert_eq!(range.transform(&q)?, array![[1.5, 2.]]);
    assert_eq!(abs.transform(&q)?, array![[5. / 3., 2.]]);
    assert_eq!(range.inverse_transform(&range.transform(&q)?)?, q);
    assert_eq!(abs.inverse_transform(&abs.transform(&q)?)?, q);
    assert!(range.partial_fit(&array![[f64::INFINITY, 4.]]).is_err());
    assert_eq!(range.data_max(), &array![3., 0.]);
    Ok(())
}

#[test]
fn max_abs_merges_stored_and_implicit_zeros_without_changing_sparsity() -> Result<()> {
    let x = CsrMatrix::new(
        (3, 4),
        vec![0, 2, 2, 4],
        vec![0, 2, 0, 3],
        vec![-4., 0., 2., 1e-18],
    )?;
    let mut fit = MaxAbsScaler::fit(&x)?;
    assert_eq!(fit.max_abs(), &array![4., 0., 0., 1e-18]);
    assert_eq!(fit.scale(), &array![4., 1., 1., 1.]);
    let z = fit.transform_sparse(&x)?;
    assert_eq!(z.to_dense(), fit.transform(&x.to_dense())?);
    assert_eq!(
        fit.inverse_transform_sparse(&z)?.into_parts(),
        x.clone().into_parts()
    );
    let next = array![[3., -0.5, 0.25, 0.]];
    let mut reversed = MaxAbsScaler::fit(&next)?;
    reversed.partial_fit(&x)?;
    fit.partial_fit(&next)?;
    assert_eq!(fit.max_abs(), reversed.max_abs());
    assert_eq!(fit.scale(), &array![4., 0.5, 0.25, 1.]);
    let wrong = CsrMatrix::new((1, 1), vec![0, 1], vec![0], vec![9.])?;
    assert!(fit.partial_fit(&wrong).is_err());
    assert!(fit.transform_sparse(&wrong).is_err());
    assert_eq!(fit.max_abs(), reversed.max_abs());
    Ok(())
}

#[test]
fn max_abs_rejects_unrepresentable_sparse_results_and_widths() -> Result<()> {
    let huge = CsrMatrix::new((1, usize::MAX), vec![0, 0], vec![], vec![])?;
    assert!(MaxAbsScaler::fit(&huge).is_err());
    let max = CsrMatrix::new((1, 1), vec![0, 1], vec![0], vec![f64::MAX])?;
    assert!(
        MaxAbsScaler::fit(&array![[0.5]])?
            .transform_sparse(&max)
            .is_err()
    );
    assert!(
        MaxAbsScaler::fit(&array![[2.]])?
            .inverse_transform_sparse(&max)
            .is_err()
    );
    Ok(())
}

#[test]
fn an_absent_row_prevents_an_all_missing_sparse_column() -> Result<()> {
    // Column 0: entirely missing. Column 1: one implicit zero. Column 2:
    // one explicit zero. Only the last column has a nonzero observation.
    let na = f64::NAN;
    let x = CsrMatrix::with_missing(
        (2, 4),
        vec![0, 4, 7],
        vec![0, 1, 2, 3, 0, 2, 3],
        vec![na, na, na, na, na, 0., -4.],
    )?;
    let mut model = MaxAbsScaler::fit_sparse(&x)?;
    assert!(model.scale()[0].is_nan());
    assert_eq!(&model.max_abs().as_slice().unwrap()[1..], &[0., 0., 4.]);
    let y = model.transform_sparse(&x)?;
    assert!(y.row(0).all(|(_, v)| v.is_nan()));
    assert_eq!(y.row(1).skip(1).collect::<Vec<_>>(), [(2, 0.), (3, -1.)]);
    model.partial_fit(&array![[7., 2., 3., 1.]])?;
    assert!(model.scale()[0].is_nan());
    assert_eq!(&model.scale().as_slice().unwrap()[1..], &[2., 3., 4.]);

    // A computed NaN may not escape in the finite-only CSR type.
    let observed = CsrMatrix::new((1, 4), vec![0, 1], vec![0], vec![0.])?;
    assert!(model.transform_sparse(&observed).is_err());
    let probe = CsrMatrix::with_missing((2, 4), vec![0, 1, 1], vec![0], vec![0.])?;
    let z = model.transform_sparse(&probe)?;
    assert!(z.row(0).next().unwrap().1.is_nan());
    assert_eq!(z.row(1).count(), 0);
    Ok(())
}

#[test]
fn scalers_skip_missing_rows_but_keep_an_undefined_batch_statistic() -> Result<()> {
    let na = f64::NAN;
    let x = array![[na, 0., na], [-3., na, na], [1., 0., na]];
    let mut range = MinMaxScaler::fit(&x)?;
    let mut abs = MaxAbsScaler::fit(&x)?;
    let robust = RobustScaler::fit(&x)?;
    assert_eq!(range.scale()[0], 0.25);
    assert_eq!(abs.scale()[0], 3.);
    assert_eq!(robust.center()[0], -1.);
    assert_eq!(robust.scale()[0], 2.);
    for z in [
        range.transform(&x)?,
        abs.transform(&x)?,
        robust.transform(&x)?,
    ] {
        assert!(z[[0, 0]].is_nan() && z[[1, 1]].is_nan());
        assert!(z.column(2).iter().all(|v| v.is_nan()));
    }
    let next = array![[5., na, 3.]];
    range.partial_fit(&next)?;
    abs.partial_fit(&next)?;
    assert_eq!(range.scale()[0], 0.125);
    assert_eq!(abs.scale()[0], 5.);
    for j in [1, 2] {
        assert!(range.data_min()[j].is_nan() && range.data_max()[j].is_nan());
        assert!(abs.max_abs()[j].is_nan());
    }
    Ok(())
}

#[test]
fn robust_scaling_interpolates_between_order_statistics() -> Result<()> {
    let x = array![[11., 5.], [1., 5.], [3., 5.], [5., 5.]];
    let fit = RobustScaler::fit(&x)?;
    assert_eq!(fit.center(), &array![4., 5.]);
    assert_eq!(fit.scale(), &array![4., 1.]);
    assert_eq!(fit.inverse_transform(&fit.transform(&x)?)?, x);
    Ok(())
}
