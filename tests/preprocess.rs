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
    assert!(range.partial_fit(&array![[f64::NAN, 4.]]).is_err());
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
fn robust_scaling_interpolates_between_order_statistics() -> Result<()> {
    let x = array![[11., 5.], [1., 5.], [3., 5.], [5., 5.]];
    let fit = RobustScaler::fit(&x)?;
    assert_eq!(fit.center(), &array![4., 5.]);
    assert_eq!(fit.scale(), &array![4., 1.]);
    assert_eq!(fit.inverse_transform(&fit.transform(&x)?)?, x);
    Ok(())
}
