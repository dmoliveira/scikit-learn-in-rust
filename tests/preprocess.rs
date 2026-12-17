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
    assert_eq!(imputer.retained_features(), [0, 2]);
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
fn individually_invisible_terms_can_change_a_whole_row_norm() -> Result<()> {
    use sklearn_rust::feature_extraction::{TfidfOptions, TfidfTransformer};

    let n = 1 << 14;
    let total = 1. + n as f64 * 2_f64.powi(-54);
    for (norm, tail, divisor) in [
        (Norm::L1, 2_f64.powi(-54), total),
        (Norm::L2, 2_f64.powi(-27), total.sqrt()),
    ] {
        let mut x = Matrix::from_elem((2, n + 1), tail);
        x[[0, 0]] = 1.;
        x[[1, n]] = 1.;
        let expected = &x / divisor;
        assert_eq!(Normalizer(norm).transform(&x)?, expected);
        // All terms occur in every document, so every IDF is exactly one.
        let csr = csr::Features::Dense(&x).to_csr()?;
        for smooth_idf in [true, false] {
            let model = TfidfTransformer::fit_with_options(
                &csr,
                TfidfOptions {
                    norm: Some(norm),
                    smooth_idf,
                    ..Default::default()
                },
            )?;
            assert_eq!(model.transform_sparse(&csr)?.to_dense(), expected);
        }
    }
    Ok(())
}

#[test]
fn sparse_row_transforms_preserve_gaps_and_threshold_ties() -> Result<()> {
    let small = f64::from_bits(1);
    let x = CsrMatrix::new(
        (6, 7),
        vec![0, 0, 3, 3, 5, 8, 9],
        vec![0, 2, 5, 1, 6, 2, 4, 5, 3],
        vec![
            -f64::MAX,
            0.,
            f64::MAX,
            small,
            -small,
            1.,
            1_f64.next_up(),
            1_f64.next_down(),
            -0.,
        ],
    )?;
    for norm in [Norm::L1, Norm::L2, Norm::Max] {
        let step = Normalizer(norm);
        let result = step.transform_sparse(&x);
        assert_eq!(result.nnz(), x.nnz());
        assert_eq!(result.to_dense(), step.transform(&x.to_dense())?);
        assert!(result.row(5).next().unwrap().1.is_sign_negative());
    }
    for threshold in [-0., small, 1., f64::MAX] {
        let step = Binarizer(threshold);
        let result = step.transform_sparse(&x)?;
        assert_eq!(result.to_dense(), step.transform(&x.to_dense())?);
        assert!(result.into_parts().2.iter().all(|&v| v == 1.));
    }
    let (offsets, indices, _) = Binarizer(1.).transform_sparse(&x)?.into_parts();
    assert_eq!(offsets, [0, 0, 1, 1, 1, 2, 2]);
    assert_eq!(indices, [5, 4]);
    for threshold in [-small, f64::INFINITY, f64::NAN] {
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
fn clipping_forgets_how_far_a_reading_passed_the_endpoint() -> Result<()> {
    let mut fit = MinMaxScaler::fit_with_range(&array![[10.], [14.]], (-1., 1.))?;
    let held = array![[16.], [20.]];
    assert_eq!(fit.transform(&held)?, array![[2.], [4.]]);
    let clipped = fit.transform_with(&held, Some(fit.feature_range()))?;
    assert_eq!(clipped, array![[1.], [1.]]);
    assert_eq!(fit.inverse_transform(&clipped)?, array![[14.], [14.]]);
    // The inverse is affine, even outside the display interval.
    assert_eq!(fit.inverse_transform(&array![[2.], [4.]])?, held);
    fit.partial_fit(&array![[18.]])?;
    assert_eq!(
        fit.transform_with(&held, Some((-1., 1.)))?,
        array![[0.5], [1.]]
    );
    for bad in [(1., 1.), (2., 0.), (f64::NAN, 1.), (-f64::MAX, f64::MAX)] {
        assert!(fit.partial_fit_with_range(&array![[-10.]], bad).is_err());
        assert!(fit.transform_with(&held, Some(bad)).is_err());
    }
    assert_eq!(fit.data_min(), &array![10.]);
    assert_eq!(fit.offset(), &array![-3.5]);
    Ok(())
}

#[test]
fn column_order_does_not_change_the_map_or_fill_a_missing_column() -> Result<()> {
    let na = f64::NAN;
    let training = array![[na, 10., 3.], [na, 14., na], [na, 11., 3.]];
    let held = array![[0., 16., 4.], [1., 11., na], [2., 9., 2.]];
    let columns = |x: &Matrix| {
        Matrix::from_shape_fn((x.ncols(), x.nrows()), |(j, i)| x[[i, j]]).reversed_axes()
    };
    let mut rows = MinMaxScaler::fit_with_range(&training, (-1., 1.))?;
    let mut packed = MinMaxScaler::fit_with_range(&columns(&training), (-1., 1.))?;
    let next = array![[5., 18., 3.], [6., 12., 5.]];
    rows.partial_fit(&next)?;
    packed.partial_fit(&columns(&next))?;
    for clip in [None, Some((-1., 1.))] {
        let a = rows.transform_with(&held, clip)?;
        let b = packed.transform_with(&columns(&held), clip)?;
        assert_eq!(b.strides()[0], 1);
        assert!(b.column(0).iter().all(|v| v.is_nan()));
        for (r, c) in [
            (&a, &b),
            (&rows.inverse_transform(&a)?, &packed.inverse_transform(&b)?),
        ] {
            assert!(
                r.iter()
                    .zip(c)
                    .all(|(x, y)| x == y || x.is_nan() && y.is_nan())
            );
        }
    }
    Ok(())
}

#[test]
fn clipping_packed_and_strided_rows_preserves_endpoint_bits_and_missing_values() -> Result<()> {
    let mut training = Matrix::zeros((2, 33));
    training.row_mut(1).fill(1.);
    training.column_mut(1).assign(&array![1e15, 1e15 + 3.]);
    training.column_mut(2).fill(f64::NAN);
    training[[1, 32]] = 0.5;
    let fit = MinMaxScaler::fit_with_range(&training, (-0., 1.))?;
    let mut held = Matrix::from_shape_fn((5, 33), |(i, j)| {
        [0., 1_f64.next_down(), 1., 1_f64.next_up(), f64::NAN][(i + j) % 5]
    });
    held[[0, 0]] = -0.;
    held[[0, 1]] = 1e15 + 1.;
    held[[0, 32]] = f64::MAX;
    // Two passes give an independent check on the packed loop, including
    // saturation of an overflowing product in the last column.
    let expected = fit.transform(&held)?.mapv(|v| v.clamp(0., 1.));
    assert_eq!(expected[[0, 0]].to_bits(), (-0_f64).to_bits());
    assert_eq!(expected[[0, 1]], 0.3125);
    assert!(expected.column(2).iter().all(|v| v.is_nan()));
    assert_eq!(expected[[0, 32]], 1.);
    let mut padded = Matrix::from_elem((5, 66), f64::INFINITY);
    padded.slice_mut(ndarray::s![..;-1, ..;2]).assign(&held);
    for x in [held, padded.slice_move(ndarray::s![..;-1, ..;2])] {
        let actual = fit.transform_with(&x, Some((0., 1.)))?;
        for (&v, &want) in actual.iter().zip(&expected) {
            assert!(v.to_bits() == want.to_bits() || v.is_nan() && want.is_nan());
        }
    }
    for bad in [
        Matrix::zeros((1, 32)),
        Matrix::from_elem((1, 33), f64::INFINITY),
    ] {
        assert!(fit.transform_with(&bad, Some((0., 1.))).is_err());
    }
    Ok(())
}

#[test]
fn clipping_sparse_readings_preserves_stored_zeros_gaps_and_signs() -> Result<()> {
    let fit = MaxAbsScaler::fit(&array![[3., 0., -2.]])?;
    let held = CsrMatrix::with_missing(
        (3, 3),
        vec![0, 3, 3, 5],
        vec![0, 1, 2, 0, 2],
        vec![-6., -0., f64::NAN, 1., 7.],
    )?;
    let clipped = fit.transform_sparse_with(&held, true)?;
    let recovered = fit.inverse_transform_sparse(&clipped)?.to_dense();
    assert_eq!(recovered[[0, 0]], -3.);
    assert!(recovered[[0, 2]].is_nan());
    assert_eq!(recovered[[2, 2]], 2.);
    let (offsets, indices, data) = clipped.into_parts();
    assert_eq!(offsets, [0, 3, 3, 5]);
    assert_eq!(indices, [0, 1, 2, 0, 2]);
    assert_eq!(data[1].to_bits(), (-0_f64).to_bits());
    assert_eq!(data[3..], [1. / 3., 1.]);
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
