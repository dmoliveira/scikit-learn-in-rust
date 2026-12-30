use sklearn_rust::{
    Matrix, Result, array,
    csr::CsrMatrix,
    impute::{KNNImputer, MissingIndicator, SimpleImputer, Strategy},
    linear_model::RidgeClassifier,
};

const NA: f64 = f64::NAN;

#[test]
fn simple_marker_ignores_gaps_but_counts_implicit_and_explicit_zeros() -> Result<()> {
    let train = CsrMatrix::new(
        (4, 4),
        vec![0, 4, 7, 10, 13],
        vec![0, 1, 2, 3, 1, 2, 3, 0, 2, 3, 1, 2, 3],
        vec![0., -9., -9., 1., 2., -9., -9., 3., -9., 4., 7., -9., -9.],
    )?;
    let query = CsrMatrix::new(
        (2, 4),
        vec![0, 4, 5],
        vec![0, 1, 2, 3, 2],
        vec![-9., -9., 33., -9., -9.],
    )?;
    let x = train.to_dense();
    let strided = x.t().as_standard_layout().into_owned().reversed_axes();
    assert!(strided.as_slice().is_none());
    for (strategy, a, b, empty, d) in [
        (Strategy::Mean, 0.75, 3., 0., 2.5),
        (Strategy::Median, 0., 2., 0., 2.5),
        (Strategy::MostFrequent, 0., 0., 0., 1.),
        (Strategy::Constant(-2.), -2., -2., -2., -2.),
    ] {
        for keep_empty_features in [false, true] {
            let rule = SimpleImputer {
                strategy,
                keep_empty_features,
            };
            for fit in [
                rule.fit_with_marker(&x, -9., true)?,
                rule.fit_with_marker(&strided, -9., true)?,
                rule.fit_sparse_with_marker(&train, -9., true)?,
            ] {
                assert_eq!(fit.missing_value(), -9.);
                assert_eq!(fit.indicator_features(), [1, 2, 3]);
                let flags = fit.indicator().unwrap();
                assert_eq!(flags.missing_value(), -9.);
                assert_eq!(
                    flags.transform_sparse(&query)?.to_dense(),
                    array![[1., 0., 1.], [0., 1., 0.]]
                );
                let expected = if keep_empty_features {
                    assert_eq!(fit.statistics()[2], empty);
                    array![[a, b, 33., d, 1., 0., 1.], [0., 0., empty, 0., 0., 1., 0.]]
                } else {
                    assert!(fit.statistics()[2].is_nan());
                    array![[a, b, d, 1., 0., 1.], [0., 0., 0., 0., 1., 0.]]
                };
                assert_eq!(fit.transform_sparse(&query)?.to_dense(), expected);
                assert_eq!(fit.transform(&query.to_dense())?, expected);
            }
        }
    }
    Ok(())
}

#[test]
fn modes_combine_signed_and_implicit_zeros_and_choose_the_smallest_tie() -> Result<()> {
    // In each of the first two columns, a stored -0. and an absent zero
    // tie with two copies of a nonzero value. The last column has no gaps.
    let x = CsrMatrix::with_missing(
        (5, 3),
        vec![0, 3, 4, 7, 10, 13],
        vec![0, 1, 2, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2],
        vec![-0., -0., 3., 7., -2., 2., 7., -2., 2., 4., NA, NA, 1.],
    )?;
    let rule = SimpleImputer::new(Strategy::MostFrequent);
    for fit in [rule.fit_sparse(&x)?, rule.fit(&x.to_dense())?] {
        assert_eq!(fit.statistics(), &array![-2., 0., 7.]);
        assert_eq!(fit.transform(&array![[NA, NA, NA]])?, array![[-2., 0., 7.]]);
    }
    for fill in [NA, f64::INFINITY, f64::NEG_INFINITY] {
        let rule = SimpleImputer::new(Strategy::Constant(fill));
        assert!(rule.fit_sparse(&x).is_err());
        assert!(rule.fit(&array![[NA]]).is_err());
    }
    Ok(())
}

#[test]
fn simple_marker_validates_dense_and_sparse_data_even_when_no_values_survive() -> Result<()> {
    let rule = SimpleImputer::new(Strategy::Mean);
    let train = CsrMatrix::new((2, 1), vec![0, 1, 2], vec![0, 0], vec![-2., -2.])?;
    let fit = rule.fit_sparse_with_marker(&train, -2., false)?;
    assert_eq!(fit.sparse_parts(&train)?, (vec![0, 0, 0], vec![], vec![]));
    assert_eq!(fit.transform(&train.to_dense())?.dim(), (2, 0));
    let bad = CsrMatrix::with_missing((1, 1), vec![0, 1], vec![0], vec![NA])?;
    assert!(fit.sparse_parts(&bad).is_err());
    assert!(fit.transform(&bad.to_dense()).is_err());
    assert!(rule.fit_sparse_with_marker(&bad, -2., true).is_err());
    assert!(rule.fit_with_marker(&bad.to_dense(), -2., true).is_err());
    for marker in [0., -0., f64::INFINITY, f64::NEG_INFINITY] {
        assert!(rule.fit_sparse_with_marker(&train, marker, false).is_err());
    }
    let zero = rule.fit_with_marker(&array![[0.], [2.]], -0., false)?;
    assert_eq!(zero.transform(&array![[0.], [1.]])?, array![[2.], [1.]]);
    assert!(zero.transform_sparse(&train).is_err());
    Ok(())
}

#[test]
fn standalone_marker_keeps_implicit_and_stored_zeros_observed() -> Result<()> {
    let train = CsrMatrix::new(
        (3, 4),
        vec![0, 3, 4, 6],
        vec![0, 1, 3, 1, 0, 1],
        vec![0., -9., -9., 1., -2., -9.],
    )?;
    let dense = train.to_dense();
    let expected = array![[1., 1.], [0., 0.], [1., 0.]];
    let fresh = CsrMatrix::new((1, 4), vec![0, 1], vec![2], vec![-9.])?;
    for model in [
        MissingIndicator::fit_with_marker(&dense, -9., false, true)?,
        MissingIndicator::fit_sparse_with_marker(&train, -9., false, true)?,
    ] {
        assert_eq!(model.missing_value(), -9.);
        assert_eq!(model.features(), &[1, 3]);
        assert_eq!(model.transform(&dense)?, expected);
        assert_eq!(model.transform_sparse(&train)?.to_dense(), expected);
        assert!(model.transform(&fresh.to_dense()).is_err());
        assert!(model.transform_sparse(&fresh).is_err());
    }
    let all = MissingIndicator::fit_sparse_with_marker(&train, -9., true, true)?;
    assert_eq!(
        all.transform_sparse(&fresh)?.to_dense(),
        array![[0., 0., 1., 0.]]
    );
    let loose = MissingIndicator::fit_with_marker(&dense, -9., false, false)?;
    assert_eq!(loose.transform_sparse(&fresh)?.nnz(), 0);
    let zero = MissingIndicator::fit_with_marker(&dense, -0., false, true)?;
    assert_eq!(zero.features(), &[0, 2, 3]);
    assert_eq!(
        zero.transform(&dense)?,
        dense
            .select(sklearn_rust::Axis(1), &[0, 2, 3])
            .mapv(|v| f64::from(v == 0.))
    );
    assert!(zero.transform_sparse(&train).is_err());
    for marker in [0., -0., f64::INFINITY, f64::NEG_INFINITY] {
        assert!(MissingIndicator::fit_sparse_with_marker(&train, marker, false, true).is_err());
    }
    let nan = CsrMatrix::with_missing((1, 4), vec![0, 1], vec![0], vec![NA])?;
    for marker in [-9., f64::INFINITY] {
        assert!(MissingIndicator::fit_with_marker(&nan.to_dense(), marker, true, false).is_err());
        assert!(MissingIndicator::fit_sparse_with_marker(&nan, marker, true, false).is_err());
    }
    assert!(loose.transform(&nan.to_dense()).is_err());
    assert!(loose.sparse_parts(&nan).is_err());
    let wide = CsrMatrix::new((1, usize::MAX), vec![0, 1], vec![usize::MAX - 1], vec![3.])?;
    let flags = MissingIndicator::fit_sparse_with_marker(&wide, 3., false, true)?;
    assert_eq!(flags.features(), &[usize::MAX - 1]);
    assert_eq!(flags.transform_sparse(&wide)?.to_dense(), array![[1.]]);
    Ok(())
}

#[test]
fn every_six_row_column_places_the_zero_block_between_the_two_signs() -> Result<()> {
    // Include both even and odd counts after skipping NaNs, all-missing
    // columns, and medians with just one middle rank inside the zero block.
    let choices = [-7., -2., 0., 5., NA];
    let train = Matrix::from_shape_fn((6, choices.len().pow(6)), |(i, j)| {
        choices[(j / choices.len().pow(i as u32)) % choices.len()]
    });
    let mut offsets = vec![0];
    let mut indices = Vec::new();
    let mut values = Vec::new();
    for (i, row) in train.rows().into_iter().enumerate() {
        for (j, &value) in row.iter().enumerate() {
            if value != 0. || (i + j).is_multiple_of(2) {
                indices.push(j);
                values.push(value);
            }
        }
        offsets.push(values.len());
    }
    let csr = CsrMatrix::with_missing(train.dim(), offsets, indices, values)?;
    for strategy in [
        Strategy::Mean,
        Strategy::Median,
        Strategy::MostFrequent,
        Strategy::Constant(-3.5),
    ] {
        for keep in [false, true] {
            let rule = SimpleImputer {
                strategy,
                keep_empty_features: keep,
            };
            let dense = rule.fit_with_options(&train, true)?;
            let sparse = rule.fit_sparse_with_options(&csr, true)?;
            assert_eq!(dense.retained_features(), sparse.retained_features());
            assert_eq!(dense.indicator_features(), sparse.indicator_features());
            let expected = dense.transform(&train)?;
            let actual = sparse.transform_sparse(&csr)?.to_dense();
            assert_eq!(expected.dim(), actual.dim());
            assert!(expected.iter().eq(&actual));
            assert_eq!(sparse.transform(&train)?, actual);
        }
    }
    Ok(())
}

#[test]
fn dropped_values_still_have_flags_and_new_gaps_do_not_change_the_schema() -> Result<()> {
    let train = CsrMatrix::with_missing(
        (3, 4),
        vec![0, 2, 5, 7],
        vec![0, 1, 0, 1, 2, 1, 3],
        vec![NA, NA, 4., NA, 6., NA, 3.],
    )?;
    let query = CsrMatrix::with_missing(
        (3, 4),
        vec![0, 4, 5, 5],
        vec![0, 1, 2, 3, 1],
        vec![NA, 42., -0., NA, NA],
    )?;
    let rule = SimpleImputer::new(Strategy::Mean);
    let model = rule.fit_sparse_with_options(&train, true)?;
    let expected = array![
        [2., 0., 1., 1., 0.],
        [0., 0., 0., 0., 1.],
        [0., 0., 0., 0., 0.]
    ];
    let filled: CsrMatrix = model.transform_sparse(&query)?;
    assert_eq!(filled.to_dense(), expected);
    let (offsets, cols, data) = filled.into_parts();
    assert_eq!(offsets, [0, 4, 5, 5]);
    assert_eq!(cols, [0, 1, 2, 3, 4]);
    assert_eq!(data[1].to_bits(), (-0_f64).to_bits());
    let dense = rule.fit_with_options(&train.to_dense(), true)?;
    assert_eq!(dense.transform_sparse(&query)?.to_dense(), expected);
    let strict = MissingIndicator::fit_sparse(&train)?;
    assert!(strict.transform_sparse(&query).is_err());
    let all = MissingIndicator::fit_sparse_with_options(&train, true, true)?;
    assert_eq!(
        all.transform_sparse(&query)?.to_dense(),
        all.transform(&query.to_dense())?
    );
    let wrong = CsrMatrix::new((1, 2), vec![0, 0], vec![], vec![])?;
    assert!(model.sparse_parts(&wrong).is_err());
    assert!(strict.sparse_parts(&wrong).is_err());
    #[cfg(feature = "serde")]
    {
        let bytes = serde_json::to_vec(&model).unwrap();
        let restored: sklearn_rust::impute::Imputation = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(restored.transform_sparse(&query)?.to_dense(), expected);
        assert_eq!(restored.transform(&query.to_dense())?, expected);
        assert_eq!(serde_json::to_vec(&dense).unwrap(), bytes);
    }
    Ok(())
}

#[test]
fn zero_width_interchange_validates_before_returning_an_empty_projection() -> Result<()> {
    let observed = CsrMatrix::new((2, 1), vec![0; 3], vec![], vec![])?;
    let gaps = CsrMatrix::with_missing((2, 1), vec![0, 1, 2], vec![0, 0], vec![NA, NA])?;
    let empty = (vec![0; 3], vec![], vec![]);
    let flags = MissingIndicator::fit_sparse(&observed)?;
    assert_eq!(flags.sparse_parts(&observed)?, empty);
    assert!(flags.sparse_parts(&gaps).is_err());
    let model = SimpleImputer::new(Strategy::Median).fit_sparse(&gaps)?;
    assert_eq!(model.sparse_parts(&observed)?, empty);
    Ok(())
}

#[test]
fn cancellation_in_the_mean_correction_keeps_gaps_and_implicit_zeros() -> Result<()> {
    let (a, b) = (2f64.powi(200), 2f64.powi(60));
    let tiny = f64::from_bits(1);
    // Column 0 skips two stored gaps; column 1 counts two omitted zeros.
    // In the last column the running sum overflows before cancellation.
    let m = f64::MAX;
    let x = CsrMatrix::with_missing(
        (7, 3),
        vec![0, 3, 6, 9, 12, 15, 17, 19],
        [[0, 1, 2].repeat(5), vec![0, 2, 0, 2]].concat(),
        vec![
            a,
            -a,
            m,
            b,
            -b,
            m,
            5.,
            -7.,
            m,
            -b,
            b,
            7. * tiny,
            -a,
            a,
            -m,
            NA,
            -m,
            NA,
            -m,
        ],
    )?;
    let rule = SimpleImputer::new(Strategy::Mean);
    let dense = x.to_dense();
    let strided = dense.t().as_standard_layout().into_owned().reversed_axes();
    let gaps = array![[NA, NA, NA]];
    for fit in [
        rule.fit_with_options(&dense, true)?,
        rule.fit_with_options(&strided, true)?,
        rule.fit_sparse_with_options(&x, true)?,
    ] {
        assert_eq!(fit.statistics(), &array![1., -1., tiny]);
        assert_eq!(fit.indicator_features(), [0]);
        assert_eq!(fit.transform(&gaps)?, array![[1., -1., tiny, 1.]]);
    }
    let fallback = KNNImputer::new(5).fit(&dense)?;
    #[cfg(feature = "serde")]
    let fallback: sklearn_rust::impute::NeighborImputation =
        serde_json::from_value(serde_json::to_value(fallback).unwrap()).unwrap();
    assert_eq!(fallback.transform(&gaps)?, array![[1., -1., tiny]]);
    Ok(())
}

#[test]
fn a_column_mean_rounds_after_dividing_by_the_observation_count() -> Result<()> {
    // (2^53 + 1) is divisible by three. The exact mean is representable
    // even though the intermediate sum rounds to one.
    let rule = SimpleImputer::new(Strategy::Mean);
    let x = CsrMatrix::new(
        (3, 1),
        vec![0, 1, 2, 2],
        vec![0, 0],
        vec![1., 2f64.powi(-53)],
    )?;
    let expected = (1f64 / 3.).next_up();
    assert_eq!(rule.fit_sparse(&x)?.statistics()[0], expected);
    assert_eq!(rule.fit(&x.to_dense())?.statistics()[0], expected);
    Ok(())
}

#[test]
fn a_finite_sum_can_overflow_when_recovering_its_residual() -> Result<()> {
    let unit = 2f64.powi(970);
    let a = -3. * unit;
    let m = f64::MAX;
    assert!((m + a).is_finite() && ((m + a) - a).is_infinite());
    let x = array![[a, -a], [m, -m], [-m, m]];
    let fit = SimpleImputer::new(Strategy::Mean).fit(&x)?;
    assert_eq!(fit.statistics(), &array![-unit, unit]);
    Ok(())
}

#[test]
fn finite_means_survive_overflow_and_cancellation() -> Result<()> {
    let max = f64::MAX;
    let x = CsrMatrix::with_missing(
        (4, 3),
        vec![0, 3, 6, 9, 12],
        [0, 1, 2].repeat(4),
        vec![max, 1e16, max, max, 1., max, NA, -1e16, -max, NA, NA, -max],
    )?;
    let mean = SimpleImputer::new(Strategy::Mean).fit_sparse(&x)?;
    assert_eq!(mean.statistics(), &array![max, 1. / 3., 0.]);
    let dense = SimpleImputer::new(Strategy::Mean).fit(&x.to_dense())?;
    assert_eq!(dense.statistics(), mean.statistics());
    let median = SimpleImputer::new(Strategy::Median).fit_sparse(&x)?;
    assert_eq!(median.statistics(), &array![max, 1., 0.]);
    // Five equal values overflow the sum. In column 1
    // only the low part of the sum makes the total overflow.
    let x = CsrMatrix::with_missing(
        (5, 2),
        vec![0, 2, 4, 6, 8, 10],
        [0, 1].repeat(5),
        vec![max, max, max, 6e291, max, 6e291, max, NA, max, NA],
    )?;
    let mean = SimpleImputer::new(Strategy::Mean).fit_sparse(&x)?;
    assert_eq!(mean.statistics(), &array![max, 5.992310449541053e307]);
    let dense = SimpleImputer::new(Strategy::Mean).fit(&x.to_dense())?;
    assert_eq!(dense.statistics(), mean.statistics());
    // The first two terms overflow before cancellation. The last term
    // would disappear if it were divided by the overflow scale up front.
    let tiny = f64::from_bits(1);
    let x = CsrMatrix::with_missing(
        (5, 2),
        vec![0, 2, 4, 6, 8, 10],
        [0, 1].repeat(5),
        vec![
            max,
            5. * tiny,
            max,
            max,
            -max,
            max,
            -max,
            -max,
            5. * tiny,
            -max,
        ],
    )?;
    let rule = SimpleImputer::new(Strategy::Mean);
    assert_eq!(rule.fit_sparse(&x)?.statistics(), &array![tiny, tiny]);
    assert_eq!(rule.fit(&x.to_dense())?.statistics(), &array![tiny, tiny]);
    Ok(())
}

#[test]
fn the_mean_fill_stays_on_the_same_side_of_a_ridge_boundary_after_reload() -> Result<()> {
    let rule = SimpleImputer::new(Strategy::Mean);
    // A downstream model learned on ordinary readings separates 0.3125
    // (the old dense fill) from 1/3. A new missing reading crosses that cut.
    let ridge = RidgeClassifier::default().fit(&array![[0.30], [0.34]], &array![7, 99])?;
    let query = array![[0.3125], [NA]];
    for a in [1e15, 1e16] {
        let x =
            CsrMatrix::with_missing((4, 1), (0..=4).collect(), vec![0; 4], vec![a, 1., -a, NA])?;
        let dense = rule.fit(&x.to_dense())?;
        let sparse = rule.fit_sparse(&x)?;
        for fit in [dense, sparse] {
            assert_eq!(fit.statistics(), &array![1. / 3.]);
            #[cfg(feature = "serde")]
            let fit: sklearn_rust::impute::Imputation =
                serde_json::from_value(serde_json::to_value(fit).unwrap()).unwrap();
            assert_eq!(ridge.predict(&fit.transform(&query)?)?, array![7, 99]);
        }
    }
    Ok(())
}

#[test]
fn tiny_means_and_dropped_columns_follow_logical_rows_even_with_strides() -> Result<()> {
    let tiny = f64::from_bits(1);
    let x = array![
        [tiny, 1e16, NA, NA],
        [tiny, 1., NA, 0.],
        [tiny, -1e16, NA, -tiny],
        [NA, NA, NA, -tiny],
    ];
    let rule = SimpleImputer::new(Strategy::Mean);
    let column_major = x.t().as_standard_layout().into_owned().reversed_axes();
    let mut reversed = x.clone();
    reversed.invert_axis(sklearn_rust::Axis(0));
    for train in [x, column_major, reversed] {
        let fit = rule.fit_with_options(&train, true)?;
        assert_eq!(fit.indicator_features(), [0, 1, 2, 3]);
        let filled = fit.transform(&array![[NA, NA, 9., NA]])?;
        assert_eq!(filled, array![[tiny, 1. / 3., -tiny, 1., 1., 0., 1.]]);
    }
    Ok(())
}

#[test]
fn only_stored_gaps_can_expand_the_output() -> Result<()> {
    let n = 50_000;
    let mut offsets = vec![2; n + 1];
    offsets[0] = 0;
    let x = CsrMatrix::with_missing((n, n), offsets, vec![0, n - 1], vec![NA, 3.])?;
    for (strategy, fill) in [
        (Strategy::Mean, 0.),
        (Strategy::Median, 0.),
        (Strategy::MostFrequent, 0.),
        (Strategy::Constant(7.), 7.),
    ] {
        let model = SimpleImputer::new(strategy).fit_sparse_with_options(&x, true)?;
        let out = model.transform_sparse(&x)?;
        assert_eq!(out.shape(), (n, n + 1));
        assert_eq!(out.nnz(), 3);
        assert_eq!(
            out.row(0).collect::<Vec<_>>(),
            [(0, fill), (n - 1, 3.), (n, 1.)]
        );
    }
    // A missing-only indicator need not allocate a lookup table of input width.
    let wide =
        CsrMatrix::with_missing((1, usize::MAX), vec![0, 1], vec![usize::MAX - 1], vec![NA])?;
    let flags = MissingIndicator::fit_sparse(&wide)?;
    assert_eq!(flags.transform_sparse(&wide)?.to_dense(), array![[1.]]);
    assert!(MissingIndicator::fit_sparse_with_options(&wide, true, true).is_err());
    assert!(
        SimpleImputer::new(Strategy::Mean)
            .fit_sparse(&wide)
            .is_err()
    );
    Ok(())
}
