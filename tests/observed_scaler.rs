use sklearn_rust::{
    Matrix, Result, array,
    csr::CsrMatrix,
    preprocessing::{ObservedStandardScaler, StandardScaler},
};

#[test]
fn missing_measurements_are_not_implicit_zeros() -> Result<()> {
    let nan = f64::NAN;
    let x = CsrMatrix::with_missing(
        (3, 4),
        vec![0, 3, 5, 8],
        vec![0, 1, 3, 0, 3, 0, 1, 3],
        vec![nan, 0., nan, 0., nan, 4., 3., nan],
    )?;
    let fit = ObservedStandardScaler::fit_sparse(&x)?;
    assert_eq!(fit.counts(), &[2, 3, 3, 0]);
    for (actual, expected) in [
        (fit.mean(), [2., 1., 0.]),
        (&fit.variance(), [4., 2., 0.]),
        (&fit.scale(), [2., 2_f64.sqrt(), 1.]),
    ] {
        assert!(actual[3].is_nan());
        assert!(actual.iter().take(3).copied().eq(expected));
    }
    let z = fit.transform_sparse(&x)?;
    assert_eq!(z.nnz(), x.nnz());
    assert_eq!(z.row(1).next(), Some((0, 0.)));
    assert_eq!(z.row(2).next(), Some((0, 2.)));
    assert!(z.row(0).next().unwrap().1.is_nan());
    let raw = fit.inverse_transform_sparse(&z)?;
    let dense = fit.transform_with(&x.to_dense(), false, true)?;
    for (a, b) in [(x.to_dense(), raw.to_dense()), (dense, z.to_dense())] {
        for (&a, b) in a.iter().zip(b) {
            assert!((a.is_nan() && b.is_nan()) || (a - b).abs() < 1e-14);
        }
    }
    // A missing-aware output can retain an undefined scale. A finite CSR
    // must not silently acquire a NaN at an explicitly stored zero.
    let explicit = CsrMatrix::new((1, 4), vec![0, 1], vec![3], vec![0.])?;
    assert!(fit.transform_sparse(&explicit).is_err());
    let absent = CsrMatrix::new((1, 4), vec![0, 0], vec![], vec![])?;
    assert_eq!(fit.transform_sparse(&absent)?.nnz(), 0);
    Ok(())
}

#[test]
fn switching_from_complete_rows_preserves_the_centered_scatter() -> Result<()> {
    let base = 1e15;
    let x = array![[base, 1.], [base + 0.125, 3.]];
    let mut fit = ObservedStandardScaler::from(StandardScaler::fit(&x)?);
    assert_eq!(fit.variance()[0], 0.125_f64.powi(2) / 4.);
    assert_eq!(fit.scale()[0], 1.);
    let update = CsrMatrix::with_missing(
        (2, 2),
        vec![0, 1, 3],
        vec![0, 0, 1],
        vec![f64::NAN, base, 4.],
    )?;
    fit.partial_fit_sparse(&update)?;
    assert_eq!(fit.counts(), &[3, 4]);
    assert_eq!(fit.mean()[1], 2.);
    assert_eq!(fit.variance()[1], 2.5);
    assert_eq!(fit.scale()[0], 1.);
    let before = fit.clone();
    for bad in [
        array![[20., f64::MAX]],
        array![[1., f64::INFINITY]],
        array![[2.]],
    ] {
        assert!(fit.partial_fit(&bad).is_err());
        assert_eq!(fit.mean(), before.mean());
        assert_eq!(fit.variance(), before.variance());
        assert_eq!(fit.counts(), before.counts());
    }
    assert!(
        fit.partial_fit_sparse(&CsrMatrix::new(
            (1, usize::MAX),
            vec![0, 0],
            vec![],
            vec![]
        )?)
        .is_err()
    );
    assert!(
        ObservedStandardScaler::fit_sparse(&CsrMatrix::new(
            (1, usize::MAX),
            vec![0, 0],
            vec![],
            vec![]
        )?)
        .is_err()
    );
    Ok(())
}

#[test]
fn zero_observations_in_a_batch_follow_the_incoming_storage_format() -> Result<()> {
    let x = Matrix::from_elem((2, 1), f64::NAN);
    let observed = array![[1.], [5.]];
    let mut fit = ObservedStandardScaler::fit(&observed)?;
    let sparse = CsrMatrix::with_missing((2, 1), vec![0, 1, 2], vec![0, 0], vec![f64::NAN; 2])?;
    fit.partial_fit_sparse(&sparse)?;
    assert_eq!(fit.variance(), array![4.]);
    fit.partial_fit(&x)?;
    assert_eq!(fit.counts(), &[2]);
    assert_eq!(fit.mean(), &array![3.]);
    assert!(fit.variance()[0].is_nan());
    assert_eq!(
        fit.transform_with(&observed, true, false)?,
        array![[-2.], [2.]]
    );
    assert_eq!(
        fit.inverse_transform_with(&array![[-2.], [2.]], true, false)?,
        observed
    );
    let mut initial = ObservedStandardScaler::fit(&x)?;
    initial.partial_fit(&observed)?;
    assert!(initial.mean()[0].is_nan());
    assert_eq!(initial.variance(), array![4.]);
    Ok(())
}

#[cfg(feature = "serde")]
#[test]
fn resume_different_feature_counts_and_reject_impossible_state() -> Result<()> {
    use serde_json::{from_value, json, to_value};
    let mut fit = ObservedStandardScaler::fit(&array![[1., f64::NAN], [3., f64::NAN]])?;
    let saved = to_value(&fit).unwrap();
    assert_eq!(saved["mean"], json!([2., null]));
    for (key, bad) in [
        ("counts", json!([1])),
        ("mean", json!([2., 0.])),
        ("m2", json!([-1., null])),
    ] {
        let mut edited = saved.clone();
        edited[key] = bad;
        assert!(from_value::<ObservedStandardScaler>(edited).is_err());
    }
    let mut restored: ObservedStandardScaler = from_value(saved).unwrap();
    for model in [&mut restored, &mut fit] {
        model.partial_fit(&array![[2., 4.], [2., 8.]])?;
        assert_eq!(model.counts(), &[4, 2]);
        assert_eq!(model.variance(), array![0.5, 4.]);
        assert!(model.mean()[1].is_nan());
    }
    assert_eq!(to_value(restored).unwrap(), to_value(fit).unwrap());
    Ok(())
}
