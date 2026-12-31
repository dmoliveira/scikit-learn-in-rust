use sklearn_rust::{
    Axis, Matrix, Result, array,
    impute::{SimpleImputer, Strategy, select_backup_columns},
};

#[test]
fn choose_raw_backups_before_fitting_the_training_mean() -> Result<()> {
    let na = f64::NAN;
    let raw = array![[na, 40.], [8., 8.], [12., 99.], [na, na]];
    let selection = select_backup_columns(raw.view(), &[0, 1])?;
    assert_eq!(
        selection.values.slice(ndarray::s![..3]),
        array![40., 8., 12.]
    );
    assert!(selection.values[3].is_nan());
    assert_eq!(selection.source_columns, [Some(1), Some(0), Some(0), None]);
    assert_eq!(selection.conflicts, [false, false, true, false]);

    let training = selection.values.insert_axis(Axis(1));
    let fit = SimpleImputer::new(Strategy::Mean).fit(&training)?;
    assert_eq!(fit.transform(&training)?, array![[40.], [8.], [12.], [20.]]);
    let query = select_backup_columns(array![[na, na], [na, 120.]].view(), &[0, 1])?;
    assert_eq!(
        fit.transform(&query.values.insert_axis(Axis(1)))?,
        array![[20.], [120.]]
    );
    let filled_first = SimpleImputer::new(Strategy::Mean)
        .fit(&raw)?
        .transform(&raw)?;
    assert_eq!(
        select_backup_columns(filled_first.view(), &[0, 1])?.values[0],
        10.
    );
    Ok(())
}

#[test]
fn priority_and_disagreement_follow_logical_rows_and_columns() -> Result<()> {
    let na = f64::NAN;
    let padded = array![
        [12., 1., 12., 1., 99.],
        [0., 1., 0., 1., 0.],
        [-0., 1., 0., 1., na],
        [0., 1., 0., 1., 0.],
        [na, 1., na, 1., 6.]
    ];
    let x = padded.slice(ndarray::s![..;-2, ..;2]);
    let a = select_backup_columns(x, &[0, 1, 2])?;
    assert_eq!(a.values, array![6., -0., 12.]);
    assert_eq!(a.values[1].to_bits(), (-0.0_f64).to_bits());
    assert_eq!(a.source_columns, [Some(2), Some(0), Some(0)]);
    assert_eq!(a.conflicts, [false, false, true]);

    let b = select_backup_columns(x, &[2, 1, 0])?;
    assert_eq!(b.values, array![6., 0., 99.]);
    assert_eq!(b.values[1].to_bits(), 0.0_f64.to_bits());
    assert_eq!(b.source_columns, [Some(2), Some(1), Some(2)]);
    assert_eq!(b.conflicts, [false, false, true]);
    Ok(())
}

#[test]
fn reject_invalid_priorities_and_non_finite_observations() -> Result<()> {
    let x = array![[8., 2.]];
    for priority in [&[][..], &[0, 0], &[2], &[usize::MAX]] {
        assert!(select_backup_columns(x.view(), priority).is_err());
    }
    assert!(select_backup_columns(array![[1., f64::INFINITY]].view(), &[0, 1]).is_err());
    assert!(select_backup_columns(array![[f64::NEG_INFINITY, 1.]].view(), &[1]).is_err());
    let empty = select_backup_columns(Matrix::zeros((0, 2)).view(), &[1])?;
    assert!(empty.values.is_empty());
    assert!(empty.source_columns.is_empty());
    assert!(empty.conflicts.is_empty());
    Ok(())
}
