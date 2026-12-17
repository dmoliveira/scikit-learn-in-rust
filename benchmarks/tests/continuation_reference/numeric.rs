use super::{close, reload};
use numpy::ToPyArray;
use pyo3::prelude::*;
use rand::{Rng, SeedableRng, rngs::StdRng};
use sklearn_rust::{
    Matrix, array,
    csr::CsrMatrix,
    feature_selection::VarianceThreshold,
    impute::{SimpleImputer, Strategy},
    preprocessing::{MaxAbsScaler, MinMaxScaler, RobustScaler},
};

fn readings(seed: u64, rows: usize) -> Matrix {
    let mut rng = StdRng::seed_from_u64(seed);
    Matrix::from_shape_fn((rows, 17), |_| rng.random_range(-1024..=1024) as f64 / 16.)
}

pub(super) fn cancellation(py: Python<'_>) -> PyResult<()> {
    // 1e15 + 1 is representable. At 1e16 the reference sum can lose
    // the unit too; the native tests use the exact answer for that case.
    let train = CsrMatrix::with_missing(
        (4, 2),
        vec![0, 1, 3, 4, 6],
        vec![0, 0, 1, 0, 0, 1],
        vec![1e15, 1., 2., -1e15, f64::NAN, f64::NAN],
    )
    .unwrap();
    let query = array![[f64::NAN, f64::NAN], [0., 1.]];
    let rule = SimpleImputer::new(Strategy::Mean);
    let dense = train.to_dense();
    let expected = py
        .import("sklearn.impute")?
        .getattr("SimpleImputer")?
        .call0()?
        .call_method1("fit", (dense.to_pyarray(py),))?
        .call_method1("transform", (query.to_pyarray(py),))?;
    for fit in [rule.fit(&dense).unwrap(), rule.fit_sparse(&train).unwrap()] {
        let filled = reload(&fit).transform(&query).unwrap();
        assert_eq!(filled, array![[1. / 3., 2. / 3.], [0., 1.]]);
        close(&filled, &expected, 0.)?;
    }
    Ok(())
}

pub(super) fn pipeline(py: Python<'_>) -> PyResult<()> {
    let mut train = readings(161, 32_768);
    let mut held = readings(162, 4_097);
    for x in [&mut train, &mut held] {
        for ((i, j), v) in x.indexed_iter_mut() {
            if (i + 7 * j) % 13 == 0 {
                *v = f64::NAN;
            }
        }
    }
    // Both columns vary at inference. Only the training rows may decide
    // which is dropped at imputation and which at variance selection.
    train.column_mut(1).fill(f64::NAN);
    train.column_mut(2).fill(7.);
    let fill = SimpleImputer::new(Strategy::Median).fit(&train).unwrap();
    let filled = fill.transform(&train).unwrap();
    let mask = VarianceThreshold(0.).fit(&filled).unwrap();
    let scale = RobustScaler::fit(&mask.transform(&filled).unwrap()).unwrap();
    let (fill, mask, scale) = reload(&(fill, mask, scale));
    let z = mask.transform(&fill.transform(&held).unwrap()).unwrap();
    let actual = scale.transform(&z).unwrap();
    assert_eq!(actual.dim(), (4097, 15));

    let imputer = py
        .import("sklearn.impute")?
        .getattr("SimpleImputer")?
        .call0()?;
    imputer.setattr("strategy", "median")?;
    let selector = py
        .import("sklearn.feature_selection")?
        .getattr("VarianceThreshold")?
        .call0()?;
    let scaler = py
        .import("sklearn.preprocessing")?
        .getattr("RobustScaler")?
        .call0()?;
    let model = py
        .import("sklearn.pipeline")?
        .getattr("make_pipeline")?
        .call1((imputer, selector, scaler))?;
    model.call_method1("fit", (train.to_pyarray(py),))?;
    let expected = model.call_method1("transform", (held.to_pyarray(py),))?;
    close(&actual, &expected, 1e-12)
}

pub(super) fn extrema(py: Python<'_>) -> PyResult<()> {
    let mut first = readings(163, 16_384);
    first.column_mut(0).fill(0.);
    let mut next = readings(164, 8_193);
    next.column_mut(0).fill(0.5);
    let held = readings(165, 4_097);
    let mut range = reload(&MinMaxScaler::fit(&first).unwrap());
    let mut abs = reload(&MaxAbsScaler::fit(&first).unwrap());
    range.partial_fit(&next).unwrap();
    abs.partial_fit(&next).unwrap();
    let preprocessing = py.import("sklearn.preprocessing")?;
    for (name, actual) in [
        ("MinMaxScaler", reload(&range).transform(&held).unwrap()),
        ("MaxAbsScaler", reload(&abs).transform(&held).unwrap()),
    ] {
        let model = preprocessing.getattr(name)?.call0()?;
        for batch in [&first, &next] {
            model.call_method1("partial_fit", (batch.to_pyarray(py),))?;
        }
        let expected = model.call_method1("transform", (held.to_pyarray(py),))?;
        close(&actual, &expected, 1e-12)?;
    }
    Ok(())
}
