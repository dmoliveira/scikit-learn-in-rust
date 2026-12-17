use super::{close, csr, reload};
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

pub(super) fn clipping(py: Python<'_>) -> PyResult<()> {
    let mut first = readings(166, 16_384);
    let mut next = readings(167, 8_193);
    let query = readings(168, 4_097);
    let mut held = Matrix::from_shape_fn((17, 4_097), |(j, i)| query[[i, j]] * 1.5).reversed_axes();
    for x in [&mut first, &mut next, &mut held] {
        // A large common origin distinguishes multiply-then-add from
        // subtract-then-multiply. Each step rounds independently.
        x.column_mut(0).mapv_inplace(|v| 1e15 + (v / 20.).round());
    }
    first.column_mut(1).fill(5.);
    next.column_mut(1).fill(5.);
    let bounds = (-2.5, 4.);
    let mut range = reload(&MinMaxScaler::fit_with_range(&first, (3., 7.)).unwrap());
    range.partial_fit_with_range(&next, bounds).unwrap();
    let range = reload(&range);
    let mut abs = reload(&MaxAbsScaler::fit(&first).unwrap());
    abs.partial_fit(&next).unwrap();
    let abs = reload(&abs);
    let preprocessing = py.import("sklearn.preprocessing")?;
    for (name, scaled, clipped) in [
        (
            "MinMaxScaler",
            range.transform(&held).unwrap(),
            range.transform_with(&held, Some(bounds)).unwrap(),
        ),
        (
            "MaxAbsScaler",
            abs.transform(&held).unwrap(),
            abs.transform_with(&held, true).unwrap(),
        ),
    ] {
        assert_ne!(scaled, clipped);
        let model = preprocessing.getattr(name)?.call0()?;
        if name == "MinMaxScaler" {
            model.setattr("feature_range", (3., 7.))?;
        }
        model.call_method1("partial_fit", (first.to_pyarray(py),))?;
        if name == "MinMaxScaler" {
            model.setattr("feature_range", bounds)?;
        }
        model.call_method1("partial_fit", (next.to_pyarray(py),))?;
        for (clip, actual) in [(false, scaled), (true, clipped)] {
            model.setattr("clip", clip)?;
            let expected = model.call_method1("transform", (held.to_pyarray(py),))?;
            close(&actual, &expected, 0.)?;
            if name == "MinMaxScaler" && clip {
                let rows = held.as_standard_layout().into_owned();
                let packed = range.transform_with(&rows, Some(bounds)).unwrap();
                close(&packed, &expected, 0.)?;
            }
            let inverse = if name == "MinMaxScaler" {
                range.inverse_transform(&actual).unwrap()
            } else {
                abs.inverse_transform(&actual).unwrap()
            };
            close(
                &inverse,
                &model.call_method1("inverse_transform", (expected,))?,
                0.,
            )?;
        }
    }
    Ok(())
}

pub(super) fn sparse_clipping(py: Python<'_>) -> PyResult<()> {
    const WIDTH: usize = 4096;
    let training = CsrMatrix::new(
        (WIDTH, WIDTH),
        (0..=WIDTH).collect(),
        (0..WIDTH).collect(),
        (0..WIDTH).map(|j| [0., -3., 7.][j % 3]).collect(),
    )
    .unwrap();
    let mut offsets = vec![0];
    let mut indices = Vec::new();
    let mut values = Vec::new();
    for i in 0..8193 {
        if i % 4 != 0 {
            let j = i % (WIDTH / 2);
            indices.extend([j, j + WIDTH / 2]);
            values.extend([0., if i % 2 == 0 { 5. } else { -5. }]);
        }
        offsets.push(indices.len());
    }
    // 5 * (1 / 3) and 5 / 3 round differently. Even with clipping off
    // this distinguishes sparse reciprocal scaling from dense division.
    let held = CsrMatrix::new((8193, WIDTH), offsets, indices, values).unwrap();
    let fit = reload(&MaxAbsScaler::fit(&training).unwrap());
    let model = py
        .import("sklearn.preprocessing")?
        .getattr("MaxAbsScaler")?
        .call0()?;
    model.call_method1("fit", (csr(py, &training)?,))?;
    for clip in [false, true] {
        model.setattr("clip", clip)?;
        let actual = fit.transform_sparse_with(&held, clip).unwrap();
        let expected = model.call_method1("transform", (csr(py, &held)?,))?;
        let back = fit.inverse_transform_sparse(&actual).unwrap();
        let restored = model.call_method1("inverse_transform", (&expected,))?;
        for (ours, reference) in [(actual, expected), (back, restored)] {
            let (offsets, indices, data) = ours.into_parts();
            assert_eq!(
                offsets,
                reference.getattr("indptr")?.extract::<Vec<usize>>()?
            );
            assert_eq!(
                indices,
                reference.getattr("indices")?.extract::<Vec<usize>>()?
            );
            close(&data, &reference.getattr("data")?, 0.)?;
        }
    }
    Ok(())
}
