#![cfg(feature = "reference")]

use numpy::{
    PyReadonlyArray1, PyReadonlyArray2, ToPyArray,
    ndarray::{ArrayView, Dimension},
};
use pyo3::prelude::*;
use sklearn_rust::{
    array,
    csr::CsrMatrix,
    preprocessing::{Binarizer, Norm, Normalizer, StandardScaler},
};

// RobustScaler shares training readings and both independent query
// streams with the native sort-versus-selection study.
#[path = "preprocessing_reference/robust.rs"]
mod robust;

// MultiLabelBinarizer starts from a declared order; no rows are used to fit it.
#[path = "preprocessing_reference/multilabel.rs"]
mod multilabel;

#[test]
#[ignore = "requires the pinned scikit-learn reference environment"]
fn declared_multilabel_columns_survive_restart_and_independent_sparse_probes() -> PyResult<()> {
    Python::initialize();
    Python::attach(multilabel::compare)
}

#[test]
#[ignore = "requires the pinned scikit-learn reference environment"]
fn robust_percentiles_match_independent_readings_and_scores() -> PyResult<()> {
    Python::initialize();
    Python::attach(robust::dense)
}

#[test]
#[ignore = "requires the pinned scikit-learn reference environment"]
fn robust_sparse_percentiles_count_implicit_zeros_after_restart() -> PyResult<()> {
    Python::initialize();
    Python::attach(robust::sparse)
}

#[test]
#[ignore = "requires the pinned scikit-learn reference environment"]
fn row_maps_match_csr_pointers_indices_and_values() -> PyResult<()> {
    // Over eight billion logical cells. Check all stored results in order,
    // including explicit zeros and the row pointers on either side of a gap.
    let shape = (32_771, 262_147);
    let mut offsets = vec![0];
    let mut indices = Vec::new();
    let mut values = Vec::new();
    for i in 0..shape.0 {
        if i % 8 != 0 {
            let j = i * 37 % 65_536;
            indices.extend([j, j + 65_536, j + 131_072, j + 196_608]);
            values.extend([0., (i % 41) as f64 - 20., (i % 13) as f64 / 4., -2.5]);
        }
        offsets.push(indices.len());
    }
    let x = CsrMatrix::new(shape, offsets, indices, values).unwrap();
    Python::initialize();
    Python::attach(|py| {
        assert!(py.import("sklearn")?.getattr("__version__")?.eq("1.10.0")?);
        let (rows, cols, data) = x.clone().into_parts();
        let query = py
            .import("scipy.sparse")?
            .getattr("csr_matrix")?
            .call1(((data, cols, rows), shape))?;
        let api = py.import("sklearn.preprocessing")?;
        let compare = |ours: CsrMatrix, model: Bound<'_, PyAny>, tol: f64| -> PyResult<()> {
            let expected = model.call_method1("transform", (&query,))?;
            assert_eq!(
                ours.shape(),
                expected.getattr("shape")?.extract::<(usize, usize)>()?
            );
            let (rows, cols, data) = ours.into_parts();
            assert_eq!(rows, expected.getattr("indptr")?.extract::<Vec<usize>>()?);
            assert_eq!(cols, expected.getattr("indices")?.extract::<Vec<usize>>()?);
            let expected = expected
                .getattr("data")?
                .extract::<PyReadonlyArray1<f64>>()?;
            assert_eq!(data.len(), expected.as_array().len());
            for (&a, &b) in data.iter().zip(expected.as_array()) {
                assert!((a - b).abs() <= tol, "{a} vs {b}");
            }
            Ok(())
        };
        for (norm, name) in [(Norm::L1, "l1"), (Norm::L2, "l2"), (Norm::Max, "max")] {
            let model = api.getattr("Normalizer")?.call1((name,))?;
            compare(Normalizer(norm).transform_sparse(&x), model, 1e-15)?;
        }
        for t in [0., 1.5, 20.] {
            let model = api.getattr("Binarizer")?.call0()?;
            model.setattr("threshold", t)?;
            compare(Binarizer(t).transform_sparse(&x).unwrap(), model, 0.)?;
        }
        Ok(())
    })
}

#[test]
#[ignore = "requires the pinned scikit-learn reference environment"]
fn standard_scaler_constant_column_matches_sklearn() -> PyResult<()> {
    Python::initialize();
    let x = array![
        [1.0, 5.0, -2.0],
        [2.0, 5.0, 0.0],
        [3.0, 5.0, 2.0],
        [6.0, 5.0, 4.0],
    ];
    let held_out = array![[0.0, 5.0, 1.0], [9.0, 8.0, -4.0]];

    let scaler = StandardScaler::fit(&x).unwrap();
    let transformed = scaler.transform(&held_out).unwrap();

    Python::attach(|py| {
        let reference = py
            .import("sklearn.preprocessing")?
            .getattr("StandardScaler")?
            .call0()?;
        reference.call_method1("fit", (x.to_pyarray(py),))?;

        let expected_mean: Vec<f64> = reference
            .getattr("mean_")?
            .call_method0("tolist")?
            .extract()?;
        let expected_scale: Vec<f64> = reference
            .getattr("scale_")?
            .call_method0("tolist")?
            .extract()?;
        let expected_transformed: Vec<Vec<f64>> = reference
            .call_method1("transform", (held_out.to_pyarray(py),))?
            .call_method0("tolist")?
            .extract()?;

        assert_eq!(scaler.mean().len(), expected_mean.len());
        for (a, b) in scaler.mean().iter().zip(expected_mean) {
            assert!((a - b).abs() < 1e-12, "mean: {a} vs {b}");
        }

        assert_eq!(scaler.scale().len(), expected_scale.len());
        for (a, b) in scaler.scale().iter().zip(expected_scale) {
            assert!((a - b).abs() < 1e-12, "scale: {a} vs {b}");
        }

        assert_eq!(transformed.nrows(), expected_transformed.len());
        for (i, row) in expected_transformed.iter().enumerate() {
            assert_eq!(transformed.ncols(), row.len());
            for (j, b) in row.iter().enumerate() {
                let a = transformed[[i, j]];
                assert!((a - b).abs() < 1e-12, "transform[{i}, {j}]: {a} vs {b}");
            }
        }
        Ok(())
    })
}

fn close<D: Dimension>(
    step: usize,
    name: &str,
    actual: ArrayView<'_, f64, D>,
    expected: ArrayView<'_, f64, D>,
) {
    assert_eq!(actual.shape(), expected.shape(), "step {step}, {name}");
    for (i, (a, b)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (a - b).abs() < 1e-12,
            "step {step}, {name}[{i}]: {a} vs {b}"
        );
    }
}

#[test]
#[ignore = "requires the pinned scikit-learn reference environment"]
fn standard_scaler_constant_to_varying_partial_fit_matches_sklearn() -> PyResult<()> {
    let initial = array![
        [1., 7., -2., 5.],
        [3., 7., 0., 5.],
        [5., 7., 4., 5.],
        [9., 7., 6., 5.]
    ];
    let still_constant = array![[11., 7., 8., 5.], [13., 7., 10., 5.]];
    let starts_varying = array![[15., 9., 12., 5.], [17., 11., 14., 5.]];
    // Reuse both probes at every boundary, including values different from
    // each training constant. The fourth feature stays constant throughout.
    let probes = array![[-1., 7., 2., 5.], [11., 10., -4., 8.]];
    let mut scaler = StandardScaler::fit(&initial).unwrap();

    Python::initialize();
    Python::attach(|py| {
        let version: String = py.import("sklearn")?.getattr("__version__")?.extract()?;
        assert_eq!(version, "1.10.0");
        let reference = py
            .import("sklearn.preprocessing")?
            .getattr("StandardScaler")?
            .call0()?;
        reference.call_method1("fit", (initial.to_pyarray(py),))?;

        for (step, (batch, count)) in [
            (None, 4),
            (Some(&still_constant), 6),
            (Some(&starts_varying), 8),
        ]
        .into_iter()
        .enumerate()
        {
            if let Some(batch) = batch {
                scaler.partial_fit(batch).unwrap();
                reference.call_method1("partial_fit", (batch.to_pyarray(py),))?;
            }
            assert_eq!(scaler.count(), count, "step {step}");
            assert_eq!(
                scaler.count() as f64,
                reference.getattr("n_samples_seen_")?.extract::<f64>()?,
                "step {step}"
            );
            let mean: PyReadonlyArray1<'_, f64> = reference.getattr("mean_")?.extract()?;
            let variance: PyReadonlyArray1<'_, f64> = reference.getattr("var_")?.extract()?;
            let scale: PyReadonlyArray1<'_, f64> = reference.getattr("scale_")?.extract()?;
            close(step, "mean", scaler.mean().view(), mean.as_array());
            close(
                step,
                "variance",
                scaler.variance().view(),
                variance.as_array(),
            );
            close(step, "scale", scaler.scale().view(), scale.as_array());
            let actual = scaler.transform(&probes).unwrap();
            let expected: PyReadonlyArray2<'_, f64> = reference
                .call_method1("transform", (probes.to_pyarray(py),))?
                .extract()?;
            close(step, "transform", actual.view(), expected.as_array());

            assert_eq!(scaler.variance()[3], 0.);
            assert_eq!(scaler.scale()[3], 1.);
            assert_eq!(actual[[0, 3]], 0.);
            assert_eq!(actual[[1, 3]], 3.);
            if step < 2 {
                assert_eq!(scaler.variance()[1], 0.);
                assert_eq!(scaler.scale()[1], 1.);
                assert_eq!(actual[[0, 1]], 0.);
                assert_eq!(actual[[1, 1]], 3.);
            } else {
                assert!(scaler.variance()[1] > 0.);
                assert!((scaler.scale()[1] - scaler.variance()[1].sqrt()).abs() < 1e-12);
            }
        }
        Ok(())
    })
}
