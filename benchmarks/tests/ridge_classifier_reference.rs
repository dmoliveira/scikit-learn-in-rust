#![cfg(feature = "reference")]
//! cargo xtask reference ridge_classifier_reference
use numpy::{PyReadonlyArray2, ToPyArray};
use pyo3::{prelude::*, types::PyDict};
use serde::Deserialize;
use sklearn_rust::{Labels, Matrix, Vector, linear_model::RidgeClassifier};

#[derive(Deserialize)]
struct Fixture {
    x: Vec<[f64; 2]>,
    y: Vec<usize>,
    weights: Vec<f64>,
    query: Vec<[f64; 2]>,
    alpha: f64,
}

#[test]
#[ignore = "requires the pinned scikit-learn reference environment"]
fn weighted_three_class_margins_and_order() -> PyResult<()> {
    let case: Fixture =
        serde_json::from_str(include_str!("../fixtures/ridge-classifier.json")).unwrap();
    let matrix = |rows: Vec<[f64; 2]>| {
        Matrix::from_shape_vec((rows.len(), 2), rows.into_flattened()).unwrap()
    };
    let (x, q) = (matrix(case.x), matrix(case.query));
    let y = Labels::from(case.y);
    let w = Vector::from(case.weights);
    let actual = RidgeClassifier {
        alpha: case.alpha,
        ..Default::default()
    }
    .fit_with_sample_weight(&x, &y, &w)
    .unwrap();
    Python::initialize();
    Python::attach(|py| {
        let version: String = py.import("sklearn")?.getattr("__version__")?.extract()?;
        assert_eq!(version, "1.10.0");
        let options = PyDict::new(py);
        options.set_item("alpha", case.alpha)?;
        let reference = py.import("sklearn.linear_model")?.call_method(
            "RidgeClassifier",
            (),
            Some(&options),
        )?;
        let weights = PyDict::new(py);
        weights.set_item("sample_weight", w.to_pyarray(py))?;
        reference.call_method("fit", (x.to_pyarray(py), y.to_pyarray(py)), Some(&weights))?;
        let classes: Vec<usize> = reference.getattr("classes_")?.extract()?;
        let query = q.to_pyarray(py);
        let predicted: Vec<usize> = reference.call_method1("predict", (&query,))?.extract()?;
        let scores = reference.call_method1("decision_function", (&query,))?;
        let scores = scores.extract::<PyReadonlyArray2<'_, f64>>()?;
        let margins = actual.decision_function(&q).unwrap();
        let labels = actual.predict(&q).unwrap();
        let compare = |order: &[usize]| {
            order == classes
                && labels.to_vec() == predicted
                && margins.dim() == scores.as_array().dim()
                // Absolute error: a margin near zero has no useful relative scale.
                && margins.iter().zip(scores.as_array()).all(|(a, b)| (a - b).abs() <= 1e-10)
        };
        assert!(
            compare(&actual.classes),
            "classes, margins or labels differ"
        );
        // Even if the labels and all twelve numbers still match, changing
        // which class a column describes must invalidate the comparison.
        let mut swapped = actual.classes.clone();
        swapped.swap(0, 1);
        assert!(!compare(&swapped));
        Ok(())
    })
}
