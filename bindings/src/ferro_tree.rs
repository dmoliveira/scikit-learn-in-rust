//! The older real-valued SAMME.R algorithm remains a dense, optional fit.
use super::{Classes, X};
use ferrolearn_core::{Fit, Predict};
use ferrolearn_tree::{AdaBoostAlgorithm, AdaBoostClassifier, FittedAdaBoostClassifier};
use numpy::{IntoPyArray, PyArray1, PyArray2};
use pyo3::{exceptions::PyValueError, prelude::*};

fn ferro<E: std::fmt::Display>(e: E) -> PyErr {
    PyValueError::new_err(e.to_string())
}

#[pyclass(frozen)]
pub struct FerroAdaBoostClassifier(FittedAdaBoostClassifier<f64>);

#[pymethods]
impl FerroAdaBoostClassifier {
    #[new]
    fn new(
        py: Python<'_>,
        x: X<'_>,
        y: Classes<'_>,
        n_estimators: usize,
        learning_rate: f64,
        seed: u64,
    ) -> PyResult<Self> {
        let x = x.as_array().to_owned();
        let y = y.as_array().to_owned();
        py.detach(|| {
            AdaBoostClassifier::new()
                .with_n_estimators(n_estimators)
                .with_learning_rate(learning_rate)
                .with_algorithm(AdaBoostAlgorithm::SammeR)
                .with_random_state(seed)
                .fit(&x, &y)
        })
        .map(Self)
        .map_err(ferro)
    }

    fn predict<'py>(&self, py: Python<'py>, x: X<'_>) -> PyResult<Bound<'py, PyArray1<usize>>> {
        let x = x.as_array().to_owned();
        Ok(py
            .detach(|| self.0.predict(&x))
            .map_err(ferro)?
            .into_pyarray(py))
    }

    fn predict_proba<'py>(&self, py: Python<'py>, x: X<'_>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let x = x.as_array().to_owned();
        Ok(py
            .detach(|| self.0.predict_proba(&x))
            .map_err(ferro)?
            .into_pyarray(py))
    }
}
