use super::{Classes, X, invalid, state};
use numpy::{IntoPyArray, PyArray2};
use pyo3::prelude::*;
use sklearn_rust::calibration::{CalibrationInput, CalibrationMap as Map, CalibrationMethod};

#[pyclass(frozen, module = "sklearn_rust._native")]
#[derive(serde::Serialize, serde::Deserialize)]
pub struct CalibrationMap(Map);

#[pymethods]
impl CalibrationMap {
    fn __deepcopy__(&self, py: Python<'_>, _memo: &Bound<'_, PyAny>) -> Self {
        py.detach(|| Self(self.0.clone()))
    }

    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<state::Reduction<'py>> {
        state::reduce(py, self)
    }

    #[new]
    fn new(
        py: Python<'_>,
        responses: X<'_>,
        y: Classes<'_>,
        classes: Vec<usize>,
        method: &str,
        probabilities: bool,
    ) -> PyResult<Self> {
        let method = match method {
            "sigmoid" => CalibrationMethod::Sigmoid,
            "isotonic" => CalibrationMethod::Isotonic,
            _ => return Err(invalid("method must be 'sigmoid' or 'isotonic'")),
        };
        let input = if probabilities {
            CalibrationInput::Probabilities
        } else {
            CalibrationInput::DecisionScores
        };
        let scores = responses.as_array().to_owned();
        let labels = y.as_array().to_owned();
        py.detach(|| Map::fit(method, input, scores, &labels, &classes))
            .map(Self)
            .map_err(invalid)
    }

    fn predict_proba<'py>(
        &self,
        py: Python<'py>,
        responses: X<'_>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let scores = responses.as_array().to_owned();
        let p = py
            .detach(|| self.0.predict_proba(scores))
            .map_err(invalid)?;
        Ok(p.into_pyarray(py))
    }
}
