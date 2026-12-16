use super::{Y, invalid, state};
use numpy::{IntoPyArray, PyArray1, ToPyArray};
use pyo3::prelude::*;
use sklearn_rust::isotonic::{IsotonicModel, IsotonicRegression, OutOfBounds};

#[pyclass(frozen, module = "sklearn_rust._native")]
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Isotonic(IsotonicModel);

#[pymethods]
impl Isotonic {
    fn __deepcopy__(&self, py: Python<'_>, _memo: &Bound<'_, PyAny>) -> Self {
        py.detach(|| Self(self.0.clone()))
    }

    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<state::Reduction<'py>> {
        state::reduce(py, self)
    }

    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (x, y, increasing=Some(true), y_min=None, y_max=None, out_of_bounds="nan", sample_weight=None))]
    fn new(
        py: Python<'_>,
        x: Y<'_>,
        y: Y<'_>,
        increasing: Option<bool>,
        y_min: Option<f64>,
        y_max: Option<f64>,
        out_of_bounds: &str,
        sample_weight: Option<Y<'_>>,
    ) -> PyResult<Self> {
        let bounds = match out_of_bounds {
            "nan" => OutOfBounds::Nan,
            "clip" => OutOfBounds::Clip,
            "raise" => OutOfBounds::Raise,
            _ => return Err(invalid("expected 'nan', 'clip', or 'raise'")),
        };
        let cfg = IsotonicRegression {
            increasing,
            y_min,
            y_max,
            out_of_bounds: bounds,
        };
        let x = x.as_array().to_owned();
        let y = y.as_array().to_owned();
        let w = sample_weight.map(|w| w.as_array().to_owned());
        py.detach(|| match &w {
            Some(w) => cfg.fit_with_sample_weight(&x, &y, w),
            None => cfg.fit(&x, &y),
        })
        .map(Self)
        .map_err(invalid)
    }

    fn predict<'py>(&self, py: Python<'py>, x: Y<'_>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let x = x.as_array().to_owned();
        Ok(py
            .detach(|| self.0.predict(&x))
            .map_err(invalid)?
            .into_pyarray(py))
    }

    fn x_thresholds<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.0.x_thresholds().to_pyarray(py)
    }

    fn y_thresholds<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.0.y_thresholds().to_pyarray(py)
    }

    #[getter]
    fn increasing(&self) -> bool {
        self.0.increasing
    }
}
