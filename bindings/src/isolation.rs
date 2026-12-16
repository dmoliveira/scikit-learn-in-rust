use super::{
    features::{MissingInput, Storage},
    invalid, state,
};
use numpy::{IntoPyArray, PyArray1};
use pyo3::prelude::*;
use sklearn_rust::ensemble::{FittedIsolationForest, IsolationForest};

#[pyclass(frozen, module = "sklearn_rust._native")]
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Isolation(FittedIsolationForest);

#[pymethods]
impl Isolation {
    #[new]
    fn new(
        py: Python<'_>,
        x: &MissingInput,
        n_estimators: usize,
        max_samples: Option<usize>,
        contamination: Option<f64>,
        seed: u64,
    ) -> PyResult<Self> {
        let config = IsolationForest::new()
            .with_n_estimators(n_estimators)
            .with_max_samples(max_samples)
            .with_contamination(contamination)
            .with_random_state(seed);
        py.detach(|| match &x.0 {
            Storage::Dense(x) => config.fit_with_replacement(x),
            Storage::Sparse(x) => config.fit_sparse_with_replacement(x),
        })
        .map(Self)
        .map_err(invalid)
    }

    fn __deepcopy__(&self, py: Python<'_>, _memo: &Bound<'_, PyAny>) -> Self {
        py.detach(|| Self(self.0.clone()))
    }

    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<state::Reduction<'py>> {
        state::reduce(py, self)
    }

    fn predict<'py>(
        &self,
        py: Python<'py>,
        x: &MissingInput,
    ) -> PyResult<Bound<'py, PyArray1<isize>>> {
        Ok(py
            .detach(|| {
                match &x.0 {
                    Storage::Dense(x) => self.0.predict(x),
                    Storage::Sparse(x) => self.0.predict_sparse(x),
                }
                .map(|labels| labels.mapv_into_any(|v| v as isize))
            })
            .map_err(invalid)?
            .into_pyarray(py))
    }

    fn decision_function<'py>(
        &self,
        py: Python<'py>,
        x: &MissingInput,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        Ok(py
            .detach(|| match &x.0 {
                Storage::Dense(x) => self.0.decision_function(x),
                Storage::Sparse(x) => self.0.decision_function_sparse(x),
            })
            .map_err(invalid)?
            .into_pyarray(py))
    }

    fn score_samples<'py>(
        &self,
        py: Python<'py>,
        x: &MissingInput,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        Ok(py
            .detach(|| match &x.0 {
                Storage::Dense(x) => self.0.score_samples(x),
                Storage::Sparse(x) => self.0.score_samples_sparse(x),
            })
            .map_err(invalid)?
            .into_pyarray(py))
    }

    #[getter]
    fn offset(&self) -> f64 {
        self.0.offset
    }

    #[getter]
    fn max_samples(&self) -> usize {
        self.0.max_samples
    }
}
