use super::{X, features::output, invalid};
use numpy::{IntoPyArray, PyArray2};
use pyo3::prelude::*;
use sklearn_rust::ensemble::{FittedRandomTreesEmbedding, RandomTreesEmbedding};

#[pyclass(frozen, module = "sklearn_rust._native")]
pub struct TreeEmbedding(FittedRandomTreesEmbedding);

#[pymethods]
impl TreeEmbedding {
    #[new]
    fn new(
        py: Python<'_>,
        x: X<'_>,
        n_estimators: usize,
        max_depth: Option<usize>,
        min_samples_split: usize,
        seed: u64,
    ) -> PyResult<Self> {
        let x = x.as_array().to_owned();
        py.detach(|| {
            RandomTreesEmbedding::new()
                .with_n_estimators(n_estimators)
                .with_max_depth(max_depth.unwrap_or(usize::MAX))
                .with_random_state(seed)
                .fit_with_replacement(&x, min_samples_split)
        })
        .map(Self)
        .map_err(invalid)
    }

    fn transform<'py>(
        &self,
        py: Python<'py>,
        x: X<'_>,
        sparse: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let x = x.as_array().to_owned();
        let z = py.detach(|| self.0.transform(&x)).map_err(invalid)?;
        output(py, z, sparse)
    }

    fn apply<'py>(&self, py: Python<'py>, x: X<'_>) -> PyResult<Bound<'py, PyArray2<usize>>> {
        let x = x.as_array().to_owned();
        Ok(py
            .detach(|| self.0.apply_nodes(&x))
            .map_err(invalid)?
            .into_pyarray(py))
    }

    fn columns(&self) -> Vec<(usize, usize)> {
        self.0.columns().collect()
    }

    #[getter]
    fn n_output_features(&self) -> usize {
        self.0.n_features_out()
    }
}
