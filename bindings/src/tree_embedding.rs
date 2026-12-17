use super::{
    features::{MissingInput, Storage, output},
    invalid,
};
use numpy::{IntoPyArray, PyArray2};
use pyo3::prelude::*;
use sklearn_rust::{
    Matrix,
    ensemble::{FittedRandomTreesEmbedding, RandomTreesEmbedding},
};

fn dense(x: &MissingInput) -> PyResult<&Matrix> {
    match &x.0 {
        Storage::Dense(x) => Ok(x),
        Storage::Sparse(_) => Err(invalid("RandomTreesEmbedding requires dense input")),
    }
}

#[pyclass(frozen, module = "sklearn_rust._native")]
pub struct TreeEmbedding(FittedRandomTreesEmbedding);

#[pymethods]
impl TreeEmbedding {
    #[new]
    fn new(
        py: Python<'_>,
        x: &MissingInput,
        n_estimators: usize,
        max_depth: Option<usize>,
        min_samples_split: usize,
        seed: u64,
    ) -> PyResult<Self> {
        let x = dense(x)?;
        py.detach(|| {
            RandomTreesEmbedding::new()
                .with_n_estimators(n_estimators)
                .with_max_depth(max_depth.unwrap_or(usize::MAX))
                .with_random_state(seed)
                .fit_with_replacement(x, min_samples_split)
        })
        .map(Self)
        .map_err(invalid)
    }

    fn transform<'py>(
        &self,
        py: Python<'py>,
        x: &MissingInput,
        sparse: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let x = dense(x)?;
        let z = py.detach(|| self.0.transform(x)).map_err(invalid)?;
        output(py, z, sparse)
    }

    fn apply<'py>(
        &self,
        py: Python<'py>,
        x: &MissingInput,
    ) -> PyResult<Bound<'py, PyArray2<usize>>> {
        let x = dense(x)?;
        Ok(py
            .detach(|| self.0.apply_nodes(x))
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
