use super::{
    Y,
    features::{Input, output},
    invalid, state,
};
use numpy::{IntoPyArray, PyArray2};
use pyo3::prelude::*;
use sklearn_rust::ensemble::{EmbeddingOptions, FittedRandomTreesEmbedding, RandomTreesEmbedding};

#[pyclass(frozen, module = "sklearn_rust._native")]
#[derive(serde::Serialize, serde::Deserialize)]
pub struct TreeEmbedding(FittedRandomTreesEmbedding);

#[pymethods]
impl TreeEmbedding {
    #[new]
    fn new(
        py: Python<'_>,
        x: &Input,
        n_estimators: usize,
        max_depth: Option<usize>,
        limits: (usize, usize, f64),
        seed: u64,
        weights: Option<Y<'_>>,
    ) -> PyResult<Self> {
        let (min_samples_split, min_samples_leaf, min_weight_fraction_leaf) = limits;
        let options = EmbeddingOptions {
            with_replacement: true,
            min_samples_split,
            min_samples_leaf,
            min_weight_fraction_leaf,
        };
        let weights = weights.map(|w| w.as_array().to_owned());
        py.detach(|| {
            RandomTreesEmbedding::new()
                .with_n_estimators(n_estimators)
                .with_max_depth(max_depth.unwrap_or(usize::MAX))
                .with_random_state(seed)
                .fit_with_options(x.view(), options, weights.as_ref())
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

    fn transform<'py>(
        &self,
        py: Python<'py>,
        x: &Input,
        sparse: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let z = py.detach(|| self.0.transform(x.view())).map_err(invalid)?;
        output(py, z, sparse)
    }

    fn apply<'py>(&self, py: Python<'py>, x: &Input) -> PyResult<Bound<'py, PyArray2<usize>>> {
        Ok(py
            .detach(|| self.0.apply_nodes(x.view()))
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
