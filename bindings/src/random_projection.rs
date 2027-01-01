use super::{
    features::{Input, output},
    invalid,
};
use numpy::{IntoPyArray, PyArray2};
use pyo3::prelude::*;
use sklearn_rust::{
    csr::Features,
    random_projection::{
        GaussianRandomProjection, RandomProjection, SparseRandomProjection,
        johnson_lindenstrauss_min_dim,
    },
};

#[pyfunction]
pub fn jl_dimension(n: usize, eps: f64) -> PyResult<usize> {
    johnson_lindenstrauss_min_dim(n, eps).map_err(invalid)
}

#[pyclass(frozen)]
pub struct RandomAxes(RandomProjection);

#[pymethods]
impl RandomAxes {
    #[new]
    #[pyo3(signature = (x, n_components, eps, seed, sparse, density, *, single_precision=false))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        x: &Input,
        n_components: Option<usize>,
        eps: f64,
        seed: u32,
        sparse: bool,
        density: Option<f64>,
        single_precision: bool,
    ) -> PyResult<Self> {
        py.detach(|| {
            let model = if sparse {
                SparseRandomProjection {
                    n_components,
                    eps,
                    seed,
                    density,
                }
                .fit(x.view())
            } else {
                GaussianRandomProjection {
                    n_components,
                    eps,
                    seed,
                }
                .fit(x.view())
            }?;
            if single_precision {
                model.into_f32_components()
            } else {
                Ok(model)
            }
        })
        .map(Self)
        .map_err(invalid)
    }

    fn dimensions(&self) -> (usize, Option<f64>) {
        (self.0.n_components(), self.0.density())
    }

    fn components<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        match self.0.components() {
            Features::Dense(a) => Ok(a.clone().into_pyarray(py).into_any()),
            Features::Sparse(a) => output(py, a.clone(), true),
        }
    }

    fn inverse_components<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let a = py
            .detach(|| self.0.inverse_components().cloned())
            .map_err(invalid)?;
        Ok(a.into_pyarray(py))
    }

    fn transform<'py>(
        &self,
        py: Python<'py>,
        x: &Input,
        dense_output: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        if !dense_output
            && let (Features::Sparse(a), Features::Sparse(_)) = (x.view(), self.0.components())
        {
            let z = py.detach(|| self.0.transform_sparse(a)).map_err(invalid)?;
            return output(py, z, true);
        }
        let z = py.detach(|| self.0.transform(x.view())).map_err(invalid)?;
        Ok(z.into_pyarray(py).into_any())
    }

    fn inverse_transform<'py>(
        &self,
        py: Python<'py>,
        x: &Input,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let z = py
            .detach(|| self.0.inverse_transform(x.view()))
            .map_err(invalid)?;
        Ok(z.into_pyarray(py))
    }
}
