use super::{Y, features::Input, invalid, kernels, state};
use numpy::{IntoPyArray, PyArray1};
use pyo3::prelude::*;
use sklearn_rust::svm::{OneClassSVM, OneClassSVMFit};

#[pyclass(frozen, module = "sklearn_rust._native")]
#[derive(serde::Serialize, serde::Deserialize)]
pub struct OneClass(OneClassSVMFit);

#[pymethods]
impl OneClass {
    fn __deepcopy__(&self, py: Python<'_>, _memo: &Bound<'_, PyAny>) -> Self {
        py.detach(|| Self(self.0.clone()))
    }

    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<state::Reduction<'py>> {
        state::reduce(py, self)
    }

    #[new]
    fn new(
        py: Python<'_>,
        x: &Input,
        kernel: kernels::Options,
        solver: (f64, f64, Option<usize>, bool, usize),
        weights: Option<Y<'_>>,
    ) -> PyResult<Self> {
        let (nu, tol, limit, shrinking, cache_bytes) = solver;
        let mut cfg =
            OneClassSVM::new(nu).with_kernel(kernels::kernel(kernel, x.view().shape().1)?);
        cfg.options.tol = tol;
        cfg.options.cache_bytes = cache_bytes;
        if let Some(limit) = limit {
            cfg.options.max_iter = limit;
        }
        let w = weights.map(|v| v.as_array().to_owned());
        py.detach(|| cfg.fit_with_reference_updates(x.view(), w.as_ref(), shrinking))
            .map(Self)
            .map_err(invalid)
    }

    fn parameters<'py>(&self, py: Python<'py>) -> kernels::SupportParameters<'py> {
        kernels::support_parameters(py, &self.0.model)
    }

    fn scores<'py>(
        &self,
        py: Python<'py>,
        x: &Input,
        decision: bool,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        Ok(py
            .detach(|| {
                if decision {
                    self.0.decision_function(x.view())
                } else {
                    self.0.score_samples(x.view())
                }
            })
            .map_err(invalid)?
            .into_pyarray(py))
    }
}
