//! Epsilon-SVR with an unregularized intercept and a signed kernel expansion.
use super::{Y, features::Input, invalid, kernels, state};
use numpy::{IntoPyArray, PyArray1};
use pyo3::prelude::*;
use sklearn_rust::svm::{SVR, SVRFit};

#[pyclass(frozen, module = "sklearn_rust._native")]
#[derive(serde::Serialize, serde::Deserialize)]
pub struct KernelSvr(SVRFit);

#[pymethods]
impl KernelSvr {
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
        y: Y<'_>,
        kernel: kernels::Options,
        loss: (f64, f64),
        solver: (f64, Option<usize>, bool, usize),
        weights: Option<Y<'_>>,
    ) -> PyResult<Self> {
        let (tol, limit, shrinking, cache_bytes) = solver;
        let (c, epsilon) = loss;
        let mut cfg = SVR::new(c).with_kernel(kernels::kernel(kernel, x.view().shape().1)?);
        cfg.epsilon = epsilon;
        cfg.options.tol = tol;
        cfg.options.cache_bytes = cache_bytes;
        if let Some(limit) = limit {
            cfg.options.max_iter = limit;
        }
        let y = y.as_array().to_owned();
        let w = weights.map(|v| v.as_array().to_owned());
        py.detach(|| cfg.fit_with_reference_updates(x.view(), &y, w.as_ref(), shrinking))
            .map(Self)
            .map_err(invalid)
    }

    fn parameters<'py>(&self, py: Python<'py>) -> kernels::SupportParameters<'py> {
        kernels::support_parameters(py, &self.0.model)
    }

    fn predict<'py>(&self, py: Python<'py>, x: &Input) -> PyResult<Bound<'py, PyArray1<f64>>> {
        Ok(py
            .detach(|| self.0.predict(x.view()))
            .map_err(invalid)?
            .into_pyarray(py))
    }
}
