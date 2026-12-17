//! Fixed and learned epsilon tubes share a signed predictor and checkpoint.
use super::{Y, features::Input, invalid, kernels, state};
use numpy::{IntoPyArray, PyArray1};
use pyo3::prelude::*;
use sklearn_rust::svm::{KernelOptions, NuSVR, SVR, SVRFit};

type Solver = (f64, Option<usize>, bool, usize);

fn options(x: &Input, kernel: kernels::Options, solver: Solver) -> PyResult<KernelOptions> {
    let (tol, limit, _, cache_bytes) = solver;
    Ok(KernelOptions {
        kernel: Some(kernels::kernel(kernel, x.view().shape().1)?),
        tol,
        cache_bytes,
        max_iter: limit.unwrap_or_else(|| KernelOptions::default().max_iter),
    })
}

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
        solver: Solver,
        weights: Option<Y<'_>>,
    ) -> PyResult<Self> {
        let (c, epsilon) = loss;
        let cfg = SVR {
            c,
            epsilon,
            options: options(x, kernel, solver)?,
        };
        let y = y.as_array().to_owned();
        let w = weights.map(|v| v.as_array().to_owned());
        py.detach(|| cfg.fit_with_reference_updates(x.view(), &y, w.as_ref(), solver.2))
            .map(Self)
            .map_err(invalid)
    }

    #[staticmethod]
    fn nu(
        py: Python<'_>,
        x: &Input,
        y: Y<'_>,
        kernel: kernels::Options,
        loss: (f64, f64),
        solver: Solver,
        weights: Option<Y<'_>>,
    ) -> PyResult<Self> {
        let (c, nu) = loss;
        let cfg = NuSVR {
            c,
            nu,
            options: options(x, kernel, solver)?,
        };
        let y = y.as_array().to_owned();
        let w = weights.map(|v| v.as_array().to_owned());
        py.detach(|| cfg.fit_with_reference_updates(x.view(), &y, w.as_ref(), solver.2))
            .map(Self)
            .map_err(invalid)
    }

    #[getter]
    fn epsilon(&self) -> f64 {
        self.0.epsilon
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
