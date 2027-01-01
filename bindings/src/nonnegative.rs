use super::{X, features::Input, invalid, state};
use numpy::{IntoPyArray, PyArray2, ToPyArray};
use pyo3::{prelude::*, types::PyDict};
use sklearn_rust::decomposition::{
    MiniBatchNMF, NMF, NmfInit, NmfModel, NmfOptions, NmfSolver, OnlineNmf,
};

#[derive(Clone, serde::Serialize, serde::Deserialize)]
enum Model {
    Batch(NmfModel),
    Online(Box<OnlineNmf>),
}

#[pyclass(module = "sklearn_rust._native")]
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Nonnegative(Model);

type Settings<'a> = (
    Option<usize>,
    &'a str,
    f64,
    usize,
    f64,
    f64,
    Option<f64>,
    f64,
    u32,
);
type Mini = (usize, f64, Option<usize>, bool, usize, Option<usize>);
type Codes<'py> = Bound<'py, PyArray2<f64>>;

#[pymethods]
impl Nonnegative {
    fn __deepcopy__(&self, py: Python<'_>, _memo: &Bound<'_, PyAny>) -> Self {
        py.detach(|| Self(self.0.clone()))
    }

    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<state::Reduction<'py>> {
        state::reduce(py, self)
    }

    #[staticmethod]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (x, settings, solver, mini, init, partial, single=false))]
    fn fit<'py>(
        py: Python<'py>,
        x: &Input,
        settings: Settings<'_>,
        solver: &str,
        mini: Option<Mini>,
        init: Option<(X<'_>, X<'_>)>,
        partial: bool,
        single: bool,
    ) -> PyResult<(Self, Option<Codes<'py>>)> {
        let (n_components, method, beta_loss, max_iter, tol, alpha_w, alpha_h, l1_ratio, seed) =
            settings;
        let options = NmfOptions {
            n_components,
            beta_loss,
            max_iter,
            tol,
            alpha_w,
            alpha_h,
            l1_ratio,
            seed,
            init: match method {
                "auto" => NmfInit::Auto,
                "random" => NmfInit::Random,
                "nndsvd" => NmfInit::Nndsvd,
                "nndsvda" => NmfInit::Nndsvda,
                "nndsvdar" => NmfInit::Nndsvdar,
                _ => return Err(invalid("unknown NMF initialization")),
            },
        };
        let pair = init.map(|(w, h)| (w.as_array().to_owned(), h.as_array().to_owned()));
        let (model, codes) = py
            .detach(|| {
                let init = pair.as_ref().map(|(w, h)| (w, h));
                if let Some((
                    batch_size,
                    forget_factor,
                    max_no_improvement,
                    fresh_restarts,
                    fresh_restarts_max_iter,
                    transform_max_iter,
                )) = mini
                {
                    let cfg = MiniBatchNMF {
                        options,
                        batch_size,
                        forget_factor,
                        max_no_improvement,
                        fresh_restarts,
                        fresh_restarts_max_iter,
                        transform_max_iter,
                    };
                    if partial {
                        let model = cfg.partial_fit_with_init(x.view(), init)?;
                        let model = if single {
                            model.into_f32_components()?
                        } else {
                            model
                        };
                        Ok((Model::Online(Box::new(model)), None))
                    } else {
                        let (model, w) = cfg.fit_transform_with_init(x.view(), init)?;
                        let model = if single {
                            model.into_f32_components()?
                        } else {
                            model
                        };
                        Ok((Model::Online(Box::new(model)), Some(w)))
                    }
                } else {
                    let solver = match solver {
                        "cd" => NmfSolver::CoordinateDescent,
                        "shuffle" => NmfSolver::ShuffledCoordinateDescent,
                        "mu" => NmfSolver::Multiplicative,
                        _ => return Err("expected solver='cd' or 'mu'"),
                    };
                    let (model, w) =
                        NMF { options, solver }.fit_transform_with_init(x.view(), init)?;
                    let model = if single {
                        model.into_f32_components()?
                    } else {
                        model
                    };
                    Ok((Model::Batch(model), Some(w)))
                }
            })
            .map_err(invalid)?;
        Ok((Self(model), codes.map(|w| w.into_pyarray(py))))
    }

    #[pyo3(signature = (x, settings, single=false))]
    fn update(
        &mut self,
        py: Python<'_>,
        x: &Input,
        settings: (f64, f64, Option<f64>, f64, usize),
        single: bool,
    ) -> PyResult<()> {
        let Model::Online(fit) = &mut self.0 else {
            return Err(invalid("expected MiniBatchNMF"));
        };
        let mut cfg = fit.config();
        (
            cfg.options.tol,
            cfg.options.alpha_w,
            cfg.options.alpha_h,
            cfg.options.l1_ratio,
            cfg.fresh_restarts_max_iter,
        ) = settings;
        py.detach(|| {
            if single {
                fit.partial_fit_f32_with_config(x.view(), cfg)
            } else {
                fit.partial_fit_with_config(x.view(), cfg)
            }
        })
        .map_err(invalid)
    }

    fn attributes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        let (h, n_iter, err, converged) = match &self.0 {
            Model::Batch(m) => (
                m.components(),
                Some(m.n_iter),
                Some(m.reconstruction_err),
                m.converged,
            ),
            Model::Online(m) => {
                out.set_item("n_steps_", m.n_steps())?;
                (m.components(), m.n_iter, m.reconstruction_err, m.converged)
            }
        };
        if let (Some(iter), Some(error)) = (n_iter, err) {
            out.set_item("n_iter_", iter)?;
            out.set_item("reconstruction_err_", error)?;
            out.set_item("converged_", converged)?;
        }
        out.set_item("components_", h.to_pyarray(py))?;
        out.set_item("n_components_", h.nrows())?;
        Ok(out)
    }

    fn transform<'py>(&self, py: Python<'py>, x: &Input) -> PyResult<Codes<'py>> {
        let w = py
            .detach(|| match &self.0 {
                Model::Batch(m) => m.transform(x.view()),
                Model::Online(m) => m.transform(x.view()),
            })
            .map_err(invalid)?;
        Ok(w.into_pyarray(py))
    }

    fn inverse<'py>(&self, py: Python<'py>, w: X<'_>) -> PyResult<Codes<'py>> {
        let w = w.as_array().to_owned();
        let x = py
            .detach(|| match &self.0 {
                Model::Batch(m) => m.inverse_transform(&w),
                Model::Online(m) => m.inverse_transform(&w),
            })
            .map_err(invalid)?;
        Ok(x.into_pyarray(py))
    }
}
