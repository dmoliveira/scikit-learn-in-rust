use super::{X, Y, features::Input, invalid, state};
use numpy::{IntoPyArray, PyArray1, PyArray2, ToPyArray};
use pyo3::{prelude::*, types::PyDict};
use sklearn_rust::decomposition::{
    FactorAnalysis, FactorModel, FactorRotation, FactorSolver, FastICA, IcaAlgorithm, IcaContrast,
    IcaSolver, IcaWhiten, IndependentSources,
};

#[derive(Clone, serde::Serialize, serde::Deserialize)]
enum Model {
    Independent(IndependentSources),
    Gaussian(FactorModel),
}

#[pyclass(frozen, module = "sklearn_rust._native")]
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Latent(Model);

type Settings = (Option<usize>, usize, f64, u32);
type IcaOptions<'a> = (&'a str, Option<&'a str>, Bound<'a, PyAny>, f64, &'a str);

impl Latent {
    fn factors(&self) -> PyResult<&FactorModel> {
        match &self.0 {
            Model::Gaussian(model) => Ok(model),
            _ => Err(invalid("expected Gaussian factors")),
        }
    }
}

#[pymethods]
impl Latent {
    fn __deepcopy__(&self, py: Python<'_>, _memo: &Bound<'_, PyAny>) -> Self {
        py.detach(|| Self(self.0.clone()))
    }

    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<state::Reduction<'py>> {
        state::reduce(py, self)
    }

    #[staticmethod]
    #[pyo3(signature = (x, settings, options, init, single=false))]
    fn ica(
        py: Python<'_>,
        x: X<'_>,
        settings: Settings,
        options: IcaOptions<'_>,
        init: Option<X<'_>>,
        single: bool,
    ) -> PyResult<Self> {
        let (n_components, max_iter, tol, seed) = settings;
        let (algorithm, whitening, fun, alpha, solver) = options;
        let callback = fun.is_callable().then(|| fun.clone().unbind());
        let cfg = FastICA {
            n_components,
            max_iter,
            tol,
            seed,
            algorithm: match algorithm {
                "parallel" => IcaAlgorithm::Parallel,
                "deflation" => IcaAlgorithm::Deflation,
                _ => return Err(invalid("expected parallel or deflation")),
            },
            whiten: match whitening {
                Some("unit-variance") => IcaWhiten::UnitVariance,
                Some("arbitrary-variance") => IcaWhiten::ArbitraryVariance,
                None => IcaWhiten::None,
                _ => {
                    return Err(invalid(
                        "expected unit-variance, arbitrary-variance or False",
                    ));
                }
            },
            contrast: match fun.extract::<&str>() {
                Ok("logcosh") => IcaContrast::LogCosh(alpha),
                Ok("exp") => IcaContrast::Exp,
                Ok("cube") => IcaContrast::Cube,
                _ if callback.is_some() => FastICA::default().contrast,
                _ => return Err(invalid("expected logcosh, exp, cube or a callable")),
            },
            solver: match solver {
                "svd" => IcaSolver::Svd,
                "eigh" => IcaSolver::Eigh,
                _ => return Err(invalid("expected svd or eigh")),
            },
        };
        let x = x.as_array().to_owned();
        let init = init.map(|a| a.as_array().to_owned());
        let model = py.detach(|| {
            let Some(fun) = callback else {
                return cfg.fit_with_init(&x, init.as_ref()).map_err(invalid);
            };
            cfg.fit_with_contrast(
                &x,
                init.as_ref(),
                |sources| {
                    Python::attach(|py| {
                        let result = fun.bind(py).call1((sources.into_pyarray(py),))?;
                        let (g, derivative) = result.extract::<(X<'_>, Y<'_>)>()?;
                        Ok((g.as_array().to_owned(), derivative.as_array().to_owned()))
                    })
                },
                invalid,
            )
        })?;
        let model = if single {
            py.detach(|| model.into_f32_maps()).map_err(invalid)?
        } else {
            model
        };
        Ok(Self(Model::Independent(model)))
    }

    #[staticmethod]
    fn factor(
        py: Python<'_>,
        x: X<'_>,
        settings: Settings,
        options: (&str, usize, Option<&str>),
        noise: Option<Y<'_>>,
    ) -> PyResult<Self> {
        let (n_components, max_iter, tol, seed) = settings;
        let (method, iterated_power, rotation) = options;
        let cfg = FactorAnalysis {
            n_components,
            max_iter,
            tol,
            noise_variance_init: noise.map(|a| a.as_array().to_owned()),
            solver: match method {
                "lapack" => FactorSolver::Exact,
                "randomized" => FactorSolver::Randomized {
                    iterated_power,
                    seed,
                },
                _ => return Err(invalid("expected lapack or randomized")),
            },
            rotation: match rotation {
                Some("varimax") => Some(FactorRotation::Varimax),
                Some("quartimax") => Some(FactorRotation::Quartimax),
                None => None,
                _ => return Err(invalid("expected varimax, quartimax or None")),
            },
        };
        let x = x.as_array().to_owned();
        py.detach(|| cfg.fit(&x))
            .map(Model::Gaussian)
            .map(Self)
            .map_err(invalid)
    }

    fn attributes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        let (axes, steps, converged) = match &self.0 {
            Model::Independent(m) => {
                if let Some(whitening) = m.whitening() {
                    out.set_item("mean_", m.mean().to_pyarray(py))?;
                    out.set_item("whitening_", whitening.to_pyarray(py))?;
                }
                out.set_item("mixing_", m.mixing().to_pyarray(py))?;
                (m.components(), m.n_iter, m.converged)
            }
            Model::Gaussian(m) => {
                out.set_item("mean_", m.mean().to_pyarray(py))?;
                out.set_item("loglike_", m.loglike())?;
                out.set_item("noise_variance_", m.noise_variance().to_pyarray(py))?;
                (m.components(), m.n_iter(), m.converged)
            }
        };
        out.set_item("components_", axes.to_pyarray(py))?;
        out.set_item("n_iter_", steps)?;
        out.set_item("converged_", converged)?;
        Ok(out)
    }

    fn transform<'py>(&self, py: Python<'py>, x: &Input) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let z = py
            .detach(|| match &self.0 {
                Model::Independent(m) => m.transform(x.view()),
                Model::Gaussian(m) => m.transform(x.view()),
            })
            .map_err(invalid)?;
        Ok(z.into_pyarray(py))
    }

    fn inverse<'py>(&self, py: Python<'py>, z: X<'_>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let z = z.as_array().to_owned();
        let x = py
            .detach(|| match &self.0 {
                Model::Independent(m) => m.inverse_transform(&z),
                Model::Gaussian(m) => m.inverse_transform(&z),
            })
            .map_err(invalid)?;
        Ok(x.into_pyarray(py))
    }

    fn covariance<'py>(
        &self,
        py: Python<'py>,
        precision: bool,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let m = self.factors()?;
        Ok(py
            .detach(|| {
                if precision {
                    m.get_precision()
                } else {
                    m.get_covariance()
                }
            })
            .into_pyarray(py))
    }

    fn score_samples<'py>(&self, py: Python<'py>, x: X<'_>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let m = self.factors()?;
        let x = x.as_array().to_owned();
        Ok(py
            .detach(|| m.score_samples(&x))
            .map_err(invalid)?
            .into_pyarray(py))
    }
}
