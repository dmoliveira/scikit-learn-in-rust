use super::{X, features::Input, invalid, state};
use numpy::{IntoPyArray, PyArray2, ToPyArray};
use pyo3::{prelude::*, types::PyDict};
use sklearn_rust::decomposition::{
    CodingAlgorithm, DictionaryLearning, DictionaryMethod, DictionaryStopping,
    MiniBatchDictionaryLearning, MiniBatchSparsePCA, MiniBatchTraining, SparseCoder, SparseCoding,
    SparsePCA, SparseProjection,
};

type Settings<'a> = (Option<usize>, f64, usize, f64, &'a str, u32);
type Encoding<'a> = (&'a str, Option<usize>, Option<f64>, bool, bool, usize);
type Array<'py> = Bound<'py, PyArray2<f64>>;

fn method(name: &str) -> PyResult<DictionaryMethod> {
    match name {
        "cd" => Ok(DictionaryMethod::CoordinateDescent),
        "lars" => Ok(DictionaryMethod::Lars),
        _ => Err(invalid("expected cd or lars")),
    }
}

fn coding(options: Encoding<'_>) -> PyResult<SparseCoding> {
    let (name, n_nonzero_coefs, alpha, split_sign, positive, max_iter) = options;
    let algorithm = match name {
        "omp" => CodingAlgorithm::Omp,
        "lars" => CodingAlgorithm::Lars,
        "lasso_lars" => CodingAlgorithm::LassoLars,
        "lasso_cd" => CodingAlgorithm::LassoCd,
        "threshold" => CodingAlgorithm::Threshold,
        _ => return Err(invalid("unknown sparse coding algorithm")),
    };
    Ok(SparseCoding {
        algorithm,
        n_nonzero_coefs,
        alpha,
        split_sign,
        positive,
        max_iter,
    })
}

#[pyfunction]
pub fn sparse_code<'py>(
    py: Python<'py>,
    x: X<'_>,
    dictionary: X<'_>,
    options: Encoding<'_>,
    inverse: bool,
) -> PyResult<Array<'py>> {
    let cfg = coding(options)?;
    let (x, d) = (x.as_array().to_owned(), dictionary.as_array().to_owned());
    let out = py
        .detach(|| {
            if inverse {
                cfg.inverse_transform(&x, &d)
            } else {
                cfg.transform(&x, &d)
            }
        })
        .map_err(invalid)?;
    Ok(out.into_pyarray(py))
}

#[pyfunction]
#[pyo3(signature = (x, settings, options, positive_dict, init, single=false))]
pub fn learn_dictionary<'py>(
    py: Python<'py>,
    x: X<'_>,
    settings: Settings<'_>,
    options: Encoding<'_>,
    positive_dict: bool,
    init: Option<(X<'_>, X<'_>)>,
    single: bool,
) -> PyResult<(Array<'py>, Array<'py>, Vec<f64>)> {
    let (n_components, alpha, max_iter, tol, name, seed) = settings;
    let cfg = DictionaryLearning {
        n_components,
        alpha,
        max_iter,
        tol,
        seed,
        method: method(name)?,
        coding: coding(options)?,
        positive_dict,
    };
    let x = x.as_array().to_owned();
    let pair = init.map(|(z, d)| (z.as_array().to_owned(), d.as_array().to_owned()));
    let (fit, z) = py
        .detach(|| {
            let (fit, z) = cfg.fit_transform_with_init(&x, pair.as_ref().map(|(z, d)| (z, d)))?;
            let fit = if single { fit.into_f32_atoms()? } else { fit };
            Ok::<_, &'static str>((fit, z))
        })
        .map_err(invalid)?;
    Ok((
        fit.components().to_pyarray(py),
        z.into_pyarray(py),
        fit.errors,
    ))
}

#[pyclass(frozen, module = "sklearn_rust._native")]
#[derive(serde::Serialize, serde::Deserialize)]
pub struct SparseAxes(SparseProjection);

#[pymethods]
impl SparseAxes {
    fn __deepcopy__(&self, py: Python<'_>, _memo: &Bound<'_, PyAny>) -> Self {
        py.detach(|| Self(self.0.clone()))
    }

    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<state::Reduction<'py>> {
        state::reduce(py, self)
    }

    #[new]
    #[pyo3(signature = (x, settings, ridge_alpha, init, single=false))]
    fn new(
        py: Python<'_>,
        x: X<'_>,
        settings: Settings<'_>,
        ridge_alpha: f64,
        init: Option<(X<'_>, X<'_>)>,
        single: bool,
    ) -> PyResult<Self> {
        let (n_components, alpha, max_iter, tol, name, seed) = settings;
        let cfg = SparsePCA {
            n_components,
            alpha,
            max_iter,
            tol,
            seed,
            ridge_alpha,
            method: method(name)?,
        };
        let x = x.as_array().to_owned();
        let pair = init.map(|(u, v)| (u.as_array().to_owned(), v.as_array().to_owned()));
        py.detach(|| {
            let model = cfg.fit_with_init(&x, pair.as_ref().map(|(u, v)| (u, v)))?;
            if single {
                model.into_f32_basis(ridge_alpha)
            } else {
                Ok(model)
            }
        })
        .map(Self)
        .map_err(invalid)
    }

    fn attributes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let m = &self.0;
        let out = PyDict::new(py);
        out.set_item("components_", m.components().to_pyarray(py))?;
        out.set_item("mean_", m.mean().to_pyarray(py))?;
        out.set_item("error_", &m.errors)?;
        out.set_item("n_iter_", m.n_iter())?;
        out.set_item("n_components_", m.components().nrows())?;
        Ok(out)
    }

    fn transform<'py>(&self, py: Python<'py>, x: &Input) -> PyResult<Array<'py>> {
        let z = py.detach(|| self.0.transform(x.view())).map_err(invalid)?;
        Ok(z.into_pyarray(py))
    }

    fn inverse<'py>(&self, py: Python<'py>, z: X<'_>) -> PyResult<Array<'py>> {
        let z = z.as_array().to_owned();
        let x = py
            .detach(|| self.0.inverse_transform(&z))
            .map_err(invalid)?;
        Ok(x.into_pyarray(py))
    }
}

#[pyclass(frozen)]
pub struct MiniBatchDict(SparseCoder, usize, usize);

#[pymethods]
impl MiniBatchDict {
    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (x, n_components, alpha, batch_size, epochs, seed, shuffle=true, initial=None, training=None, single=false, stopping=None))]
    fn new(
        py: Python<'_>,
        x: X<'_>,
        n_components: usize,
        alpha: f64,
        batch_size: usize,
        epochs: usize,
        seed: u64,
        shuffle: bool,
        initial: Option<X<'_>>,
        training: Option<(&str, bool, bool)>,
        single: bool,
        stopping: Option<(f64, Option<usize>)>,
    ) -> PyResult<Self> {
        let cfg = MiniBatchDictionaryLearning {
            n_components,
            alpha,
            batch_size,
            epochs,
            seed,
        };
        let x = x.as_array().to_owned();
        let initial = initial.map(|d| d.as_array().to_owned());
        let (solver, positive_code, positive_dict) = training.unwrap_or(("cd", false, false));
        let options = MiniBatchTraining {
            method: method(solver)?,
            positive_code,
            positive_dict,
            shuffle,
        };
        let (tol, max_no_improvement) = stopping.unwrap_or_default();
        py.detach(|| {
            let fit = cfg.fit_with_stopping(
                &x,
                initial.as_ref(),
                options,
                DictionaryStopping {
                    tol,
                    max_no_improvement,
                },
            )?;
            let coder = if single {
                fit.coder.into_f32_atoms()?
            } else {
                fit.coder
            };
            Ok(Self(coder, fit.steps, fit.epochs))
        })
        .map_err(invalid)
    }

    fn progress(&self) -> (usize, usize) {
        (self.1, self.2)
    }

    fn components<'py>(&self, py: Python<'py>) -> Array<'py> {
        self.0.dictionary.to_pyarray(py)
    }

    #[pyo3(signature = (x, options=None))]
    fn transform<'py>(
        &self,
        py: Python<'py>,
        x: X<'_>,
        options: Option<Encoding<'_>>,
    ) -> PyResult<Array<'py>> {
        let x = x.as_array().to_owned();
        let opts = options.map(coding).transpose()?;
        Ok(py
            .detach(|| match opts {
                Some(settings) => self.0.transform_with(&x, settings),
                None => self.0.transform(&x),
            })
            .map_err(invalid)?
            .into_pyarray(py))
    }

    #[pyo3(signature = (z, split_sign=false))]
    fn inverse<'py>(&self, py: Python<'py>, z: X<'_>, split_sign: bool) -> PyResult<Array<'py>> {
        let z = z.as_array().to_owned();
        let settings = SparseCoding {
            split_sign,
            ..Default::default()
        };
        Ok(py
            .detach(|| settings.inverse_transform(&z, &self.0.dictionary))
            .map_err(invalid)?
            .into_pyarray(py))
    }
}

#[pyclass(frozen, module = "sklearn_rust._native")]
#[derive(serde::Serialize, serde::Deserialize)]
pub struct MiniBatchSparseAxes(SparseProjection);

#[pymethods]
impl MiniBatchSparseAxes {
    fn __deepcopy__(&self, py: Python<'_>, _memo: &Bound<'_, PyAny>) -> Self {
        py.detach(|| Self(self.0.clone()))
    }

    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<state::Reduction<'py>> {
        state::reduce(py, self)
    }

    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (x, n_components, alpha, batch_size, epochs, seed, ridge_alpha=0.01, shuffle=true, solver="cd", single=false))]
    fn new(
        py: Python<'_>,
        x: X<'_>,
        n_components: usize,
        alpha: f64,
        batch_size: usize,
        epochs: usize,
        seed: u64,
        ridge_alpha: f64,
        shuffle: bool,
        solver: &str,
        single: bool,
    ) -> PyResult<Self> {
        Ok(Self::fit(
            py,
            x,
            (n_components, alpha, batch_size, epochs, seed),
            ridge_alpha,
            shuffle,
            solver,
            single,
            (0., None),
        )?
        .0)
    }

    // Return the epoch count separately so saved projections keep their layout.
    #[staticmethod]
    #[allow(clippy::too_many_arguments)]
    fn fit(
        py: Python<'_>,
        x: X<'_>,
        settings: (usize, f64, usize, usize, u64),
        ridge_alpha: f64,
        shuffle: bool,
        solver: &str,
        single: bool,
        stopping: (f64, Option<usize>),
    ) -> PyResult<(Self, usize)> {
        let (n_components, alpha, batch_size, epochs, seed) = settings;
        let (tol, max_no_improvement) = stopping;
        let cfg = MiniBatchSparsePCA(MiniBatchDictionaryLearning {
            n_components,
            alpha,
            batch_size,
            epochs,
            seed,
        });
        let x = x.as_array().to_owned();
        let solver = method(solver)?;
        py.detach(|| {
            let (model, count) = cfg.fit_with_stopping(
                &x,
                ridge_alpha,
                shuffle,
                solver,
                DictionaryStopping {
                    tol,
                    max_no_improvement,
                },
            )?;
            let model = if single {
                model.into_f32_basis(ridge_alpha)?
            } else {
                model
            };
            Ok((Self(model), count))
        })
        .map_err(invalid)
    }

    fn components<'py>(&self, py: Python<'py>) -> Array<'py> {
        self.0.components().to_pyarray(py)
    }

    fn mean<'py>(&self, py: Python<'py>) -> Bound<'py, numpy::PyArray1<f64>> {
        self.0.mean().to_pyarray(py)
    }

    fn transform<'py>(&self, py: Python<'py>, x: &Input) -> PyResult<Array<'py>> {
        Ok(py
            .detach(|| self.0.transform(x.view()))
            .map_err(invalid)?
            .into_pyarray(py))
    }

    fn inverse<'py>(&self, py: Python<'py>, z: X<'_>) -> PyResult<Array<'py>> {
        let z = z.as_array().to_owned();
        Ok(py
            .detach(|| self.0.inverse_transform(&z))
            .map_err(invalid)?
            .into_pyarray(py))
    }
}
