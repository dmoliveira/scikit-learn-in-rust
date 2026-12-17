use super::{Classes, X, Y, features::Input, invalid, state};
use numpy::{IntoPyArray, PyArray1, PyArray2};
use pyo3::prelude::*;
use sklearn_rust::naive_bayes::{
    BernoulliNB, CategoricalModel, CategoricalNB, ComplementNB, DiscreteModel, DiscreteOptions,
    MultinomialNB,
};

fn prior(values: Option<Y<'_>>) -> Option<Vec<f64>> {
    values.map(|v| v.as_array().to_vec())
}

type CategorySettings = (f64, bool, Vec<usize>);
fn categories((alpha, fit_prior, min_categories): CategorySettings) -> CategoricalNB {
    CategoricalNB {
        alpha,
        fit_prior,
        min_categories,
    }
}

#[pyclass(module = "sklearn_rust._native")]
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Categories(CategoricalModel);

#[pymethods]
impl Categories {
    fn __deepcopy__(&self, py: Python<'_>, _memo: &Bound<'_, PyAny>) -> Self {
        py.detach(|| Self(self.0.clone()))
    }

    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<state::Reduction<'py>> {
        state::reduce(py, self)
    }

    #[new]
    #[pyo3(signature = (x, y, n_classes, settings, class_prior, weights=None))]
    fn new(
        py: Python<'_>,
        x: X<'_>,
        y: Classes<'_>,
        n_classes: usize,
        settings: CategorySettings,
        class_prior: Option<Y<'_>>,
        weights: Option<Y<'_>>,
    ) -> PyResult<Self> {
        let cfg = categories(settings);
        let masses = prior(class_prior);
        let weights = weights.map(|w| w.as_array().to_owned());
        let (x, y) = (x.as_array().to_owned(), y.as_array().to_owned());
        let labels: Vec<_> = (0..n_classes).collect();
        py.detach(|| cfg.fit_with_prior_and_weights(&x, &y, &labels, masses, weights.as_ref()))
            .map(Self)
            .map_err(invalid)
    }
    #[pyo3(signature = (x, y, settings, class_prior, weights=None))]
    fn update(
        &mut self,
        py: Python<'_>,
        x: X<'_>,
        y: Classes<'_>,
        settings: CategorySettings,
        class_prior: Option<Y<'_>>,
        weights: Option<Y<'_>>,
    ) -> PyResult<()> {
        let (x, y) = (x.as_array().to_owned(), y.as_array().to_owned());
        let masses = prior(class_prior);
        let weights = weights.map(|w| w.as_array().to_owned());
        py.detach(|| {
            self.0.partial_fit_with_prior_and_weights(
                &x,
                &y,
                categories(settings),
                masses,
                weights.as_ref(),
            )
        })
        .map_err(invalid)
    }
    fn class_count(&self) -> Vec<f64> {
        self.0.class_count().to_vec()
    }
    fn class_log_prior(&self) -> Vec<f64> {
        self.0.class_log_prior().to_vec()
    }
    fn n_categories(&self) -> Vec<usize> {
        self.0.batch_categories().to_vec()
    }
    fn predict<'py>(&self, py: Python<'py>, x: X<'_>) -> PyResult<Bound<'py, PyArray1<usize>>> {
        let x = x.as_array().to_owned();
        Ok(py
            .detach(|| self.0.predict(&x))
            .map_err(invalid)?
            .into_pyarray(py))
    }
    fn probabilities<'py>(
        &self,
        py: Python<'py>,
        x: X<'_>,
        log: bool,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let x = x.as_array().to_owned();
        Ok(py
            .detach(|| {
                if log {
                    self.0.predict_log_proba(&x)
                } else {
                    self.0.predict_proba(&x)
                }
            })
            .map_err(invalid)?
            .into_pyarray(py))
    }
}

type Settings<'a> = (&'a str, f64, bool, Option<f64>, bool);
fn discrete((kind, alpha, fit_prior, binarize, norm): Settings<'_>) -> PyResult<DiscreteOptions> {
    Ok(match kind {
        "binary" => BernoulliNB {
            alpha,
            binarize,
            fit_prior,
        }
        .into(),
        "counts" => MultinomialNB { alpha, fit_prior }.into(),
        "complement" => {
            DiscreteOptions::from(ComplementNB { alpha, norm }).with_fit_prior(fit_prior)
        }
        _ => return Err(invalid("unknown likelihood")),
    })
}

#[pyclass(module = "sklearn_rust._native")]
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Discrete(DiscreteModel);

#[pymethods]
impl Discrete {
    fn __deepcopy__(&self, py: Python<'_>, _memo: &Bound<'_, PyAny>) -> Self {
        py.detach(|| Self(self.0.clone()))
    }

    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<state::Reduction<'py>> {
        state::reduce(py, self)
    }

    #[new]
    #[pyo3(signature = (x, y, n_classes, settings, class_prior, weights=None))]
    fn new(
        py: Python<'_>,
        x: &Input,
        y: Classes<'_>,
        n_classes: usize,
        settings: Settings<'_>,
        class_prior: Option<Y<'_>>,
        weights: Option<Y<'_>>,
    ) -> PyResult<Self> {
        let cfg = discrete(settings)?;
        let masses = prior(class_prior);
        let weights = weights.map(|w| w.as_array().to_owned());
        let labels: Vec<_> = (0..n_classes).collect();
        let y = y.as_array().to_owned();
        py.detach(|| {
            cfg.fit_with_prior_and_weights(x.view(), &y, &labels, masses, weights.as_ref())
        })
        .map(Self)
        .map_err(invalid)
    }
    #[pyo3(signature = (x, y, settings, class_prior, weights=None))]
    fn update(
        &mut self,
        py: Python<'_>,
        x: &Input,
        y: Classes<'_>,
        settings: Settings<'_>,
        class_prior: Option<Y<'_>>,
        weights: Option<Y<'_>>,
    ) -> PyResult<()> {
        let cfg = discrete(settings)?;
        let masses = prior(class_prior);
        let weights = weights.map(|w| w.as_array().to_owned());
        let y = y.as_array().to_owned();
        py.detach(|| {
            self.0
                .partial_fit_with_prior_and_weights(x.view(), &y, cfg, masses, weights.as_ref())
        })
        .map_err(invalid)
    }
    fn class_count(&self) -> Vec<f64> {
        self.0.class_count().to_vec()
    }
    fn class_log_prior(&self) -> Vec<f64> {
        self.0.class_log_prior().to_vec()
    }
    fn feature_count<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        self.0.feature_count().clone().into_pyarray(py)
    }
    fn feature_log_prob<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        self.0.feature_log_prob().clone().into_pyarray(py)
    }
    fn predict<'py>(&self, py: Python<'py>, x: &Input) -> PyResult<Bound<'py, PyArray1<usize>>> {
        Ok(py
            .detach(|| self.0.predict(x.view()))
            .map_err(invalid)?
            .into_pyarray(py))
    }
    fn probabilities<'py>(
        &self,
        py: Python<'py>,
        x: &Input,
        log: bool,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        Ok(py
            .detach(|| {
                if log {
                    self.0.predict_log_proba(x.view())
                } else {
                    self.0.predict_proba(x.view())
                }
            })
            .map_err(invalid)?
            .into_pyarray(py))
    }
}
