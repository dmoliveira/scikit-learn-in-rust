use super::{Classes, Y, features::Input, invalid, state, tree};
use numpy::{IntoPyArray, PyArray2};
use pyo3::prelude::*;
use sklearn_rust::ensemble::{
    AdaBoostClassifier, AdaBoostLoss, AdaBoostOptions, AdaBoostRegressor, FittedAdaBoostClassifier,
    FittedAdaBoostRegressor,
};

type Settings = (usize, f64, u32);

fn options((n_estimators, learning_rate, random_state): Settings) -> AdaBoostOptions {
    AdaBoostOptions {
        n_estimators,
        learning_rate,
        random_state,
    }
}

#[derive(Clone, serde::Serialize, serde::Deserialize)]
enum Model {
    Class(FittedAdaBoostClassifier),
    Number(FittedAdaBoostRegressor),
}

#[pyclass(frozen, module = "sklearn_rust._native")]
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Ada(Model);

#[pymethods]
impl Ada {
    #[staticmethod]
    fn classifier(
        py: Python<'_>,
        x: &Input,
        y: Classes<'_>,
        settings: Settings,
        w: Option<Y<'_>>,
    ) -> PyResult<Self> {
        let cfg = AdaBoostClassifier {
            options: options(settings),
            ..Default::default()
        };
        let y = y.as_array().to_owned();
        let w = tree::weights(w, y.len());
        py.detach(|| cfg.fit_with_sample_weight(x.view(), &y, &w))
            .map(|m| Self(Model::Class(m)))
            .map_err(invalid)
    }

    #[staticmethod]
    fn regressor(
        py: Python<'_>,
        x: &Input,
        y: Y<'_>,
        settings: Settings,
        loss: &str,
        w: Option<Y<'_>>,
    ) -> PyResult<Self> {
        let loss = match loss {
            "linear" => AdaBoostLoss::Linear,
            "square" => AdaBoostLoss::Square,
            "exponential" => AdaBoostLoss::Exponential,
            _ => return Err(invalid("expected 'linear', 'square', or 'exponential'")),
        };
        let cfg = AdaBoostRegressor {
            options: options(settings),
            loss,
            ..Default::default()
        };
        let y = y.as_array().to_owned();
        let w = tree::weights(w, y.len());
        py.detach(|| cfg.fit_with_sample_weight(x.view(), &y, &w))
            .map(|m| Self(Model::Number(m)))
            .map_err(invalid)
    }

    fn stats(&self) -> (Vec<f64>, Vec<f64>) {
        let (weights, errors) = match &self.0 {
            Model::Class(m) => (m.estimator_weights(), m.estimator_errors()),
            Model::Number(m) => (m.estimator_weights(), m.estimator_errors()),
        };
        (weights.to_vec(), errors.to_vec())
    }

    fn predict<'py>(&self, py: Python<'py>, x: &Input) -> PyResult<Bound<'py, PyAny>> {
        Ok(match &self.0 {
            Model::Class(m) => py
                .detach(|| m.predict(x.view()))
                .map_err(invalid)?
                .into_pyarray(py)
                .into_any(),
            Model::Number(m) => py
                .detach(|| m.predict(x.view()))
                .map_err(invalid)?
                .into_pyarray(py)
                .into_any(),
        })
    }

    fn scores<'py>(
        &self,
        py: Python<'py>,
        x: &Input,
        probabilities: bool,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let Model::Class(m) = &self.0 else {
            return Err(invalid("expected a classifier"));
        };
        Ok(py
            .detach(|| {
                if probabilities {
                    m.predict_proba(x.view())
                } else {
                    m.decision_function(x.view())
                }
            })
            .map_err(invalid)?
            .into_pyarray(py))
    }

    fn __deepcopy__(&self, py: Python<'_>, _memo: &Bound<'_, PyAny>) -> Self {
        py.detach(|| Self(self.0.clone()))
    }

    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<state::Reduction<'py>> {
        state::reduce(py, self)
    }
}
