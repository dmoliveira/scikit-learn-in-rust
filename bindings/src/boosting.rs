use super::{Classes, Y, features::Input, invalid, state, tree};
use numpy::{IntoPyArray, PyArray2};
use pyo3::prelude::*;
use sklearn_rust::{Axis, Matrix, csr::Features, ensemble::*};

type Settings = (tree::Settings, usize, f64, f64, bool);
type Stats = (usize, Vec<f64>, Vec<f64>, Option<(Vec<f64>, Vec<f64>)>);

// Keep the frozen input owned by each iterator, without a second copy
// of its dense or CSR buffers. Access needs no interpreter lock.
struct Query(Py<Input>);
impl<'a> From<&'a Query> for Features<'a> {
    fn from(query: &'a Query) -> Self {
        query.0.get().view()
    }
}

fn options((base, n_estimators, learning_rate, subsample, init_zero): Settings) -> BoostingOptions {
    BoostingOptions {
        tree: tree::options(base),
        n_estimators,
        learning_rate,
        subsample,
        init_zero,
    }
}

#[pyclass]
pub(super) struct Steps(pub(super) Box<dyn Iterator<Item = Matrix> + Send + Sync>);

#[pymethods]
impl Steps {
    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }
    fn __next__<'py>(&mut self, py: Python<'py>) -> Option<Bound<'py, PyArray2<f64>>> {
        py.detach(|| self.0.next()).map(|m| m.into_pyarray(py))
    }
}

#[derive(Clone, serde::Serialize, serde::Deserialize)]
enum Model {
    Class(FittedGradientBoostingClassifier),
    Number(FittedGradientBoostingRegressor),
}
#[pyclass(module = "sklearn_rust._native")]
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Boost(Model);

impl Boost {
    fn model(&self) -> &BoostedTrees {
        match &self.0 {
            Model::Class(m) => m,
            Model::Number(m) => m,
        }
    }
}

#[pymethods]
impl Boost {
    fn __deepcopy__(&self, py: Python<'_>, _memo: &Bound<'_, PyAny>) -> Self {
        py.detach(|| Self(self.0.clone()))
    }

    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<state::Reduction<'py>> {
        state::reduce(py, self)
    }

    #[staticmethod]
    fn classifier(
        py: Python<'_>,
        x: &Input,
        y: Classes<'_>,
        settings: Settings,
        w: Option<Y<'_>>,
    ) -> PyResult<Self> {
        let cfg = GradientBoostingClassifier {
            options: options(settings),
        };
        let y = y.as_array().to_owned();
        let w = tree::weights(w, y.len());
        py.detach(|| cfg.fit_with_sample_weight(x.view(), &y, &w))
            .map(|m| Self(Model::Class(m)))
            .map_err(invalid)
    }
    #[staticmethod]
    #[pyo3(signature = (x, y, settings, w, loss="squared_error", alpha=0.9))]
    fn regressor(
        py: Python<'_>,
        x: &Input,
        y: Y<'_>,
        settings: Settings,
        w: Option<Y<'_>>,
        loss: &str,
        alpha: f64,
    ) -> PyResult<Self> {
        let objective = match loss {
            "squared_error" => BoostingRegressionLoss::SquaredError,
            "absolute_error" => BoostingRegressionLoss::AbsoluteError,
            "quantile" => BoostingRegressionLoss::Quantile(alpha),
            _ => return Err(invalid("unsupported regression loss")),
        };
        let cfg = GradientBoostingRegressor {
            options: options(settings),
        };
        let y = y.as_array().to_owned();
        let w = w.map(|weights| weights.as_array().to_owned());
        py.detach(|| cfg.fit_with_loss(x.view(), &y, w.as_ref(), objective))
            .map(|m| Self(Model::Number(m)))
            .map_err(invalid)
    }
    fn stats(&self) -> Stats {
        let model = self.model();
        (
            model.n_trees_per_iteration(),
            model.feature_importances().to_vec(),
            model.train_score.to_vec(),
            model.oob.as_ref().map(|(v, d)| (v.to_vec(), d.to_vec())),
        )
    }
    fn apply<'py>(&self, py: Python<'py>, x: &Input) -> PyResult<Bound<'py, PyArray2<usize>>> {
        Ok(py
            .detach(|| self.model().apply(x.view()))
            .map_err(invalid)?
            .into_pyarray(py))
    }
    fn raw<'py>(&self, py: Python<'py>, x: &Input) -> PyResult<Bound<'py, PyArray2<f64>>> {
        Ok(py
            .detach(|| match &self.0 {
                Model::Class(m) => m.decision_function(x.view()),
                Model::Number(m) => m.predict(x.view()).map(|v| v.insert_axis(Axis(1))),
            })
            .map_err(invalid)?
            .into_pyarray(py))
    }
    fn probabilities<'py>(
        &self,
        py: Python<'py>,
        x: &Input,
        log: bool,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let Model::Class(m) = &self.0 else {
            return Err(invalid("expected a classifier"));
        };
        Ok(py
            .detach(|| {
                if log {
                    m.predict_log_proba(x.view())
                } else {
                    m.predict_proba(x.view())
                }
            })
            .map_err(invalid)?
            .into_pyarray(py))
    }
    fn stages(&self, py: Python<'_>, x: Py<Input>, probabilities: bool) -> PyResult<Steps> {
        let x = Query(x);
        py.detach(|| {
            if probabilities {
                let Model::Class(m) = &self.0 else {
                    return Err(invalid("expected a classifier"));
                };
                Ok(Steps(Box::new(m.staged_predict_proba(x).map_err(invalid)?)))
            } else {
                Ok(Steps(Box::new(
                    self.model().staged_raw_predict(x).map_err(invalid)?,
                )))
            }
        })
    }
}
