use super::{Classes, X, Y, invalid, state};
use numpy::{IntoPyArray, PyArray1, PyArray2};
use pyo3::prelude::*;
use sklearn_rust::{Vector, tree::*};

pub(super) type Settings = (Option<usize>, usize, usize, f64, usize, u64);

pub(super) fn options(s: Settings) -> TreeOptions {
    let (
        max_depth,
        min_samples_split,
        min_samples_leaf,
        min_impurity_decrease,
        features,
        random_state,
    ) = s;
    TreeOptions {
        max_depth,
        min_samples_split,
        min_samples_leaf,
        min_impurity_decrease,
        max_features: MaxFeatures::Count(features),
        random_state,
    }
}

pub(super) fn weights(w: Option<Y<'_>>, n: usize) -> Vector {
    w.map_or_else(|| Vector::ones(n), |w| w.as_array().to_owned())
}

pub(super) fn criterion(name: &str) -> PyResult<ClassificationCriterion> {
    match name {
        "gini" => Ok(ClassificationCriterion::Gini),
        "entropy" | "log_loss" => Ok(ClassificationCriterion::Entropy),
        _ => Err(invalid("expected 'gini', 'entropy' or 'log_loss'")),
    }
}

#[derive(Clone, serde::Serialize, serde::Deserialize)]
enum Model {
    Class(FittedDecisionTreeClassifier),
    Number(FittedDecisionTreeRegressor),
}

#[pyclass(module = "sklearn_rust._native")]
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Branches(Model);

impl Branches {
    fn tree(&self) -> &Tree {
        match &self.0 {
            Model::Class(m) => m,
            Model::Number(m) => m,
        }
    }
}

#[pymethods]
impl Branches {
    fn __deepcopy__(&self, py: Python<'_>, _memo: &Bound<'_, PyAny>) -> Self {
        py.detach(|| Self(self.0.clone()))
    }

    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<state::Reduction<'py>> {
        state::reduce(py, self)
    }

    #[staticmethod]
    fn classifier(
        py: Python<'_>,
        x: X<'_>,
        y: Classes<'_>,
        settings: Settings,
        random: bool,
        name: &str,
        w: Option<Y<'_>>,
    ) -> PyResult<Self> {
        let criterion = criterion(name)?;
        let options = options(settings);
        let x = x.as_array().to_owned();
        let y = y.as_array().to_owned();
        let w = weights(w, y.len());
        py.detach(|| {
            if random {
                ExtraTreeClassifier { options, criterion }.fit_with_sample_weight(&x, &y, &w)
            } else {
                DecisionTreeClassifier { options, criterion }.fit_with_sample_weight(&x, &y, &w)
            }
        })
        .map(|model| Self(Model::Class(model)))
        .map_err(invalid)
    }

    #[staticmethod]
    fn regressor(
        py: Python<'_>,
        x: X<'_>,
        y: Y<'_>,
        settings: Settings,
        random: bool,
        w: Option<Y<'_>>,
    ) -> PyResult<Self> {
        let options = options(settings);
        let x = x.as_array().to_owned();
        let y = y.as_array().to_owned();
        let w = weights(w, y.len());
        py.detach(|| {
            if random {
                ExtraTreeRegressor { options }.fit_with_sample_weight(&x, &y, &w)
            } else {
                DecisionTreeRegressor { options }.fit_with_sample_weight(&x, &y, &w)
            }
        })
        .map(|model| Self(Model::Number(model)))
        .map_err(invalid)
    }
    fn stats(&self) -> (usize, usize, Vec<f64>) {
        let tree = self.tree();
        (
            tree.depth(),
            tree.n_leaves(),
            tree.feature_importances().to_vec(),
        )
    }
    fn apply<'py>(&self, py: Python<'py>, x: X<'_>) -> PyResult<Bound<'py, PyArray1<usize>>> {
        let x = x.as_array().to_owned();
        Ok(py
            .detach(|| self.tree().apply(&x))
            .map_err(invalid)?
            .into_pyarray(py))
    }
    fn predict<'py>(&self, py: Python<'py>, x: X<'_>) -> PyResult<Bound<'py, PyAny>> {
        let x = x.as_array().to_owned();
        Ok(match &self.0 {
            Model::Class(m) => py
                .detach(|| m.predict(&x))
                .map_err(invalid)?
                .into_pyarray(py)
                .into_any(),
            Model::Number(m) => py
                .detach(|| m.predict(&x))
                .map_err(invalid)?
                .into_pyarray(py)
                .into_any(),
        })
    }
    fn probabilities<'py>(
        &self,
        py: Python<'py>,
        x: X<'_>,
        log: bool,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let Model::Class(m) = &self.0 else {
            return Err(invalid("expected a classification tree"));
        };
        let x = x.as_array().to_owned();
        Ok(py
            .detach(|| {
                if log {
                    m.predict_log_proba(&x)
                } else {
                    m.predict_proba(&x)
                }
            })
            .map_err(invalid)?
            .into_pyarray(py))
    }
}
