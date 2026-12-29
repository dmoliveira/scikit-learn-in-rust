use super::{Y, features::Input, invalid, state};
use numpy::{Element, IntoPyArray, PyArray1, PyReadonlyArrayDyn};
use pyo3::{prelude::*, types::PyList};
use sklearn_rust::{Array1, Array2, Matrix, Vector, tree::*};

pub(super) enum Targets<T> {
    Single(Array1<T>),
    Multiple(Array2<T>),
}

// Copy before releasing the GIL. Preserve single-output APIs and checkpoint
// variants for vectors and for a matrix with a single column.
pub(super) fn targets<T: Element + Clone>(y: PyReadonlyArrayDyn<'_, T>) -> PyResult<Targets<T>> {
    let values = y.as_array();
    match values.shape() {
        [_] => Ok(Targets::Single(
            values.into_dimensionality().unwrap().to_owned(),
        )),
        [_, 1] => Ok(Targets::Single(Array1::from_iter(values.iter().cloned()))),
        [_, k] if *k > 1 => Ok(Targets::Multiple(
            values.into_dimensionality().unwrap().to_owned(),
        )),
        _ => Err(invalid("expected a target vector or matrix")),
    }
}

pub(super) fn probabilities(py: Python<'_>, blocks: Vec<Matrix>) -> PyResult<Bound<'_, PyAny>> {
    Ok(PyList::new(py, blocks.into_iter().map(|p| p.into_pyarray(py)))?.into_any())
}

pub(super) type Settings = (
    Option<usize>,
    usize,
    usize,
    f64,
    usize,
    u64,
    f64,
    f64,
    Option<usize>,
);

pub(super) fn options(s: Settings) -> TreeOptions {
    let (
        max_depth,
        min_samples_split,
        min_samples_leaf,
        min_impurity_decrease,
        features,
        random_state,
        min_weight_fraction_leaf,
        ccp_alpha,
        max_leaf_nodes,
    ) = s;
    TreeOptions {
        max_depth,
        max_leaf_nodes,
        min_samples_split,
        min_samples_leaf,
        min_weight_fraction_leaf,
        min_impurity_decrease,
        ccp_alpha,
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
    MultiClass(MultiTreeClassifier),
    MultiNumber(MultiTreeRegressor),
}

#[pyclass(module = "sklearn_rust._native")]
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Branches(Model);

impl Branches {
    fn tree(&self) -> &Tree {
        match &self.0 {
            Model::Class(m) => m,
            Model::Number(m) => m,
            Model::MultiClass(m) => m,
            Model::MultiNumber(m) => m,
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
        x: &Input,
        y: PyReadonlyArrayDyn<'_, usize>,
        settings: Settings,
        random: bool,
        name: &str,
        w: Option<Y<'_>>,
    ) -> PyResult<Self> {
        let criterion = criterion(name)?;
        let options = options(settings);
        let x = x.view();
        let y = targets(y)?;
        let w = weights(w, x.shape().0);
        py.detach(|| match y {
            Targets::Single(y) => if random {
                ExtraTreeClassifier { options, criterion }.fit_with_sample_weight(x, &y, &w)
            } else {
                DecisionTreeClassifier { options, criterion }.fit_with_sample_weight(x, &y, &w)
            }
            .map(Model::Class),
            Targets::Multiple(y) => if random {
                ExtraTreeClassifier { options, criterion }.fit_multiple(x, &y, Some(&w))
            } else {
                DecisionTreeClassifier { options, criterion }.fit_multiple(x, &y, Some(&w))
            }
            .map(Model::MultiClass),
        })
        .map(Self)
        .map_err(invalid)
    }

    #[staticmethod]
    fn regressor(
        py: Python<'_>,
        x: &Input,
        y: PyReadonlyArrayDyn<'_, f64>,
        settings: Settings,
        random: bool,
        w: Option<Y<'_>>,
    ) -> PyResult<Self> {
        let options = options(settings);
        let x = x.view();
        let y = targets(y)?;
        let w = weights(w, x.shape().0);
        py.detach(|| match y {
            Targets::Single(y) => if random {
                ExtraTreeRegressor { options }.fit_with_sample_weight(x, &y, &w)
            } else {
                DecisionTreeRegressor { options }.fit_with_sample_weight(x, &y, &w)
            }
            .map(Model::Number),
            Targets::Multiple(y) => if random {
                ExtraTreeRegressor { options }.fit_multiple(x, &y, Some(&w))
            } else {
                DecisionTreeRegressor { options }.fit_multiple(x, &y, Some(&w))
            }
            .map(Model::MultiNumber),
        })
        .map(Self)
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
    fn apply<'py>(&self, py: Python<'py>, x: &Input) -> PyResult<Bound<'py, PyArray1<usize>>> {
        Ok(py
            .detach(|| self.tree().apply(x.view()))
            .map_err(invalid)?
            .into_pyarray(py))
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
            Model::MultiClass(m) => py
                .detach(|| m.predict(x.view()))
                .map_err(invalid)?
                .into_pyarray(py)
                .into_any(),
            Model::MultiNumber(m) => py
                .detach(|| m.predict(x.view()))
                .map_err(invalid)?
                .into_pyarray(py)
                .into_any(),
        })
    }
    fn probabilities<'py>(
        &self,
        py: Python<'py>,
        x: &Input,
        log: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let x = x.view();
        match &self.0 {
            Model::Class(m) => Ok(py
                .detach(|| {
                    if log {
                        m.predict_log_proba(x)
                    } else {
                        m.predict_proba(x)
                    }
                })
                .map_err(invalid)?
                .into_pyarray(py)
                .into_any()),
            Model::MultiClass(m) => probabilities(
                py,
                py.detach(|| {
                    if log {
                        m.predict_log_proba(x)
                    } else {
                        m.predict_proba(x)
                    }
                })
                .map_err(invalid)?,
            ),
            _ => Err(invalid("expected a classification tree")),
        }
    }
}
