use super::{
    Classes, X, Y,
    features::{Input, Storage},
    invalid, state, tree,
};
use numpy::{IntoPyArray, PyArray1, PyArray2};
use pyo3::prelude::*;
use sklearn_rust::ensemble::*;

type Settings = (
    tree::Settings,
    usize,
    bool,
    Option<usize>,
    bool,
    Option<f64>,
);
type Oob<'py> = (f64, Bound<'py, PyArray1<usize>>, Bound<'py, PyArray2<f64>>);
type SplitStats = (usize, usize, Vec<usize>, Option<(usize, f64)>);

fn options(
    (base, n_estimators, bootstrap, max_samples, oob_score, fraction): Settings,
) -> (ForestOptions, Option<f64>) {
    let options = ForestOptions {
        tree: tree::options(base),
        n_estimators,
        bootstrap,
        max_samples,
        oob_score,
    };
    (options, fraction)
}

#[derive(Clone, serde::Serialize, serde::Deserialize)]
enum Model {
    Classes(FittedForestClassifier),
    Numbers(FittedForestRegressor),
}

#[pyclass(module = "sklearn_rust._native")]
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Grove(Model);

impl Grove {
    fn forest(&self) -> &Forest {
        match &self.0 {
            Model::Classes(m) => m,
            Model::Numbers(m) => m,
        }
    }
}

#[pymethods]
impl Grove {
    // Keep the dense training copy column-major. A sparse training
    // matrix uses the ordinary CSR constructor and a shared index.
    #[staticmethod]
    fn columns(x: X<'_>) -> Input {
        Input(Storage::Dense(
            x.as_array()
                .t()
                .as_standard_layout()
                .into_owned()
                .reversed_axes(),
        ))
    }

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
        settings: (Settings, Option<String>),
        random: bool,
        name: &str,
        w: Option<Y<'_>>,
    ) -> PyResult<(Self, usize)> {
        let criterion = tree::criterion(name)?;
        let (settings, balance) = settings;
        let balance = match balance.as_deref() {
            None => ForestClassWeight::None,
            Some("balanced") => ForestClassWeight::Balanced,
            Some("balanced_subsample") => ForestClassWeight::BalancedSubsample,
            _ => {
                return Err(invalid(
                    "expected class_weight=None, a dictionary, 'balanced' or 'balanced_subsample'",
                ));
            }
        };
        let (options, fraction) = options(settings);
        let x = x.view();
        let y = y.as_array().to_owned();
        let w = tree::weights(w, y.len());
        py.detach(|| {
            if random {
                ExtraTreesClassifier { options, criterion }
                    .fit_with_sampling(x, &y, &w, balance, fraction)
            } else {
                RandomForestClassifier { options, criterion }
                    .fit_with_sampling(x, &y, &w, balance, fraction)
            }
        })
        .map(|(m, draws)| (Self(Model::Classes(m)), draws))
        .map_err(invalid)
    }
    #[staticmethod]
    fn regressor(
        py: Python<'_>,
        x: &Input,
        y: Y<'_>,
        settings: Settings,
        random: bool,
        w: Option<Y<'_>>,
    ) -> PyResult<(Self, usize)> {
        let (options, fraction) = options(settings);
        let x = x.view();
        let y = y.as_array().to_owned();
        let w = tree::weights(w, y.len());
        py.detach(|| {
            if random {
                ExtraTreesRegressor { options }.fit_with_sampling(x, &y, &w, fraction)
            } else {
                RandomForestRegressor { options }.fit_with_sampling(x, &y, &w, fraction)
            }
        })
        .map(|(m, draws)| (Self(Model::Numbers(m)), draws))
        .map_err(invalid)
    }
    fn importance(&self) -> Vec<f64> {
        self.forest().feature_importances().to_vec()
    }
    /// Aggregate split diagnostics for the forest study; no training rows.
    fn split_stats(&self) -> Vec<SplitStats> {
        use sklearn_rust::tree::Node;
        self.forest()
            .trees()
            .iter()
            .map(|tree| {
                let mut counts = vec![0; self.forest().feature_importances().len()];
                let mut root = None;
                for node in tree.nodes() {
                    if let Node::Split {
                        feature, threshold, ..
                    } = node
                    {
                        root.get_or_insert((*feature, *threshold));
                        counts[*feature] += 1;
                    }
                }
                (tree.depth(), tree.n_leaves(), counts, root)
            })
            .collect()
    }
    fn oob<'py>(&self, py: Python<'py>) -> Option<Oob<'py>> {
        self.forest().out_of_bag.as_ref().map(|o| {
            (
                o.score,
                o.counts.clone().into_pyarray(py),
                o.predictions.clone().into_pyarray(py),
            )
        })
    }
    fn apply<'py>(&self, py: Python<'py>, x: &Input) -> PyResult<Bound<'py, PyArray2<usize>>> {
        Ok(py
            .detach(|| self.forest().apply(x.view()))
            .map_err(invalid)?
            .into_pyarray(py))
    }
    fn predict<'py>(&self, py: Python<'py>, x: &Input) -> PyResult<Bound<'py, PyAny>> {
        Ok(match &self.0 {
            Model::Classes(m) => py
                .detach(|| m.predict(x.view()))
                .map_err(invalid)?
                .into_pyarray(py)
                .into_any(),
            Model::Numbers(m) => py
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
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let Model::Classes(m) = &self.0 else {
            return Err(invalid("expected classification forest"));
        };
        let x = x.view();
        Ok(py
            .detach(|| {
                if log {
                    m.predict_log_proba(x)
                } else {
                    m.predict_proba(x)
                }
            })
            .map_err(invalid)?
            .into_pyarray(py))
    }
}
