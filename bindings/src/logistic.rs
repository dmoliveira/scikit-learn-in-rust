use super::{Classes, X, Y, features::Input, folds::Cv, invalid, state};
use numpy::{IntoPyArray, PyArray1, PyArray2, PyArray3, PyArray5};
use pyo3::prelude::*;
use sklearn_rust::linear_model::{
    LogisticModel, LogisticRegression, LogisticRegressionCV, LogisticScore,
};

type Grid<'py> = (Vec<f64>, Vec<f64>, Cv<'py>, Option<String>, bool);
type Solver = (bool, bool, usize, f64, bool, usize);
type Selection<'py> = (
    Logit,
    f64,
    f64,
    Bound<'py, PyArray3<f64>>,
    Bound<'py, PyArray3<usize>>,
    Option<Bound<'py, PyArray5<f64>>>,
    bool,
);

fn metric(scoring: Option<&str>) -> PyResult<LogisticScore> {
    match scoring {
        None | Some("warn" | "accuracy") => Ok(LogisticScore::Accuracy),
        Some("neg_log_loss") => Ok(LogisticScore::NegLogLoss),
        Some("neg_brier_score") => Ok(LogisticScore::NegBrierScore),
        Some("average_precision") => Ok(LogisticScore::AveragePrecision),
        Some("roc_auc") => Ok(LogisticScore::RocAuc),
        _ => Err(invalid("unknown logistic scoring metric")),
    }
}

#[pyclass(module = "sklearn_rust._native")]
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Logit(LogisticModel);

#[pymethods]
impl Logit {
    fn __deepcopy__(&self, py: Python<'_>, _memo: &Bound<'_, PyAny>) -> Self {
        py.detach(|| Self(self.0.clone()))
    }

    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<state::Reduction<'py>> {
        state::reduce(py, self)
    }

    #[new]
    #[pyo3(signature = (x, y, settings, weights, l1_ratio=0., start=None))]
    fn new(
        py: Python<'_>,
        x: &Input,
        y: Classes<'_>,
        settings: (f64, bool, usize, f64, bool),
        weights: Option<Y<'_>>,
        l1_ratio: f64,
        start: Option<(X<'_>, Y<'_>)>,
    ) -> PyResult<Self> {
        let (alpha, fit_intercept, max_iter, tol, balanced) = settings;
        let cfg = LogisticRegression {
            alpha,
            fit_intercept,
            max_iter,
            tol,
            balanced,
        };
        let y = y.as_array().to_owned();
        let weights = weights.map(|v| v.as_array().to_owned());
        let start = start.map(|(w, b)| (w.as_array().to_owned(), b.as_array().to_owned()));
        py.detach(|| {
            let init = start.as_ref().map(|(w, b)| (w, b));
            cfg.fit_from(x.view(), &y, weights.as_ref(), l1_ratio, init)
        })
        .map(Self)
        .map_err(invalid)
    }
    #[staticmethod]
    fn grid(count: usize) -> PyResult<Vec<f64>> {
        LogisticRegressionCV::try_grid(count).map_err(invalid)
    }
    #[staticmethod]
    fn select<'py>(
        py: Python<'py>,
        x: &Input,
        y: Classes<'_>,
        grid: Grid<'_>,
        solver: Solver,
        weights: Option<Y<'_>>,
    ) -> PyResult<Selection<'py>> {
        let (alphas, l1_ratios, cv, scoring, refit) = grid;
        let (cv, splits) = cv.parts();
        let (fit_intercept, balanced, max_iter, tol, store_paths, parallel_folds) = solver;
        let cfg = LogisticRegressionCV {
            alphas,
            l1_ratios,
            cv,
            scoring: metric(scoring.as_deref())?,
            refit,
            fit_intercept,
            balanced,
            max_iter,
            tol,
            store_paths,
            parallel_folds,
        };
        let y = y.as_array().to_owned();
        let weights = weights.map(|v| v.as_array().to_owned());
        let fit = py
            .detach(|| match (splits, weights.as_ref()) {
                (Some(rows), w) => cfg.fit_with_splits(x.view(), &y, rows, w),
                (None, Some(w)) => cfg.fit_with_sample_weight(x.view(), &y, w),
                (None, None) => cfg.fit(x.view(), &y),
            })
            .map_err(invalid)?;
        Ok((
            Self(fit.model),
            fit.alpha,
            fit.l1_ratio,
            fit.scores.into_pyarray(py),
            fit.n_iter.into_pyarray(py),
            fit.coefs_paths.map(|p| p.into_pyarray(py)),
            fit.converged,
        ))
    }
    fn score(
        &self,
        py: Python<'_>,
        x: &Input,
        y: Classes<'_>,
        scoring: Option<&str>,
        w: Option<Y<'_>>,
    ) -> PyResult<f64> {
        let y = y.as_array().to_owned();
        let w = w.map(|v| v.as_array().to_owned());
        let scoring = metric(scoring)?;
        py.detach(|| self.0.score(x.view(), &y, w.as_ref(), scoring))
            .map_err(invalid)
    }
    fn weights<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        self.0.weight_matrix().clone().into_pyarray(py)
    }
    fn intercept(&self) -> Vec<f64> {
        self.0.intercept_vec().to_vec()
    }
    fn diagnostics(&self) -> (usize, bool, f64, f64) {
        (
            self.0.n_iter,
            self.0.converged,
            self.0.gradient_norm,
            self.0.loss,
        )
    }
    fn predict<'py>(&self, py: Python<'py>, x: &Input) -> PyResult<Bound<'py, PyArray1<usize>>> {
        Ok(py
            .detach(|| self.0.predict(x.view()))
            .map_err(invalid)?
            .into_pyarray(py))
    }
    fn scores<'py>(
        &self,
        py: Python<'py>,
        x: &Input,
        mode: &str,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        Ok(py
            .detach(|| match mode {
                "log" => self.0.predict_log_proba(x.view()),
                "probability" => self.0.predict_proba(x.view()),
                "decision" => self.0.decision_function(x.view()),
                _ => Err("unknown score type"),
            })
            .map_err(invalid)?
            .into_pyarray(py))
    }
}
