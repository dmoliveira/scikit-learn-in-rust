use super::{Y, features::Input, invalid, state};
use numpy::{IntoPyArray, PyArray1};
use pyo3::prelude::*;
use sklearn_rust::linear_model::{GlmFit, GlmOptions, Link, TweedieRegressor};

#[pyclass(frozen, module = "sklearn_rust._native")]
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Glm(GlmFit);

#[pymethods]
impl Glm {
    fn __deepcopy__(&self, py: Python<'_>, _memo: &Bound<'_, PyAny>) -> Self {
        py.detach(|| Self(self.0.clone()))
    }

    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<state::Reduction<'py>> {
        state::reduce(py, self)
    }

    #[new]
    fn new(
        py: Python<'_>,
        x: &Input,
        y: Y<'_>,
        family: (f64, &str),
        settings: (f64, f64, bool, usize, f64),
        weights: Option<Y<'_>>,
        previous: Option<&Self>,
    ) -> PyResult<Self> {
        let (power, link) = family;
        let link = match link {
            "auto" => Link::Auto,
            "identity" => Link::Identity,
            "log" => Link::Log,
            _ => return Err(invalid("expected link='auto', 'identity' or 'log'")),
        };
        let (alpha, l1_ratio, fit_intercept, max_iter, tol) = settings;
        let options = GlmOptions {
            alpha,
            l1_ratio,
            fit_intercept,
            max_iter,
            tol,
        };
        let cfg = TweedieRegressor {
            power,
            link,
            options,
        };
        let y = y.as_array().to_owned();
        let w = weights.map(|a| a.as_array().to_owned());
        let start = previous.map(|model| &model.0.model);
        py.detach(|| cfg.fit_from(x.view(), &y, w.as_ref(), start))
            .map(Self)
            .map_err(invalid)
    }
    fn diagnostics(&self) -> (usize, bool, f64, f64) {
        (
            self.0.n_iter,
            self.0.converged,
            self.0.gradient_norm,
            self.0.loss,
        )
    }
    fn parameters(&self) -> (Vec<f64>, f64) {
        (self.0.coef.to_vec(), self.0.intercept)
    }
    fn predict<'py>(&self, py: Python<'py>, x: &Input) -> PyResult<Bound<'py, PyArray1<f64>>> {
        Ok(py
            .detach(|| self.0.predict(x.view()))
            .map_err(invalid)?
            .into_pyarray(py))
    }
    fn score(&self, py: Python<'_>, x: &Input, y: Y<'_>, weights: Option<Y<'_>>) -> PyResult<f64> {
        let y = y.as_array().to_owned();
        let w = weights.map(|a| a.as_array().to_owned());
        py.detach(|| match w {
            Some(ref w) => self.0.score_with_sample_weight(x.view(), &y, w),
            None => self.0.score(x.view(), &y),
        })
        .map_err(invalid)
    }
}
