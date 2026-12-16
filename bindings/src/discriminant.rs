use super::{Classes, X, Y, invalid, state};
use numpy::{IntoPyArray, PyArray1, PyArray2};
use pyo3::{prelude::*, types::PyDict};
use sklearn_rust::{covariance::Shrinkage, discriminant_analysis::*};

#[pyclass(frozen, module = "sklearn_rust._native")]
#[derive(serde::Serialize, serde::Deserialize)]
pub struct GaussianRule(Discriminant);

type Settings = (String, Option<usize>, Option<f64>, bool, f64);

#[pymethods]
impl GaussianRule {
    fn __deepcopy__(&self, py: Python<'_>, _memo: &Bound<'_, PyAny>) -> Self {
        py.detach(|| Self(self.0.clone()))
    }

    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<state::Reduction<'py>> {
        state::reduce(py, self)
    }

    #[new]
    fn new(
        py: Python<'_>,
        x: X<'_>,
        y: Classes<'_>,
        settings: Settings,
        priors: Option<Y<'_>>,
        reg: Option<(String, f64)>,
    ) -> PyResult<Self> {
        let (solver, n_components, reg_param, store_covariance, tol) = settings;
        let solver = match solver.as_str() {
            "svd" => Solver::Svd,
            "lsqr" => Solver::LeastSquares,
            "eigen" => Solver::Eigen,
            _ => return Err(invalid("unknown discriminant solver")),
        };
        let shrinkage = match reg {
            None => None,
            Some((name, a)) => Some(match name.as_str() {
                "auto" => Regularization::Auto,
                "fixed" => Regularization::Covariance(Shrinkage::Fixed(a)),
                "oas" => Regularization::Covariance(Shrinkage::Oracle),
                "lw" => Regularization::Covariance(Shrinkage::LedoitWolf),
                _ => return Err(invalid("unknown shrinkage method")),
            }),
        };
        let priors = priors.map(|v| v.as_array().to_owned());
        let (x, y) = (x.as_array().to_owned(), y.as_array().to_owned());
        py.detach(move || match reg_param {
            None => LinearDiscriminantAnalysis {
                solver,
                n_components,
                shrinkage,
                priors,
                store_covariance,
                tol,
            }
            .fit(&x, &y),
            Some(reg_param) => QuadraticDiscriminantAnalysis {
                solver,
                reg_param,
                shrinkage,
                priors,
                store_covariance,
                tol,
            }
            .fit(&x, &y),
        })
        .map(Self)
        .map_err(invalid)
    }
    fn attributes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let attrs = PyDict::new(py);
        attrs.set_item("means_", self.0.means.clone().into_pyarray(py))?;
        attrs.set_item("priors_", self.0.priors.clone().into_pyarray(py))?;
        match &self.0.rule {
            Rule::Linear(rule) => {
                attrs.set_item("coef_", rule.coef.clone().into_pyarray(py))?;
                attrs.set_item("intercept_", rule.intercept.clone().into_pyarray(py))?;
                if let Some(m) = &rule.covariance {
                    attrs.set_item("covariance_", m.clone().into_pyarray(py))?;
                }
                if let Some(m) = &rule.scalings {
                    attrs.set_item("scalings_", m.clone().into_pyarray(py))?;
                }
                if let Some(v) = &rule.explained_variance_ratio {
                    attrs.set_item("explained_variance_ratio_", v.clone().into_pyarray(py))?;
                }
                if let Some(v) = &rule.xbar {
                    attrs.set_item("xbar_", v.clone().into_pyarray(py))?;
                }
            }
            Rule::Quadratic(shapes) => {
                let rotations: Vec<_> = shapes
                    .iter()
                    .map(|s| s.rotation.clone().into_pyarray(py))
                    .collect();
                let scalings: Vec<_> = shapes
                    .iter()
                    .map(|s| s.scaling.clone().into_pyarray(py))
                    .collect();
                let cov: Vec<_> = shapes
                    .iter()
                    .filter_map(|s| s.covariance.clone())
                    .map(|m| m.into_pyarray(py))
                    .collect();
                attrs.set_item("rotations_", rotations)?;
                attrs.set_item("scalings_", scalings)?;
                if !cov.is_empty() {
                    attrs.set_item("covariance_", cov)?;
                }
            }
        }
        Ok(attrs)
    }
    fn predict<'py>(&self, py: Python<'py>, x: X<'_>) -> PyResult<Bound<'py, PyArray1<usize>>> {
        let x = x.as_array().to_owned();
        Ok(py
            .detach(|| self.0.predict(&x))
            .map_err(invalid)?
            .into_pyarray(py))
    }
    fn scores<'py>(
        &self,
        py: Python<'py>,
        x: X<'_>,
        mode: &str,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let x = x.as_array().to_owned();
        Ok(py
            .detach(|| match mode {
                "log" => self.0.predict_log_proba(&x),
                "probability" => self.0.predict_proba(&x),
                "decision" => self.0.decision_function(&x),
                "transform" => self.0.transform(&x),
                _ => Err("unknown score type"),
            })
            .map_err(invalid)?
            .into_pyarray(py))
    }
}
