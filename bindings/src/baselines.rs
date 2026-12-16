//! Only the label probabilities or constant predictions need to cross the
//! language boundary. Feature values are irrelevant, including sparse ones.
use super::{Classes, Y, invalid};
use numpy::{IntoPyArray, PyArray1};
use pyo3::prelude::*;
use sklearn_rust::dummy::{DummyClassifier, Statistic};

#[pyfunction]
pub fn dummy_priors<'py>(
    py: Python<'py>,
    y: Classes<'_>,
    weights: Option<Y<'_>>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let y = y.as_array().to_owned();
    let weights = weights.map(|w| w.as_array().to_owned());
    let (_, priors) = py
        .detach(|| DummyClassifier::distribution(&y, weights.as_ref()))
        .map_err(invalid)?;
    Ok(priors.into_pyarray(py))
}

#[pyfunction]
pub fn dummy_constant(
    py: Python<'_>,
    y: Y<'_>,
    strategy: &str,
    quantile: Option<f64>,
    constant: Option<f64>,
    weights: Option<Y<'_>>,
) -> PyResult<f64> {
    let stat = match strategy {
        "mean" => Statistic::Mean,
        "median" => Statistic::Median,
        "quantile" => Statistic::Quantile(quantile.ok_or_else(|| invalid("specify a quantile"))?),
        "constant" => Statistic::Constant(constant.ok_or_else(|| invalid("specify a constant"))?),
        _ => return Err(invalid("expected mean, median, quantile or constant")),
    };
    let y = y.as_array().to_owned();
    let weights = weights.map(|w| w.as_array().to_owned());
    py.detach(|| stat.estimate(&y, weights.as_ref()))
        .map_err(invalid)
}
