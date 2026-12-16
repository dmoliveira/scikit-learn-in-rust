use super::{Classes, X, Y, invalid};
use numpy::{IntoPyArray, PyArray2};
use pyo3::prelude::*;
use sklearn_rust::metrics::native::*;

#[pyfunction]
pub fn nan_distances<'py>(
    py: Python<'py>,
    x: X<'_>,
    y: Option<X<'_>>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let x = x.as_array().to_owned();
    let y = y.map(|v| v.as_array().to_owned());
    let out = py
        .detach(|| {
            sklearn_rust::metrics::pairwise::nan_euclidean_distances(&x, y.as_ref().unwrap_or(&x))
        })
        .map_err(invalid)?;
    Ok(out.into_pyarray(py))
}

#[pyfunction]
pub fn regression_score<'py>(
    py: Python<'py>,
    metric: &str,
    a: X<'_>,
    b: X<'_>,
    options: (&str, bool, f64),
    sample_weight: Option<Y<'_>>,
    output_weights: Option<Y<'_>>,
) -> PyResult<Bound<'py, PyAny>> {
    use RegressionMetric::*;
    let (mode, force_finite, quantile) = options;
    let metric = match metric {
        "mae" => Mae,
        "pinball" => Pinball(quantile),
        "mse" => Mse,
        "rmse" => Rmse,
        "mape" => Mape,
        "r2" => R2,
        "explained_variance" => ExplainedVariance,
        _ => return Err(invalid("unknown regression score")),
    };
    let (a, b) = (a.as_array().to_owned(), b.as_array().to_owned());
    let weights = sample_weight.map(|v| v.as_array().to_owned());
    let stats = py
        .detach(|| match weights {
            Some(w) => RegressionStats::from_weighted(&a, &b, &w),
            None => RegressionStats::from_batch(&a, &b),
        })
        .map_err(invalid)?;
    let result = match mode {
        "raw_values" => {
            let scores = stats.raw_values(metric, force_finite).map_err(invalid)?;
            return Ok(scores.into_pyarray(py).into_any());
        }
        "uniform_average" => stats.average(metric, force_finite, None),
        "variance_weighted" => stats.variance_weighted(metric, force_finite),
        "weighted" => {
            let w = output_weights.ok_or_else(|| invalid("expected weights per output"))?;
            stats.average(metric, force_finite, Some(&w.as_array().to_owned()))
        }
        _ => return Err(invalid("invalid multioutput option")),
    }
    .map_err(invalid)?;
    Ok(result.into_pyobject(py)?.into_any())
}

#[pyfunction]
pub fn tweedie(
    py: Python<'_>,
    a: Y<'_>,
    b: Y<'_>,
    power: f64,
    score: bool,
    weights: Option<Y<'_>>,
) -> PyResult<f64> {
    let (a, b) = (a.as_array().to_owned(), b.as_array().to_owned());
    let w = weights.map(|v| v.as_array().to_owned());
    py.detach(|| match (score, w.as_ref()) {
        (true, None) => d2_tweedie_score(&a, &b, power),
        (false, None) => mean_tweedie_deviance(&a, &b, power),
        (true, Some(w)) => d2_tweedie_score_with_sample_weight(&a, &b, power, w),
        (false, Some(w)) => mean_tweedie_deviance_with_sample_weight(&a, &b, power, w),
    })
    .map_err(invalid)
}

#[pyfunction]
#[pyo3(signature = (metric, a, b, sample_weight=None))]
pub fn classification_score(
    py: Python<'_>,
    metric: &str,
    a: Classes<'_>,
    b: Classes<'_>,
    sample_weight: Option<Y<'_>>,
) -> PyResult<f64> {
    let (a, b) = (a.as_array().to_owned(), b.as_array().to_owned());
    let w = sample_weight.map(|v| v.as_array().to_owned());
    py.detach(|| match (metric, w.as_ref()) {
        ("accuracy", Some(w)) => accuracy_score_with_sample_weight(&a, &b, w),
        ("accuracy", None) => accuracy_score(&a, &b),
        ("balanced_accuracy", None) => balanced_accuracy_score(&a, &b),
        ("f1", None) => f1_score(&a, &b, 1),
        (_, Some(_)) => Err("only accuracy supports sample weights"),
        _ => Err("unknown classification score"),
    })
    .map_err(invalid)
}
