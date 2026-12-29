use super::{Classes, X, Y, invalid};
use numpy::{IntoPyArray, PyArray1, PyArray2};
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
#[pyo3(signature = (a, b, sample_weight=None))]
pub fn accuracy(
    py: Python<'_>,
    a: Classes<'_>,
    b: Classes<'_>,
    sample_weight: Option<Y<'_>>,
) -> PyResult<f64> {
    let (a, b) = (a.as_array().to_owned(), b.as_array().to_owned());
    let w = sample_weight.map(|v| v.as_array().to_owned());
    py.detach(|| match w.as_ref() {
        Some(w) => accuracy_score_with_sample_weight(&a, &b, w),
        None => accuracy_score(&a, &b),
    })
    .map_err(invalid)
}

#[pyfunction]
#[pyo3(signature = (labels, scores, k, normalize, sample_weight=None))]
pub fn top_k(
    py: Python<'_>,
    labels: Classes<'_>,
    scores: X<'_>,
    k: usize,
    normalize: bool,
    sample_weight: Option<Y<'_>>,
) -> PyResult<f64> {
    let labels = labels.as_array().to_owned();
    let scores = scores.as_array().to_owned();
    let weights = sample_weight.map(|w| w.as_array().to_owned());
    py.detach(|| top_k_accuracy_score(&labels, &scores, k, normalize, weights.as_ref()))
        .map_err(invalid)
}

#[pyfunction]
#[pyo3(signature = (a, b, sample_weight=None))]
pub fn matthews(
    py: Python<'_>,
    a: Classes<'_>,
    b: Classes<'_>,
    sample_weight: Option<Y<'_>>,
) -> PyResult<f64> {
    let (a, b) = (a.as_array().to_owned(), b.as_array().to_owned());
    let w = sample_weight.map(|v| v.as_array().to_owned());
    py.detach(|| matthews_corrcoef(&a, &b, w.as_ref()))
        .map_err(invalid)
}

#[pyfunction]
#[pyo3(signature = (a, b, labels, weights=None, sample_weight=None))]
pub fn kappa(
    py: Python<'_>,
    a: Classes<'_>,
    b: Classes<'_>,
    labels: Classes<'_>,
    weights: Option<&str>,
    sample_weight: Option<Y<'_>>,
) -> PyResult<f64> {
    let mode = match weights {
        None => KappaWeight::Nominal,
        Some("linear") => KappaWeight::Linear,
        Some("quadratic") => KappaWeight::Quadratic,
        _ => return Err(invalid("weights must be None, 'linear' or 'quadratic'")),
    };
    let (a, b) = (a.as_array().to_owned(), b.as_array().to_owned());
    let labels = labels.as_array().to_owned();
    let w = sample_weight.map(|v| v.as_array().to_owned());
    py.detach(|| cohen_kappa_score(&a, &b, &labels, mode, w.as_ref()))
        .map_err(invalid)
}

#[pyfunction]
#[pyo3(signature = (a, b, labels, beta, micro, sample_weight=None))]
pub fn class_prf<'py>(
    py: Python<'py>,
    a: Classes<'_>,
    b: Classes<'_>,
    labels: Classes<'_>,
    beta: f64,
    micro: bool,
    sample_weight: Option<Y<'_>>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let (a, b) = (a.as_array().to_owned(), b.as_array().to_owned());
    let labels = labels.as_array().to_owned();
    let weights = sample_weight.map(|v| v.as_array().to_owned());
    let rows = py
        .detach(|| precision_recall_fscore_support(&a, &b, &labels, weights.as_ref(), beta, micro))
        .map_err(invalid)?;
    let mut out = sklearn_rust::Matrix::zeros((4, rows.len()));
    for (mut column, scores) in out.columns_mut().into_iter().zip(rows) {
        column[0] = scores.precision;
        column[1] = scores.recall;
        column[2] = scores.f_score;
        column[3] = scores.support;
    }
    Ok(out.into_pyarray(py))
}

#[pyfunction]
#[pyo3(signature = (labels, probabilities, metric, option, epsilon, sample_weight=None))]
pub fn probability_score(
    py: Python<'_>,
    labels: Classes<'_>,
    probabilities: X<'_>,
    metric: &str,
    option: bool,
    epsilon: f64,
    sample_weight: Option<Y<'_>>,
) -> PyResult<f64> {
    let loss = match metric {
        "log" => ProbabilityLoss::Log {
            epsilon,
            normalize: option,
        },
        "brier" => ProbabilityLoss::Brier {
            scale_by_half: option,
        },
        _ => return Err(invalid("unknown probability loss")),
    };
    let y = labels.as_array().to_owned();
    let p = probabilities.as_array().to_owned();
    let w = sample_weight.map(|v| v.as_array().to_owned());
    py.detach(|| probability_loss(&y, &p, w.as_ref(), loss))
        .map_err(invalid)
}

#[pyfunction]
pub fn curve_area(py: Python<'_>, x: Y<'_>, y: Y<'_>) -> PyResult<f64> {
    let x = x.as_array().to_owned();
    let y = y.as_array().to_owned();
    py.detach(|| auc(&x, &y)).map_err(invalid)
}

type Column<'py> = Bound<'py, PyArray1<f64>>;
type Counts<'py> = (
    Column<'py>,
    Column<'py>,
    Column<'py>,
    Option<(Column<'py>, Column<'py>)>,
);

#[pyfunction]
#[pyo3(signature = (labels, scores, sample_weight=None, *, include_negative=false))]
pub fn threshold_counts<'py>(
    py: Python<'py>,
    labels: Classes<'_>,
    scores: Y<'_>,
    sample_weight: Option<Y<'_>>,
    include_negative: bool,
) -> PyResult<Counts<'py>> {
    let labels = labels.as_array().to_owned();
    let scores = scores.as_array().to_owned();
    let weights = sample_weight.map(|w| w.as_array().to_owned());
    let (counts, tails) = if include_negative {
        let all = py
            .detach(|| binary_confusion_at_thresholds(&labels, &scores, weights.as_ref()))
            .map_err(invalid)?;
        let tails = (
            all.true_negatives.into_pyarray(py),
            all.false_negatives.into_pyarray(py),
        );
        (all.selected, Some(tails))
    } else {
        let counts = py
            .detach(|| binary_threshold_counts(&labels, &scores, weights.as_ref()))
            .map_err(invalid)?;
        (counts, None)
    };
    Ok((
        counts.false_positives.into_pyarray(py),
        counts.true_positives.into_pyarray(py),
        counts.thresholds.into_pyarray(py),
        tails,
    ))
}

#[pyfunction]
#[pyo3(signature = (metric, labels, scores, sample_weight=None, max_fpr=None))]
pub fn ranking_score(
    py: Python<'_>,
    metric: &str,
    labels: Classes<'_>,
    scores: Y<'_>,
    sample_weight: Option<Y<'_>>,
    max_fpr: Option<f64>,
) -> PyResult<f64> {
    let labels = labels.as_array().to_owned();
    let scores = scores.as_array().to_owned();
    let weights = sample_weight.map(|w| w.as_array().to_owned());
    py.detach(|| match (metric, weights.as_ref(), max_fpr) {
        ("average_precision", Some(w), None) => {
            average_precision_score_with_sample_weight(&labels, &scores, w)
        }
        ("average_precision", None, None) => average_precision_score(&labels, &scores),
        ("roc_auc", w, Some(limit)) => partial_roc_auc_score(&labels, &scores, w, limit),
        ("roc_auc", Some(w), None) => roc_auc_score_with_sample_weight(&labels, &scores, w),
        ("roc_auc", None, None) => roc_auc_score(&labels, &scores),
        _ => Err("unknown binary ranking score"),
    })
    .map_err(invalid)
}
