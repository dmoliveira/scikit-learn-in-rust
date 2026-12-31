//! Copy potentially strided Python inputs once before detaching from the interpreter.
use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2, ToPyArray};
use pyo3::{exceptions::PyValueError, prelude::*};
use sklearn_rust::{
    cluster::{DBSCAN, DistanceMetric},
    linear_model::{ElasticNet, LinearModel, RidgeStats},
    naive_bayes::{GaussianBatch, GaussianNB},
    neighbors::{Bandwidth, DensityKernel, KernelDensity},
    svm::{LinearOptions, LinearSVR, LinearSVRFit},
};
use standard::Scale;

mod active;
mod adaboost;
mod bagging;
mod baselines;
mod bayesian;
mod boosting;
mod calibration;
mod centroid;
mod coordinate;
mod covariance;
mod cross_decomposition;
mod decomposition;
mod dictionary;
mod discriminant;
mod distributions;
mod encoders;
mod expansions;
mod features;
#[cfg(feature = "full")]
mod ferro_tree;
mod folds;
mod forest;
mod gaussian_process;
mod glm;
mod hierarchy;
mod histogram;
mod isolation;
mod isotonic;
mod kernel_svc;
mod kernel_svr;
mod kernels;
mod latent;
mod logistic;
mod manifold;
mod metrics;
#[cfg(feature = "full")]
mod mixture;
mod mlp;
mod modes;
mod multiclass;
mod naive_bayes;
mod neighbors;
#[cfg(feature = "full")]
mod neural;
mod nonnegative;
mod one_class;
mod random_projection;
mod rbm;
mod reachability;
mod ridge;
mod robust;
mod selection;
mod semi_supervised;
mod spectral;
mod standard;
mod state;
mod stochastic;
#[cfg(feature = "full")]
mod svm;
mod target;
mod topics;
mod transforms;
mod tree;
mod tree_embedding;

type X<'a> = PyReadonlyArray2<'a, f64>;
type Y<'a> = PyReadonlyArray1<'a, f64>;
type Classes<'a> = PyReadonlyArray1<'a, usize>;

fn invalid(reason: &'static str) -> PyErr {
    PyValueError::new_err(reason)
}

#[pyclass(module = "sklearn_rust._native")]
#[derive(serde::Serialize, serde::Deserialize)]
struct NormalEquations(RidgeStats);
#[pymethods]
impl NormalEquations {
    fn __deepcopy__(&self, py: Python<'_>, _memo: &Bound<'_, PyAny>) -> Self {
        py.detach(|| Self(self.0.clone()))
    }

    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<state::Reduction<'py>> {
        state::reduce(py, self)
    }

    #[new]
    fn new(py: Python<'_>, x: X<'_>, y: Y<'_>) -> PyResult<Self> {
        let (x, y) = (x.as_array().to_owned(), y.as_array().to_owned());
        py.detach(|| RidgeStats::from_batch(&x, &y))
            .map(Self)
            .map_err(invalid)
    }
    fn update(&mut self, py: Python<'_>, x: X<'_>, y: Y<'_>) -> PyResult<()> {
        let (x, y) = (x.as_array().to_owned(), y.as_array().to_owned());
        py.detach(|| self.0.partial_fit(&x, &y)).map_err(invalid)
    }
    fn update_and_solve(
        &mut self,
        py: Python<'_>,
        x: X<'_>,
        y: Y<'_>,
        alpha: f64,
    ) -> PyResult<Linear> {
        let (x, y) = (x.as_array().to_owned(), y.as_array().to_owned());
        py.detach(|| self.0.partial_fit_and_solve(&x, &y, alpha))
            .map(Linear)
            .map_err(invalid)
    }
    fn solve(&self, py: Python<'_>, alpha: f64) -> PyResult<Linear> {
        py.detach(|| self.0.solve(alpha))
            .map(Linear)
            .map_err(invalid)
    }
}
#[pyclass(module = "sklearn_rust._native")]
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(try_from = "LinearModel")]
struct Linear(LinearModel);

impl TryFrom<LinearModel> for Linear {
    type Error = &'static str;

    fn try_from(model: LinearModel) -> Result<Self, Self::Error> {
        if model.coef.is_empty()
            || !model.intercept.is_finite()
            || !model.coef.iter().all(|v| v.is_finite())
        {
            return Err("invalid linear coefficients");
        }
        Ok(Self(model))
    }
}

#[pymethods]
impl Linear {
    fn __deepcopy__(&self, py: Python<'_>, _memo: &Bound<'_, PyAny>) -> Self {
        py.detach(|| Self(self.0.clone()))
    }

    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<state::Reduction<'py>> {
        state::reduce(py, self)
    }

    #[staticmethod]
    fn coordinate<'py>(
        py: Python<'py>,
        x: &features::Input,
        y: &Bound<'py, PyAny>,
        settings: (f64, f64, bool, usize, f64, bool),
        weights: Option<Y<'_>>,
        seed: Option<u32>,
        start: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let (alpha, l1_ratio, fit_intercept, max_iter, tol, positive) = settings;
        let order = coordinate::order(seed);
        let cfg = ElasticNet {
            alpha,
            l1_ratio,
            fit_intercept,
            max_iter,
            tol,
            positive,
        };
        let w = weights.map(|w| w.as_array().to_owned());
        if let Ok(targets) = y.extract::<X<'_>>() {
            let targets = targets.as_array().to_owned();
            let start = start
                .map(|b| b.extract::<X<'_>>().map(|a| a.as_array().to_owned()))
                .transpose()?;
            let fit = py
                .detach(|| {
                    cfg.fit_multiple_from(x.view(), &targets, w.as_ref(), order, start.as_ref())
                })
                .map_err(invalid)?;
            return Ok((
                robust::Responses(fit.model),
                fit.n_iter,
                fit.dual_gap.into_pyarray(py),
                fit.converged,
            )
                .into_pyobject(py)?
                .into_any());
        }
        let y = y.extract::<Y<'_>>()?.as_array().to_owned();
        let start = start
            .map(|b| b.extract::<Y<'_>>().map(|a| a.as_array().to_owned()))
            .transpose()?;
        let fit = py
            .detach(|| cfg.fit_from(x.view(), &y, w.as_ref(), order, start.as_ref()))
            .map_err(invalid)?;
        Ok((Self(fit.model), fit.n_iter, fit.dual_gap, fit.converged)
            .into_pyobject(py)?
            .into_any())
    }
    #[staticmethod]
    fn svr(
        py: Python<'_>,
        x: &features::Input,
        y: Y<'_>,
        loss: (f64, f64, bool),
        solver: (bool, f64, f64, usize),
        weights: Option<Y<'_>>,
    ) -> PyResult<(Self, usize, f64, bool)> {
        let (c, epsilon, squared) = loss;
        let (fit_intercept, intercept_scaling, tol, max_iter) = solver;
        let cfg = LinearSVR {
            epsilon,
            squared,
            options: LinearOptions {
                c,
                fit_intercept,
                intercept_scaling,
                tol,
                max_iter,
                ..Default::default()
            },
        };
        let y = y.as_array().to_owned();
        let w = weights.map(|w| w.as_array().to_owned());
        let fit = py
            .detach(|| match w {
                Some(w) => cfg.fit_with_sample_weight(x.view(), &y, &w),
                None => cfg.fit(x.view(), &y),
            })
            .map_err(invalid)?;
        // Prediction needs the primal line, not one dual variable per training row.
        let model = LinearModel {
            coef: fit.coef,
            intercept: fit.intercept,
        };
        let status = fit.status;
        Ok((
            Self(model),
            status.n_iter,
            status.violation,
            status.converged,
        ))
    }
    fn predict_svr<'py>(
        &self,
        py: Python<'py>,
        x: &features::Input,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        Ok(py
            .detach(|| LinearSVRFit::predict_primal(x.view(), &self.0.coef, self.0.intercept))
            .map_err(invalid)?
            .into_pyarray(py))
    }
    fn predict<'py>(
        &self,
        py: Python<'py>,
        x: &features::Input,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        Ok(py
            .detach(|| self.0.predict(x.view()))
            .map_err(invalid)?
            .into_pyarray(py))
    }
    fn parameters<'py>(&self, py: Python<'py>) -> (Bound<'py, PyArray1<f64>>, f64) {
        (self.0.coef.to_pyarray(py), self.0.intercept)
    }
}

#[pyclass(module = "sklearn_rust._native")]
#[derive(serde::Serialize, serde::Deserialize)]
struct Bayes(GaussianNB);
#[pymethods]
impl Bayes {
    fn __deepcopy__(&self, py: Python<'_>, _memo: &Bound<'_, PyAny>) -> Self {
        py.detach(|| Self(self.0.clone()))
    }

    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<state::Reduction<'py>> {
        state::reduce(py, self)
    }

    #[new]
    fn new(py: Python<'_>, x: X<'_>, y: Classes<'_>) -> PyResult<Self> {
        let (x, y) = (x.as_array().to_owned(), y.as_array().to_owned());
        py.detach(|| GaussianNB::fit(&x, &y))
            .map(Self)
            .map_err(invalid)
    }
    fn update(&mut self, py: Python<'_>, x: X<'_>, y: Classes<'_>) -> PyResult<()> {
        let (x, y) = (x.as_array().to_owned(), y.as_array().to_owned());
        py.detach(|| self.0.partial_fit(&x, &y)).map_err(invalid)
    }
    fn classes(&self) -> Vec<usize> {
        self.0.classes()
    }
    fn probabilities<'py>(&self, py: Python<'py>, x: X<'_>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let x = x.as_array().to_owned();
        Ok(py
            .detach(|| self.0.predict_proba(&x))
            .map_err(invalid)?
            .into_pyarray(py))
    }
    fn as_batch(&self, py: Python<'_>, classes: usize) -> PyResult<BatchBayes> {
        py.detach(|| GaussianBatch::from_stream(&self.0, classes))
            .map(BatchBayes)
            .map_err(invalid)
    }
}

// Preserve the Bayes type and its version-one record used by v0.3.0.
#[pyclass(module = "sklearn_rust._native")]
#[derive(serde::Serialize, serde::Deserialize)]
struct BatchBayes(GaussianBatch);
#[pymethods]
impl BatchBayes {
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
        classes: usize,
        smoothing: f64,
        priors: Option<Y<'_>>,
        weights: Option<Y<'_>>,
    ) -> PyResult<Self> {
        let (x, y) = (x.as_array().to_owned(), y.as_array().to_owned());
        let priors = priors.map(|p| p.as_array().to_owned());
        let weights = weights.map(|w| w.as_array().to_owned());
        py.detach(|| GaussianBatch::fit(&x, &y, classes, priors, smoothing, weights.as_ref()))
            .map(Self)
            .map_err(invalid)
    }
    fn update(
        &mut self,
        py: Python<'_>,
        x: X<'_>,
        y: Classes<'_>,
        smoothing: f64,
        weights: Option<Y<'_>>,
    ) -> PyResult<()> {
        let (x, y) = (x.as_array().to_owned(), y.as_array().to_owned());
        let weights = weights.map(|w| w.as_array().to_owned());
        py.detach(|| self.0.partial_fit(&x, &y, smoothing, weights.as_ref()))
            .map_err(invalid)
    }
    fn class_count(&self) -> Vec<f64> {
        self.0.class_count().to_vec()
    }
    fn class_prior<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.0.class_prior().into_pyarray(py)
    }
    fn mean<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        self.0.mean().clone().into_pyarray(py)
    }
    fn variance<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        self.0.variance().clone().into_pyarray(py)
    }
    fn epsilon(&self) -> f64 {
        self.0.epsilon()
    }
    fn probabilities<'py>(
        &self,
        py: Python<'py>,
        x: X<'_>,
        log: bool,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let x = x.as_array().to_owned();
        Ok(py
            .detach(|| {
                if log {
                    self.0.predict_log_proba(&x)
                } else {
                    self.0.predict_proba(&x)
                }
            })
            .map_err(invalid)?
            .into_pyarray(py))
    }
    fn joint_log_proba<'py>(
        &self,
        py: Python<'py>,
        x: X<'_>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let x = x.as_array().to_owned();
        Ok(py
            .detach(|| self.0.predict_joint_log_proba(&x))
            .map_err(invalid)?
            .into_pyarray(py))
    }
}

type DensityPartition<'py> = (
    Bound<'py, PyArray1<isize>>,
    Bound<'py, PyArray1<usize>>,
    usize,
);

#[pyfunction]
fn dbscan<'py>(
    py: Python<'py>,
    x: &features::Input,
    eps: f64,
    min_samples: usize,
    metric: &str,
    p: f64,
    weights: Option<Y<'_>>,
) -> PyResult<DensityPartition<'py>> {
    let metric = match metric {
        "sqeuclidean" => DistanceMetric::SquaredEuclidean,
        name => reachability::distance(name, p)?,
    };
    let weights = weights.map(|v| v.as_array().to_owned());
    let cfg = DBSCAN { eps, min_samples };
    let fit = py
        .detach(|| cfg.partition_with_metric(x.view(), metric, weights.as_ref()))
        .map_err(invalid)?;
    Ok((
        fit.labels.into_pyarray(py),
        fit.core_sample_indices.into_pyarray(py),
        fit.n_clusters,
    ))
}

#[derive(FromPyObject)]
enum DensityBandwidth {
    Name(String),
    Fixed(f64),
}

#[pyclass(module = "sklearn_rust._native")]
#[derive(serde::Serialize, serde::Deserialize)]
struct Density(KernelDensity);
#[pymethods]
impl Density {
    fn __deepcopy__(&self, py: Python<'_>, _memo: &Bound<'_, PyAny>) -> Self {
        py.detach(|| Self(self.0.clone()))
    }

    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<state::Reduction<'py>> {
        state::reduce(py, self)
    }

    #[new]
    #[pyo3(signature = (x, bandwidth, kernel="gaussian", weights=None))]
    fn new(
        py: Python<'_>,
        x: X<'_>,
        bandwidth: DensityBandwidth,
        kernel: &str,
        weights: Option<Y<'_>>,
    ) -> PyResult<Self> {
        let bandwidth = match bandwidth {
            DensityBandwidth::Fixed(h) => Bandwidth::Fixed(h),
            DensityBandwidth::Name(name) => match name.as_str() {
                "scott" => Bandwidth::Scott,
                "silverman" => Bandwidth::Silverman,
                _ => {
                    return Err(invalid(
                        "expected 'scott', 'silverman' or a positive bandwidth",
                    ));
                }
            },
        };
        let kernel = match kernel {
            "gaussian" => DensityKernel::Gaussian,
            "exponential" => DensityKernel::Exponential,
            "tophat" => DensityKernel::TopHat,
            "epanechnikov" => DensityKernel::Epanechnikov,
            "linear" => DensityKernel::Linear,
            "cosine" => DensityKernel::Cosine,
            _ => return Err(invalid("unknown density kernel")),
        };
        let weights = weights.map(|w| w.as_array().to_owned());
        let x = x.as_array().to_owned();
        py.detach(move || KernelDensity::fit_owned_with_kernel(x, bandwidth, kernel, weights))
            .map(Self)
            .map_err(invalid)
    }
    fn bandwidth(&self) -> f64 {
        self.0.bandwidth()
    }
    fn score(&self, py: Python<'_>, x: X<'_>) -> PyResult<f64> {
        let x = x.as_array().to_owned();
        py.detach(|| self.0.score(&x)).map_err(invalid)
    }
    fn score_samples<'py>(&self, py: Python<'py>, x: X<'_>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let x = x.as_array().to_owned();
        Ok(py
            .detach(|| self.0.score_samples(&x))
            .map_err(invalid)?
            .into_pyarray(py))
    }
}

/// The Python wrapper trains arbitrary members. Aggregate their integer
/// predictions with the same signed, row-local vote as the Rust ensemble.
#[pyfunction]
fn hard_vote_indices<'py>(
    py: Python<'py>,
    predictions: PyReadonlyArray2<'_, usize>,
    classes: usize,
    weights: Vec<f64>,
) -> PyResult<Bound<'py, PyArray1<usize>>> {
    let votes = predictions.as_array().to_owned();
    let indices = py
        .detach(|| sklearn_rust::ensemble::hard_vote_indices(&votes, classes, &weights))
        .map_err(invalid)?;
    Ok(indices.into_pyarray(py))
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(state::_restore_fitted, m)?)?;
    m.add_function(wrap_pyfunction!(hard_vote_indices, m)?)?;
    m.add_function(wrap_pyfunction!(metrics::accuracy, m)?)?;
    m.add_function(wrap_pyfunction!(metrics::top_k, m)?)?;
    m.add_function(wrap_pyfunction!(metrics::matthews, m)?)?;
    m.add_function(wrap_pyfunction!(metrics::kappa, m)?)?;
    m.add_function(wrap_pyfunction!(metrics::class_prf, m)?)?;
    m.add_function(wrap_pyfunction!(metrics::probability_score, m)?)?;
    m.add_function(wrap_pyfunction!(metrics::ranking_score, m)?)?;
    m.add_function(wrap_pyfunction!(metrics::threshold_counts, m)?)?;
    m.add_function(wrap_pyfunction!(metrics::curve_area, m)?)?;
    m.add_function(wrap_pyfunction!(metrics::regression_score, m)?)?;
    m.add_function(wrap_pyfunction!(metrics::tweedie, m)?)?;
    m.add_class::<Scale>()?;
    m.add_class::<distributions::Marginals>()?;
    m.add_class::<expansions::Expansion>()?;
    m.add_class::<expansions::Poly>()?;
    m.add_class::<encoders::LabelEnc>()?;
    m.add_class::<encoders::LabelBin>()?;
    m.add_class::<encoders::MultiLabelBin>()?;
    m.add_class::<encoders::OrdinalEnc>()?;
    m.add_class::<encoders::OneHotEnc>()?;
    m.add_class::<isotonic::Isotonic>()?;
    m.add_class::<calibration::CalibrationMap>()?;
    m.add_function(wrap_pyfunction!(multiclass::pairwise_decisions, m)?)?;
    m.add_function(wrap_pyfunction!(multiclass::output_code_book, m)?)?;
    m.add_function(wrap_pyfunction!(multiclass::decode_output_codes, m)?)?;
    m.add_class::<target::TargetMeans>()?;
    m.add_class::<covariance::Moments>()?;
    m.add_class::<covariance::Covariance>()?;
    m.add_class::<cross_decomposition::Paired>()?;
    m.add_class::<decomposition::Axes>()?;
    m.add_class::<dictionary::SparseAxes>()?;
    m.add_class::<dictionary::MiniBatchDict>()?;
    m.add_class::<dictionary::MiniBatchSparseAxes>()?;
    m.add_function(wrap_pyfunction!(dictionary::learn_dictionary, m)?)?;
    m.add_function(wrap_pyfunction!(dictionary::sparse_code, m)?)?;
    m.add_class::<latent::Latent>()?;
    m.add_class::<nonnegative::Nonnegative>()?;
    m.add_class::<topics::Topics>()?;
    m.add_class::<discriminant::GaussianRule>()?;
    m.add_class::<features::Input>()?;
    m.add_class::<folds::PlainFolds>()?;
    m.add_class::<folds::Splits>()?;
    m.add_function(wrap_pyfunction!(folds::sample_parameter_indices, m)?)?;
    m.add_class::<features::MissingInput>()?;
    m.add_class::<features::Vocabulary>()?;
    m.add_class::<features::Tfidf>()?;
    m.add_class::<features::TfidfPostings>()?;
    m.add_class::<features::DictVec>()?;
    m.add_function(wrap_pyfunction!(features::hash_features, m)?)?;
    m.add_class::<features::TextWindows>()?;
    m.add_function(wrap_pyfunction!(features::extract_patches, m)?)?;
    m.add_class::<random_projection::RandomAxes>()?;
    m.add_function(wrap_pyfunction!(random_projection::jl_dimension, m)?)?;
    m.add_class::<kernels::FeatureMap>()?;
    m.add_class::<kernels::Landmarks>()?;
    m.add_class::<kernels::DualRidge>()?;
    m.add_class::<kernels::KernelAxes>()?;
    m.add_class::<one_class::OneClass>()?;
    m.add_class::<kernel_svc::KernelSvc>()?;
    m.add_class::<kernel_svr::KernelSvr>()?;
    m.add_function(wrap_pyfunction!(kernels::pairwise, m)?)?;
    m.add_function(wrap_pyfunction!(baselines::dummy_priors, m)?)?;
    m.add_function(wrap_pyfunction!(baselines::dummy_constant, m)?)?;
    m.add_class::<transforms::Scaler>()?;
    m.add_class::<transforms::Impute>()?;
    m.add_class::<transforms::Chain>()?;
    m.add_class::<transforms::NeighborFill>()?;
    m.add_class::<transforms::Indicator>()?;
    m.add_function(wrap_pyfunction!(metrics::nan_distances, m)?)?;
    m.add_class::<transforms::Variance>()?;
    m.add_function(wrap_pyfunction!(selection::class_scores, m)?)?;
    m.add_function(wrap_pyfunction!(selection::regression_scores, m)?)?;
    m.add_function(wrap_pyfunction!(selection::select_columns, m)?)?;
    m.add_function(wrap_pyfunction!(transforms::row_transform, m)?)?;
    m.add_class::<NormalEquations>()?;
    m.add_class::<ridge::Margins>()?;
    m.add_class::<ridge::MultilabelMargins>()?;
    m.add_function(wrap_pyfunction!(ridge::ridge, m)?)?;
    m.add_function(wrap_pyfunction!(ridge::ridge_cv, m)?)?;
    m.add_class::<Linear>()?;
    m.add_class::<robust::Responses>()?;
    m.add_function(wrap_pyfunction!(robust::least_squares, m)?)?;
    m.add_function(wrap_pyfunction!(robust::huber, m)?)?;
    m.add_function(wrap_pyfunction!(robust::quantile_regression, m)?)?;
    m.add_function(wrap_pyfunction!(robust::ransac, m)?)?;
    m.add_function(wrap_pyfunction!(robust::theil_sen, m)?)?;
    m.add_function(wrap_pyfunction!(active::pursuit, m)?)?;
    m.add_function(wrap_pyfunction!(active::pursuit_cv, m)?)?;
    m.add_class::<active::Angle>()?;
    m.add_function(wrap_pyfunction!(active::angle_ic, m)?)?;
    m.add_class::<coordinate::Joint>()?;
    m.add_function(wrap_pyfunction!(coordinate::coordinate_path, m)?)?;
    m.add_class::<bayesian::Posterior>()?;
    m.add_class::<glm::Glm>()?;
    m.add_class::<logistic::Logit>()?;
    m.add_class::<stochastic::Online>()?;
    m.add_class::<Bayes>()?;
    m.add_class::<BatchBayes>()?;
    m.add_class::<naive_bayes::Discrete>()?;
    m.add_class::<naive_bayes::Categories>()?;
    m.add_class::<centroid::Centroids>()?;
    m.add_class::<hierarchy::Hierarchy>()?;
    m.add_class::<hierarchy::SummaryTree>()?;
    m.add_class::<reachability::Reachability>()?;
    m.add_class::<reachability::DensityTree>()?;
    m.add_function(wrap_pyfunction!(spectral::spectral_fit, m)?)?;
    m.add_function(wrap_pyfunction!(spectral::bicluster, m)?)?;
    m.add_function(wrap_pyfunction!(manifold::scale_distances, m)?)?;
    m.add_class::<manifold::NeighborhoodMap>()?;
    m.add_class::<manifold::NeighborEmbedding>()?;
    m.add_function(wrap_pyfunction!(manifold::neighborhood_score, m)?)?;
    m.add_class::<modes::Modes>()?;
    m.add_class::<modes::Exemplars>()?;
    m.add_function(wrap_pyfunction!(modes::estimate_bandwidth, m)?)?;
    m.add_function(wrap_pyfunction!(modes::bin_seeds, m)?)?;
    m.add_class::<tree::Branches>()?;
    m.add_class::<tree_embedding::TreeEmbedding>()?;
    m.add_class::<forest::Grove>()?;
    m.add_class::<bagging::Bagging>()?;
    m.add_class::<adaboost::Ada>()?;
    m.add_class::<isolation::Isolation>()?;
    m.add_class::<boosting::Boost>()?;
    m.add_class::<histogram::HistBoost>()?;
    m.add_function(wrap_pyfunction!(dbscan, m)?)?;
    m.add_class::<neighbors::NeighborIndex>()?;
    m.add_class::<neighbors::Nca>()?;
    m.add_class::<neighbors::ClassMeans>()?;
    m.add_class::<semi_supervised::Diffusion>()?;
    m.add_function(wrap_pyfunction!(semi_supervised::self_train, m)?)?;
    m.add_class::<gaussian_process::GpKernel>()?;
    m.add_class::<gaussian_process::GpRegression>()?;
    m.add_class::<gaussian_process::GpClassification>()?;
    m.add_class::<rbm::Rbm>()?;
    m.add_class::<mlp::Mlp>()?;
    #[cfg(feature = "full")]
    {
        m.add_class::<svm::FerroSvc>()?;
        m.add_function(wrap_pyfunction!(svm::ferro_linear_svc, m)?)?;
        m.add_class::<svm::FerroNuSvc>()?;
        m.add_class::<mixture::FerroGmm>()?;
        m.add_class::<mixture::FerroBayesianGmm>()?;
        m.add_class::<neural::FerroMlpClassifier>()?;
        m.add_class::<neural::FerroMlpRegressor>()?;
        m.add_class::<neural::FerroRbm>()?;
        m.add_class::<ferro_tree::FerroAdaBoostClassifier>()?;
    }
    m.add_class::<Density>()
}
