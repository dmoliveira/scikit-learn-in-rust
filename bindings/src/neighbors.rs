use super::{Classes, X, Y, features::Input, hierarchy::metric, invalid, state};
use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray2};
use pyo3::prelude::*;
use sklearn_rust::{
    Matrix,
    csr::{CsrMatrix, Features},
    neighbors::*,
};

#[pyclass(module = "sklearn_rust._native")]
#[derive(serde::Serialize, serde::Deserialize)]
pub struct ClassMeans(NearestCentroid);
#[pymethods]
impl ClassMeans {
    fn __deepcopy__(&self, py: Python<'_>, _memo: &Bound<'_, PyAny>) -> Self {
        py.detach(|| Self(self.0.clone()))
    }

    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<state::Reduction<'py>> {
        state::reduce(py, self)
    }

    #[new]
    #[pyo3(signature = (x, y, metric="euclidean", shrink_threshold=None, empirical=false, priors=None))]
    fn new(
        py: Python<'_>,
        x: &Input,
        y: Classes<'_>,
        metric: &str,
        shrink_threshold: Option<f64>,
        empirical: bool,
        priors: Option<Y<'_>>,
    ) -> PyResult<Self> {
        let metric = match metric {
            "euclidean" => DistanceMetric::Euclidean,
            "manhattan" => DistanceMetric::Manhattan,
            _ => return Err(invalid("metric must be 'euclidean' or 'manhattan'")),
        };
        let y = y.as_array().to_owned();
        let values = priors.map(|p| p.as_array().to_vec());
        let priors = match (empirical, values.as_deref()) {
            (false, None) => CentroidPriors::Uniform,
            (true, None) => CentroidPriors::Empirical,
            (false, Some(p)) => CentroidPriors::Explicit(p),
            (true, Some(_)) => return Err(invalid("choose empirical or explicit priors")),
        };
        py.detach(|| {
            NearestCentroid::fit_with_options(x.view(), &y, metric, shrink_threshold, priors)
        })
        .map(Self)
        .map_err(invalid)
    }
    fn class_prior<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.0.class_prior().into_pyarray(py)
    }
    fn centroids<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        self.0.centroids().clone().into_pyarray(py)
    }
    fn predict<'py>(&self, py: Python<'py>, x: &Input) -> PyResult<Bound<'py, PyArray1<usize>>> {
        Ok(py
            .detach(|| match x.view() {
                Features::Dense(rows) => self.0.predict(rows),
                Features::Sparse(rows) => self.0.predict_sparse(rows),
            })
            .map_err(invalid)?
            .into_pyarray(py))
    }
}

#[pyclass(module = "sklearn_rust._native")]
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Nca(Projection);

#[pymethods]
impl Nca {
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
        init: X<'_>,
        max_iter: usize,
        tol: f64,
    ) -> PyResult<Self> {
        let x = x.as_array().to_owned();
        let y = y.as_array().to_owned();
        let init = init.as_array().to_owned();
        let cfg = NeighborhoodComponentsAnalysis {
            n_components: init.nrows(),
            max_iter,
        };
        py.detach(|| cfg.fit_initialized(&x, &y, &init, tol))
            .map(Self)
            .map_err(invalid)
    }
    fn stats<'py>(&self, py: Python<'py>) -> (Bound<'py, PyArray2<f64>>, usize, f64, f64) {
        (
            self.0.components.clone().into_pyarray(py),
            self.0.n_iter,
            self.0.objective,
            self.0.gradient_norm,
        )
    }
    fn transform<'py>(&self, py: Python<'py>, x: X<'_>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let x = x.as_array().to_owned();
        Ok(py
            .detach(|| self.0.transform(&x))
            .map_err(invalid)?
            .into_pyarray(py))
    }
}

pub(super) fn weighting(weights: &str) -> PyResult<Weights> {
    match weights {
        "distance" => Ok(Weights::Distance),
        "uniform" => Ok(Weights::Uniform),
        _ => Err(invalid("weights must be 'uniform' or 'distance'")),
    }
}

type Edges<'py> = (
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<usize>>,
    Bound<'py, PyArray1<usize>>,
);

#[derive(FromPyObject)]
enum Rows<'py> {
    Dense(X<'py>),
    Compressed(PyRef<'py, Input>),
}

fn search_rows(x: &X<'_>) -> PyResult<Matrix> {
    let rows = x.as_array();
    // NumPy's empty shapes can have zero strides. Check before ndarray
    // tries to construct a mutable copy with the same layout.
    if rows.is_empty() {
        return Err(invalid("expected at least one sample and feature"));
    }
    Ok(rows.to_owned())
}

enum Snapshot<'a> {
    Dense(Matrix),
    Sparse(&'a CsrMatrix),
}

impl Rows<'_> {
    fn snapshot(&self) -> PyResult<Snapshot<'_>> {
        match self {
            Self::Dense(x) => search_rows(x).map(Snapshot::Dense),
            Self::Compressed(x) => match x.view() {
                Features::Sparse(x) => Ok(Snapshot::Sparse(x)),
                Features::Dense(_) => Err(invalid("expected compressed rows")),
            },
        }
    }
}

impl Snapshot<'_> {
    fn view(&self) -> Features<'_> {
        match self {
            Self::Dense(x) => x.into(),
            Self::Sparse(x) => (*x).into(),
        }
    }
}

// Supervised fits replace the query limits but retain the index layout,
// chosen distance and search algorithm.
struct Search {
    rule: NearestNeighbors,
    distance: DistanceMetric,
    algorithm: SearchAlgorithm,
    leaf_size: usize,
}

impl Search {
    fn new(options: Option<(&str, &str, usize)>) -> PyResult<Self> {
        let (distance, algorithm, leaf_size) = options.unwrap_or(("euclidean", "auto", 30));
        if leaf_size == 0 {
            return Err(invalid("leaf_size must be positive"));
        }
        let distance = match distance {
            "sqeuclidean" => DistanceMetric::SquaredEuclidean,
            name => metric(name)?,
        };
        let algorithm = match algorithm {
            "auto" => SearchAlgorithm::Auto,
            "brute" => SearchAlgorithm::Brute,
            "kd_tree" => SearchAlgorithm::KdTree,
            _ => return Err(invalid("expected algorithm='auto', 'brute' or 'kd_tree'")),
        };
        Ok(Self {
            rule: NearestNeighbors::new(),
            distance,
            algorithm,
            leaf_size,
        })
    }

    fn dense(&self, x: Matrix) -> sklearn_rust::Result<Index> {
        self.rule
            .fit_owned_with_leaf_size(x, self.distance, self.algorithm, self.leaf_size)
    }

    fn sparse(&self, x: &CsrMatrix) -> sklearn_rust::Result<SparseIndex> {
        if self.distance == DistanceMetric::SquaredEuclidean {
            return Err("sqeuclidean requires dense training rows");
        }
        if self.algorithm == SearchAlgorithm::KdTree {
            return Err("kd_tree requires dense training rows");
        }
        self.rule.fit_sparse_with_metric(x, self.distance)
    }
}

#[derive(Clone, serde::Serialize, serde::Deserialize)]
enum Model {
    Search(Index),
    Votes(FittedKNeighborsClassifier),
    Mean(FittedKNeighborsRegressor),
    Outlier(FittedLocalOutlierFactor),
    SparseSearch(SparseIndex),
    SparseVotes(FittedKNeighborsClassifier<SparseIndex>),
    SparseMean(FittedKNeighborsRegressor<SparseIndex>),
    SparseOutlier(FittedLocalOutlierFactor<SparseIndex>),
    MultiVotes(MultiNeighborClassifier),
    MultiMean(MultiNeighborRegressor),
    SparseMultiVotes(MultiNeighborClassifier<SparseIndex>),
    SparseMultiMean(MultiNeighborRegressor<SparseIndex>),
}

fn sparse_graph(
    index: &SparseIndex,
    x: Option<Features<'_>>,
    k: Option<usize>,
    radius: Option<f64>,
) -> sklearn_rust::Result<Graph> {
    if k.is_some() {
        index.kneighbors(x, k)
    } else {
        index.radius_neighbors(x, radius)
    }
}

#[pyclass(module = "sklearn_rust._native")]
#[derive(serde::Serialize, serde::Deserialize)]
pub struct NeighborIndex(Model);

enum FittedIndex<'a> {
    Dense(&'a Index),
    Sparse(&'a SparseIndex),
}

impl NeighborIndex {
    fn index(&self) -> FittedIndex<'_> {
        use FittedIndex::{Dense, Sparse};
        match &self.0 {
            Model::SparseSearch(index) => Sparse(index),
            Model::SparseVotes(m) => Sparse(m.index()),
            Model::SparseMean(m) => Sparse(m.index()),
            Model::SparseOutlier(m) => Sparse(m.index()),
            Model::SparseMultiVotes(m) => Sparse(m.index()),
            Model::SparseMultiMean(m) => Sparse(m.index()),
            Model::Search(index) => Dense(index),
            Model::Votes(m) => Dense(m.index()),
            Model::Mean(m) => Dense(m.index()),
            Model::Outlier(m) => Dense(m.index()),
            Model::MultiVotes(m) => Dense(m.index()),
            Model::MultiMean(m) => Dense(m.index()),
        }
    }

    // Apply Python's dense-only squared distance contract to responses
    // and graphs alike. The native Rust API also supports compressed rows.
    fn query_rows<'a>(&self, x: &'a Rows<'_>) -> PyResult<Snapshot<'a>> {
        if matches!(x, Rows::Compressed(_))
            && let FittedIndex::Dense(index) = self.index()
            && index.effective_metric() == DistanceMetric::SquaredEuclidean
        {
            return Err(invalid("sqeuclidean requires dense queries"));
        }
        x.snapshot()
    }

    fn graph(
        &self,
        x: Option<Features<'_>>,
        k: Option<usize>,
        radius: Option<f64>,
    ) -> sklearn_rust::Result<Graph> {
        let index = match self.index() {
            FittedIndex::Sparse(index) => return sparse_graph(index, x, k, radius),
            FittedIndex::Dense(index) => index,
        };
        let dense = match x {
            Some(Features::Sparse(q)) => {
                return if k.is_some() {
                    index.kneighbors_sparse(q, k)
                } else {
                    index.radius_neighbors_sparse(q, radius)
                };
            }
            Some(Features::Dense(q)) => Some(q),
            None => None,
        };
        if k.is_some() {
            index.kneighbors(dense, k)
        } else {
            index.radius_neighbors(dense, radius)
        }
    }
}

#[pymethods]
impl NeighborIndex {
    fn __deepcopy__(&self, py: Python<'_>, _memo: &Bound<'_, PyAny>) -> Self {
        py.detach(|| Self(self.0.clone()))
    }

    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<state::Reduction<'py>> {
        state::reduce(py, self)
    }

    #[new]
    #[pyo3(signature = (x, k, radius, distance="euclidean", algorithm="auto", leaf_size=30))]
    fn new(
        py: Python<'_>,
        x: Rows<'_>,
        k: usize,
        radius: f64,
        distance: &str,
        algorithm: &str,
        leaf_size: usize,
    ) -> PyResult<Self> {
        let mut search = Search::new(Some((distance, algorithm, leaf_size)))?;
        search.rule = NearestNeighbors {
            n_neighbors: k,
            radius,
        };
        match x.snapshot()? {
            Snapshot::Dense(x) => py.detach(move || search.dense(x)).map(Model::Search),
            Snapshot::Sparse(x) => py.detach(|| search.sparse(x)).map(Model::SparseSearch),
        }
        .map(Self)
        .map_err(invalid)
    }
    #[staticmethod]
    #[pyo3(signature = (x, y, settings, weights, outlier_label, search=None))]
    fn classifier(
        py: Python<'_>,
        x: Rows<'_>,
        y: Classes<'_>,
        settings: (Option<usize>, f64),
        weights: &str,
        outlier_label: Option<usize>,
        search: Option<(&str, &str, usize)>,
    ) -> PyResult<Self> {
        let search = Search::new(search)?;
        let weights = weighting(weights)?;
        let (k, radius) = settings;
        let y = y.as_array().to_owned();
        let x = x.snapshot()?;
        py.detach(move || match k {
            Some(n_neighbors) => {
                let rule = KNeighborsClassifier {
                    n_neighbors,
                    weights,
                };
                match x {
                    Snapshot::Dense(x) => rule.fit_index(search.dense(x)?, y).map(Model::Votes),
                    Snapshot::Sparse(x) => {
                        rule.fit_index(search.sparse(x)?, y).map(Model::SparseVotes)
                    }
                }
            }
            None => {
                let rule = RadiusNeighborsClassifier {
                    radius,
                    weights,
                    outlier_label,
                };
                match x {
                    Snapshot::Dense(x) => rule.fit_index(search.dense(x)?, y).map(Model::Votes),
                    Snapshot::Sparse(x) => {
                        rule.fit_index(search.sparse(x)?, y).map(Model::SparseVotes)
                    }
                }
            }
        })
        .map(Self)
        .map_err(invalid)
    }
    #[staticmethod]
    #[pyo3(signature = (x, y, settings, weights, outliers, search=None))]
    fn multi_classifier(
        py: Python<'_>,
        x: Rows<'_>,
        y: PyReadonlyArray2<'_, usize>,
        settings: (Option<usize>, f64),
        weights: &str,
        outliers: Option<Vec<usize>>,
        search: Option<(&str, &str, usize)>,
    ) -> PyResult<Self> {
        let search = Search::new(search)?;
        let weights = weighting(weights)?;
        let (k, radius) = settings;
        let y = y.as_array().to_owned();
        let x = x.snapshot()?;
        py.detach(move || {
            let model = match k {
                Some(n_neighbors) => {
                    let rule = KNeighborsClassifier {
                        n_neighbors,
                        weights,
                    };
                    match x {
                        Snapshot::Dense(x) => {
                            Model::MultiVotes(rule.fit_multiple_index(search.dense(x)?, y)?)
                        }
                        Snapshot::Sparse(x) => {
                            Model::SparseMultiVotes(rule.fit_multiple_index(search.sparse(x)?, y)?)
                        }
                    }
                }
                None => {
                    let rule = RadiusNeighborsClassifier::new()
                        .with_radius(radius)
                        .with_weights(weights);
                    match x {
                        Snapshot::Dense(x) => {
                            Model::MultiVotes(rule.fit_multiple_index(search.dense(x)?, y)?)
                        }
                        Snapshot::Sparse(x) => {
                            Model::SparseMultiVotes(rule.fit_multiple_index(search.sparse(x)?, y)?)
                        }
                    }
                }
            };
            Ok(match (model, outliers) {
                (model, None) => Self(model),
                (Model::MultiVotes(m), Some(labels)) => {
                    Self(Model::MultiVotes(m.with_outlier_labels(labels)?))
                }
                (Model::SparseMultiVotes(m), Some(labels)) => {
                    Self(Model::SparseMultiVotes(m.with_outlier_labels(labels)?))
                }
                _ => return Err("expected a multi-output classifier"),
            })
        })
        .map_err(invalid)
    }
    #[staticmethod]
    #[pyo3(signature = (x, y, settings, weights, search=None))]
    fn regressor(
        py: Python<'_>,
        x: Rows<'_>,
        y: Y<'_>,
        settings: (Option<usize>, f64),
        weights: &str,
        search: Option<(&str, &str, usize)>,
    ) -> PyResult<Self> {
        let search = Search::new(search)?;
        let weights = weighting(weights)?;
        let (k, radius) = settings;
        let y = y.as_array().to_owned();
        let x = x.snapshot()?;
        py.detach(move || match k {
            Some(n_neighbors) => {
                let rule = KNeighborsRegressor {
                    n_neighbors,
                    weights,
                };
                match x {
                    Snapshot::Dense(x) => rule.fit_index(search.dense(x)?, y).map(Model::Mean),
                    Snapshot::Sparse(x) => {
                        rule.fit_index(search.sparse(x)?, y).map(Model::SparseMean)
                    }
                }
            }
            None => {
                let rule = RadiusNeighborsRegressor { radius, weights };
                match x {
                    Snapshot::Dense(x) => rule.fit_index(search.dense(x)?, y).map(Model::Mean),
                    Snapshot::Sparse(x) => {
                        rule.fit_index(search.sparse(x)?, y).map(Model::SparseMean)
                    }
                }
            }
        })
        .map(Self)
        .map_err(invalid)
    }
    #[staticmethod]
    #[pyo3(signature = (x, y, settings, weights, search=None))]
    fn multi_regressor(
        py: Python<'_>,
        x: Rows<'_>,
        y: X<'_>,
        settings: (Option<usize>, f64),
        weights: &str,
        search: Option<(&str, &str, usize)>,
    ) -> PyResult<Self> {
        let search = Search::new(search)?;
        let weights = weighting(weights)?;
        let (k, radius) = settings;
        let y = y.as_array().to_owned();
        let x = x.snapshot()?;
        py.detach(move || match k {
            Some(n_neighbors) => {
                let rule = KNeighborsRegressor {
                    n_neighbors,
                    weights,
                };
                match x {
                    Snapshot::Dense(x) => rule
                        .fit_multiple_index(search.dense(x)?, y)
                        .map(Model::MultiMean),
                    Snapshot::Sparse(x) => rule
                        .fit_multiple_index(search.sparse(x)?, y)
                        .map(Model::SparseMultiMean),
                }
            }
            None => {
                let rule = RadiusNeighborsRegressor { radius, weights };
                match x {
                    Snapshot::Dense(x) => rule
                        .fit_multiple_index(search.dense(x)?, y)
                        .map(Model::MultiMean),
                    Snapshot::Sparse(x) => rule
                        .fit_multiple_index(search.sparse(x)?, y)
                        .map(Model::SparseMultiMean),
                }
            }
        })
        .map(Self)
        .map_err(invalid)
    }
    #[staticmethod]
    #[pyo3(signature = (x, n_neighbors, contamination, search=None))]
    fn outlier(
        py: Python<'_>,
        x: Rows<'_>,
        n_neighbors: usize,
        contamination: Option<f64>,
        search: Option<(&str, &str, usize)>,
    ) -> PyResult<Self> {
        let search = Search::new(search)?;
        let rule = LocalOutlierFactor {
            n_neighbors,
            contamination,
        };
        let x = x.snapshot()?;
        py.detach(move || match x {
            Snapshot::Dense(x) => rule.fit_index(search.dense(x)?).map(Model::Outlier),
            Snapshot::Sparse(x) => rule.fit_index(search.sparse(x)?).map(Model::SparseOutlier),
        })
        .map(Self)
        .map_err(invalid)
    }
    fn outlier_stats<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<(usize, f64, Bound<'py, PyArray1<f64>>)> {
        let (k, offset, scores) = match &self.0 {
            Model::Outlier(m) => (m.n_neighbors, m.offset, &m.negative_outlier_factor),
            Model::SparseOutlier(m) => (m.n_neighbors, m.offset, &m.negative_outlier_factor),
            _ => return Err(invalid("expected LOF")),
        };
        Ok((k, offset, scores.clone().into_pyarray(py)))
    }
    fn score_samples<'py>(
        &self,
        py: Python<'py>,
        x: Rows<'_>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let x = self.query_rows(&x)?;
        Ok(py
            .detach(|| match &self.0 {
                Model::Outlier(m) => m.score_rows(x.view()),
                Model::SparseOutlier(m) => m.score_rows(x.view()),
                _ => Err("expected LOF"),
            })
            .map_err(invalid)?
            .into_pyarray(py))
    }
    fn predict<'py>(&self, py: Python<'py>, x: Rows<'_>) -> PyResult<Bound<'py, PyAny>> {
        let x = self.query_rows(&x)?;
        // Each variant returns a NumPy array with the fitted response dtype and rank.
        macro_rules! predict {
            ($m:ident, $method:ident) => {
                py.detach(|| $m.$method(x.view()))
                    .map_err(invalid)?
                    .into_pyarray(py)
                    .into_any()
            };
        }
        Ok(match &self.0 {
            Model::Votes(m) => predict!(m, predict_rows),
            Model::Mean(m) => predict!(m, predict_rows),
            Model::SparseVotes(m) => predict!(m, predict_rows),
            Model::SparseMean(m) => predict!(m, predict_rows),
            Model::MultiVotes(m) => predict!(m, predict),
            Model::MultiMean(m) => predict!(m, predict),
            Model::SparseMultiVotes(m) => predict!(m, predict),
            Model::SparseMultiMean(m) => predict!(m, predict),
            _ => return Err(invalid("expected a supervised neighbor model")),
        })
    }
    fn multi_probabilities<'py>(
        &self,
        py: Python<'py>,
        x: Rows<'_>,
    ) -> PyResult<Vec<Bound<'py, PyArray2<f64>>>> {
        let x = self.query_rows(&x)?;
        let values = py
            .detach(|| match &self.0 {
                Model::MultiVotes(m) => m.predict_proba(x.view()),
                Model::SparseMultiVotes(m) => m.predict_proba(x.view()),
                _ => Err("expected a multi-output classifier"),
            })
            .map_err(invalid)?;
        Ok(values.into_iter().map(|p| p.into_pyarray(py)).collect())
    }
    fn probabilities<'py>(
        &self,
        py: Python<'py>,
        x: Rows<'_>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let x = self.query_rows(&x)?;
        Ok(py
            .detach(|| match &self.0 {
                Model::Votes(m) => m.predict_proba_rows(x.view()),
                Model::SparseVotes(m) => m.predict_proba_rows(x.view()),
                _ => Err("expected a classifier"),
            })
            .map_err(invalid)?
            .into_pyarray(py))
    }
    // Transfer flat edges once. Python can reshape fixed-k results or
    // wrap these buffers directly as CSR, keeping explicit zero distances.
    fn query<'py>(
        &self,
        py: Python<'py>,
        x: Option<Rows<'_>>,
        k: Option<usize>,
        radius: Option<f64>,
        sort: bool,
    ) -> PyResult<Edges<'py>> {
        let snapshot = x.as_ref().map(|q| self.query_rows(q)).transpose()?;
        let x = snapshot.as_ref().map(Snapshot::view);
        let (distances, indices, ptr) = py
            .detach(|| {
                let graph = self.graph(x, k, radius)?;
                let size = graph.iter().map(Vec::len).sum();
                let mut distances = Vec::with_capacity(size);
                let mut indices = Vec::with_capacity(size);
                let mut ptr = Vec::with_capacity(graph.len() + 1);
                ptr.push(0);
                for mut row in graph {
                    if !sort {
                        row.sort_unstable_by_key(|edge| edge.0);
                    }
                    for (i, d) in row {
                        distances.push(d);
                        indices.push(i);
                    }
                    ptr.push(indices.len());
                }
                Ok::<_, sklearn_rust::Error>((distances, indices, ptr))
            })
            .map_err(invalid)?;
        Ok((
            distances.into_pyarray(py),
            indices.into_pyarray(py),
            ptr.into_pyarray(py),
        ))
    }
}
