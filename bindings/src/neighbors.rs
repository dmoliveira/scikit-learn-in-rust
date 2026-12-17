use super::{Classes, X, Y, features::Input, hierarchy::metric, invalid, state};
use numpy::{IntoPyArray, PyArray1, PyArray2};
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
    fn new(py: Python<'_>, x: X<'_>, y: Classes<'_>) -> PyResult<Self> {
        let (x, y) = (x.as_array().to_owned(), y.as_array().to_owned());
        py.detach(|| NearestCentroid::fit(&x, &y))
            .map(Self)
            .map_err(invalid)
    }
    fn centroids<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        self.0.centroids().clone().into_pyarray(py)
    }
    fn predict<'py>(&self, py: Python<'py>, x: X<'_>) -> PyResult<Bound<'py, PyArray1<usize>>> {
        let x = x.as_array().to_owned();
        Ok(py
            .detach(|| self.0.predict(&x))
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

// Detach with an owned copy of NumPy memory or a borrow of frozen CSR storage.
enum Prepared<'a> {
    Dense(Matrix),
    Sparse(&'a CsrMatrix),
}

impl Rows<'_> {
    fn prepare(&self) -> PyResult<Prepared<'_>> {
        match self {
            Self::Dense(x) => {
                let rows = x.as_array();
                // Empty NumPy slices can have invalid strides for an owned copy.
                if rows.is_empty() {
                    return Err(invalid("expected at least one sample and feature"));
                }
                Ok(Prepared::Dense(rows.to_owned()))
            }
            Self::Compressed(rows) => match rows.view() {
                Features::Sparse(x) => Ok(Prepared::Sparse(x)),
                Features::Dense(_) => Err(invalid("expected compressed rows")),
            },
        }
    }
}

impl Prepared<'_> {
    fn view(&self) -> Features<'_> {
        match self {
            Self::Dense(x) => Features::Dense(x),
            Self::Sparse(x) => Features::Sparse(x),
        }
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
}

macro_rules! fit_neighbors {
    ($rule:expr, $x:expr, $y:expr, $dense:ident, $sparse:ident) => {
        match $x {
            Prepared::Dense(x) => $rule.fit_owned(x, $y).map(Model::$dense),
            Prepared::Sparse(x) => $rule.fit_sparse(x, &$y).map(Model::$sparse),
        }
    };
}

#[pyclass(module = "sklearn_rust._native")]
#[derive(serde::Serialize, serde::Deserialize)]
pub struct NeighborIndex(Model);

impl NeighborIndex {
    fn graph(
        &self,
        x: Option<Features<'_>>,
        k: Option<usize>,
        radius: Option<f64>,
    ) -> sklearn_rust::Result<Graph> {
        let sparse_graph = |index: &SparseIndex| {
            if k.is_some() {
                index.kneighbors(x, k)
            } else {
                index.radius_neighbors(x, radius)
            }
        };
        let index = match &self.0 {
            Model::SparseSearch(index) => return sparse_graph(index),
            Model::SparseVotes(m) => return sparse_graph(m.index()),
            Model::SparseMean(m) => return sparse_graph(m.index()),
            Model::SparseOutlier(m) => return sparse_graph(m.index()),
            Model::Search(index) => index,
            Model::Votes(m) => m.index(),
            Model::Mean(m) => m.index(),
            Model::Outlier(m) => m.index(),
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
    #[pyo3(signature = (x, k, radius, distance="euclidean"))]
    fn new(py: Python<'_>, x: Rows<'_>, k: usize, radius: f64, distance: &str) -> PyResult<Self> {
        let distance = metric(distance)?;
        let rule = NearestNeighbors {
            n_neighbors: k,
            radius,
        };
        let x = x.prepare()?;
        py.detach(move || match x {
            Prepared::Dense(x) => rule.fit_owned_with_metric(x, distance).map(Model::Search),
            Prepared::Sparse(x) => rule
                .fit_sparse_with_metric(x, distance)
                .map(Model::SparseSearch),
        })
        .map(Self)
        .map_err(invalid)
    }
    #[staticmethod]
    fn classifier(
        py: Python<'_>,
        x: Rows<'_>,
        y: Classes<'_>,
        settings: (Option<usize>, f64),
        weights: &str,
        outlier_label: Option<usize>,
    ) -> PyResult<Self> {
        let weights = weighting(weights)?;
        let (k, radius) = settings;
        let (x, y) = (x.prepare()?, y.as_array().to_owned());
        py.detach(move || match k {
            Some(n_neighbors) => {
                let rule = KNeighborsClassifier {
                    n_neighbors,
                    weights,
                };
                fit_neighbors!(rule, x, y, Votes, SparseVotes)
            }
            None => {
                let rule = RadiusNeighborsClassifier {
                    radius,
                    weights,
                    outlier_label,
                };
                fit_neighbors!(rule, x, y, Votes, SparseVotes)
            }
        })
        .map(Self)
        .map_err(invalid)
    }
    #[staticmethod]
    fn regressor(
        py: Python<'_>,
        x: Rows<'_>,
        y: Y<'_>,
        settings: (Option<usize>, f64),
        weights: &str,
    ) -> PyResult<Self> {
        let weights = weighting(weights)?;
        let (k, radius) = settings;
        let (x, y) = (x.prepare()?, y.as_array().to_owned());
        py.detach(move || match k {
            Some(n_neighbors) => {
                let rule = KNeighborsRegressor {
                    n_neighbors,
                    weights,
                };
                fit_neighbors!(rule, x, y, Mean, SparseMean)
            }
            None => {
                let rule = RadiusNeighborsRegressor { radius, weights };
                fit_neighbors!(rule, x, y, Mean, SparseMean)
            }
        })
        .map(Self)
        .map_err(invalid)
    }
    #[staticmethod]
    fn outlier(
        py: Python<'_>,
        x: Rows<'_>,
        n_neighbors: usize,
        contamination: Option<f64>,
    ) -> PyResult<Self> {
        let x = x.prepare()?;
        let rule = LocalOutlierFactor {
            n_neighbors,
            contamination,
        };
        py.detach(move || match x {
            Prepared::Dense(x) => rule.fit_owned(x).map(Model::Outlier),
            Prepared::Sparse(x) => rule.fit_sparse(x).map(Model::SparseOutlier),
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
        let x = x.prepare()?;
        let q = x.view();
        let scores = py.detach(|| match &self.0 {
            Model::Outlier(m) => m.score_samples_features(q),
            Model::SparseOutlier(m) => m.score_samples_features(q),
            _ => Err("expected LOF"),
        });
        Ok(scores.map_err(invalid)?.into_pyarray(py))
    }
    fn predict<'py>(&self, py: Python<'py>, x: Rows<'_>) -> PyResult<Bound<'py, PyAny>> {
        let x = x.prepare()?;
        let q = x.view();
        Ok(match &self.0 {
            Model::Votes(m) => py
                .detach(|| m.predict_features(q))
                .map_err(invalid)?
                .into_pyarray(py)
                .into_any(),
            Model::SparseVotes(m) => py
                .detach(|| m.predict_features(q))
                .map_err(invalid)?
                .into_pyarray(py)
                .into_any(),
            Model::Mean(m) => py
                .detach(|| m.predict_features(q))
                .map_err(invalid)?
                .into_pyarray(py)
                .into_any(),
            Model::SparseMean(m) => py
                .detach(|| m.predict_features(q))
                .map_err(invalid)?
                .into_pyarray(py)
                .into_any(),
            _ => return Err(invalid("expected a supervised neighbor model")),
        })
    }
    fn probabilities<'py>(
        &self,
        py: Python<'py>,
        x: Rows<'_>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let x = x.prepare()?;
        let q = x.view();
        let p = py.detach(|| match &self.0 {
            Model::Votes(m) => m.predict_proba_features(q),
            Model::SparseVotes(m) => m.predict_proba_features(q),
            _ => Err("expected a classifier"),
        });
        Ok(p.map_err(invalid)?.into_pyarray(py))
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
        let rows = x.as_ref().map(Rows::prepare).transpose()?;
        let x = rows.as_ref().map(Prepared::view);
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
