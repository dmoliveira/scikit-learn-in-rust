use super::{Classes, X, Y, features::Input, hierarchy::metric, invalid, state};
use numpy::{IntoPyArray, PyArray1, PyArray2};
use pyo3::prelude::*;
use sklearn_rust::{csr::Features, neighbors::*};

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
    fn new(py: Python<'_>, x: &Input, y: Classes<'_>) -> PyResult<Self> {
        let y = y.as_array().to_owned();
        py.detach(|| match x.view() {
            Features::Dense(rows) => NearestCentroid::fit(rows, &y),
            Features::Sparse(rows) => NearestCentroid::fit_sparse(rows, &y),
        })
        .map(Self)
        .map_err(invalid)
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
    fn output_width(&self) -> usize {
        self.0.components.nrows()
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

fn search_rows(x: X<'_>) -> PyResult<sklearn_rust::Matrix> {
    let rows = x.as_array();
    // NumPy's empty shapes can have zero strides. Check before ndarray
    // tries to construct a mutable copy with the same layout.
    if rows.is_empty() {
        return Err(invalid("expected at least one sample and feature"));
    }
    Ok(rows.to_owned())
}

#[derive(Clone, serde::Serialize, serde::Deserialize)]
enum Model {
    Search(Index),
    Votes(FittedKNeighborsClassifier),
    Mean(FittedKNeighborsRegressor),
    Outlier(FittedLocalOutlierFactor),
    SparseSearch(SparseIndex),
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
        let index = match &self.0 {
            Model::SparseSearch(index) => {
                return if k.is_some() {
                    index.kneighbors(x, k)
                } else {
                    index.radius_neighbors(x, radius)
                };
            }
            Model::Search(index) => index,
            Model::Votes(m) => m.index(),
            Model::Mean(m) => m.index(),
            Model::Outlier(m) => m.index(),
        };
        let dense = match x {
            Some(Features::Sparse(q)) => {
                if index.effective_metric() == DistanceMetric::SquaredEuclidean {
                    return Err("sqeuclidean requires dense queries");
                }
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
    #[pyo3(signature = (x, k, radius, distance="euclidean", algorithm="auto"))]
    fn new(
        py: Python<'_>,
        x: Rows<'_>,
        k: usize,
        radius: f64,
        distance: &str,
        algorithm: &str,
    ) -> PyResult<Self> {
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
        let rule = NearestNeighbors {
            n_neighbors: k,
            radius,
        };
        match x {
            Rows::Dense(x) => {
                let x = search_rows(x)?;
                py.detach(move || rule.fit_owned_with_algorithm(x, distance, algorithm))
                    .map(Model::Search)
            }
            Rows::Compressed(x) => {
                if distance == DistanceMetric::SquaredEuclidean {
                    return Err(invalid("sqeuclidean requires dense training rows"));
                }
                if algorithm == SearchAlgorithm::KdTree {
                    return Err(invalid("kd_tree requires dense training rows"));
                }
                let Features::Sparse(x) = x.view() else {
                    return Err(invalid("expected compressed training rows"));
                };
                py.detach(|| rule.fit_sparse_with_metric(x, distance))
                    .map(Model::SparseSearch)
            }
        }
        .map(Self)
        .map_err(invalid)
    }
    #[staticmethod]
    fn classifier(
        py: Python<'_>,
        x: X<'_>,
        y: Classes<'_>,
        settings: (Option<usize>, f64),
        weights: &str,
        outlier_label: Option<usize>,
    ) -> PyResult<Self> {
        let weights = weighting(weights)?;
        let (k, radius) = settings;
        let (x, y) = (x.as_array().to_owned(), y.as_array().to_owned());
        py.detach(move || match k {
            Some(n_neighbors) => KNeighborsClassifier {
                n_neighbors,
                weights,
            }
            .fit_owned(x, y),
            None => RadiusNeighborsClassifier {
                radius,
                weights,
                outlier_label,
            }
            .fit_owned(x, y),
        })
        .map(|m| Self(Model::Votes(m)))
        .map_err(invalid)
    }
    #[staticmethod]
    fn regressor(
        py: Python<'_>,
        x: X<'_>,
        y: Y<'_>,
        settings: (Option<usize>, f64),
        weights: &str,
    ) -> PyResult<Self> {
        let weights = weighting(weights)?;
        let (k, radius) = settings;
        let (x, y) = (x.as_array().to_owned(), y.as_array().to_owned());
        py.detach(move || match k {
            Some(n_neighbors) => KNeighborsRegressor {
                n_neighbors,
                weights,
            }
            .fit_owned(x, y),
            None => RadiusNeighborsRegressor { radius, weights }.fit_owned(x, y),
        })
        .map(|m| Self(Model::Mean(m)))
        .map_err(invalid)
    }
    #[staticmethod]
    fn outlier(
        py: Python<'_>,
        x: X<'_>,
        n_neighbors: usize,
        contamination: Option<f64>,
    ) -> PyResult<Self> {
        let x = x.as_array().to_owned();
        py.detach(move || {
            LocalOutlierFactor {
                n_neighbors,
                contamination,
            }
            .fit_owned(x)
        })
        .map(|m| Self(Model::Outlier(m)))
        .map_err(invalid)
    }
    fn outlier_stats<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<(usize, f64, Bound<'py, PyArray1<f64>>)> {
        let Model::Outlier(m) = &self.0 else {
            return Err(invalid("expected LOF"));
        };
        Ok((
            m.n_neighbors,
            m.offset,
            m.negative_outlier_factor.clone().into_pyarray(py),
        ))
    }
    fn score_samples<'py>(&self, py: Python<'py>, x: X<'_>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let Model::Outlier(m) = &self.0 else {
            return Err(invalid("expected LOF"));
        };
        let x = x.as_array().to_owned();
        Ok(py
            .detach(|| m.score_samples(&x))
            .map_err(invalid)?
            .into_pyarray(py))
    }
    fn predict<'py>(&self, py: Python<'py>, x: X<'_>) -> PyResult<Bound<'py, PyAny>> {
        let x = x.as_array().to_owned();
        Ok(match &self.0 {
            Model::Votes(m) => py
                .detach(|| m.predict(&x))
                .map_err(invalid)?
                .into_pyarray(py)
                .into_any(),
            Model::Mean(m) => py
                .detach(|| m.predict(&x))
                .map_err(invalid)?
                .into_pyarray(py)
                .into_any(),
            _ => return Err(invalid("expected a supervised neighbor model")),
        })
    }
    fn probabilities<'py>(&self, py: Python<'py>, x: X<'_>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let Model::Votes(m) = &self.0 else {
            return Err(invalid("expected a classifier"));
        };
        let x = x.as_array().to_owned();
        Ok(py
            .detach(|| m.predict_proba(&x))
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
        let dense;
        let x = match x {
            Some(Rows::Dense(x)) => {
                dense = search_rows(x)?;
                Some(Features::Dense(&dense))
            }
            Some(Rows::Compressed(ref rows)) => Some(rows.view()),
            None => None,
        };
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
