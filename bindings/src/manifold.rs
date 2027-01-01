use super::{
    X,
    features::{Input, output},
    invalid,
    reachability::distance,
};
use numpy::{IntoPyArray, PyArray2};
use pyo3::{prelude::*, types::PyDict};
use sklearn_rust::{
    Matrix,
    csr::Features,
    manifold::{
        ClassicalMDS, Isomap, IsomapNeighbors, IsomapProjection, LleMethod, LocalProjection,
        LocallyLinearEmbedding, MDS, MdsInit, TSNE, TsneInit, TsneMethod, trustworthiness,
    },
};

type Iteration = (bool, usize, usize, f64, u32, Option<bool>);

#[pyfunction]
pub fn neighborhood_score(
    py: Python<'_>,
    x: &Input,
    embedding: X<'_>,
    k: usize,
    name: &str,
) -> PyResult<f64> {
    let metric = distance(name, 2.)?;
    let z = embedding.as_array().to_owned();
    py.detach(|| trustworthiness(x.view(), &z, k, metric))
        .map_err(invalid)
}

type Schedule = (f64, Option<f64>, usize, usize, f64);

#[pyclass(frozen)]
pub struct NeighborEmbedding(TSNE);

#[pymethods]
impl NeighborEmbedding {
    #[new]
    fn new(
        k: usize,
        perplexity: f64,
        metric: (&str, f64),
        method: (&str, f64),
        init: (&str, Option<X<'_>>, u32),
        schedule: Schedule,
    ) -> PyResult<Self> {
        let (early_exaggeration, learning_rate, max_iter, n_iter_without_progress, min_grad_norm) =
            schedule;
        let method = match method {
            ("exact", _) => TsneMethod::Exact,
            ("barnes_hut", angle) => TsneMethod::BarnesHut { angle },
            _ => return Err(invalid("expected exact or barnes_hut")),
        };
        let seed = init.2;
        let init = match init {
            ("pca", None, _) => TsneInit::Pca,
            ("random", None, _) => TsneInit::Random,
            ("coordinates", Some(z), _) => TsneInit::Coordinates(z.as_array().to_owned()),
            _ => return Err(invalid("expected pca, random or starting coordinates")),
        };
        Ok(Self(TSNE {
            n_components: k,
            perplexity,
            metric: distance(metric.0, metric.1)?,
            method,
            init,
            seed,
            early_exaggeration,
            learning_rate,
            max_iter,
            n_iter_without_progress,
            min_grad_norm,
        }))
    }
    fn probabilities<'py>(
        &self,
        py: Python<'py>,
        x: &Input,
        sparse: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let p = py
            .detach(|| self.0.joint_probabilities(x.view()))
            .map_err(invalid)?;
        output(py, p, sparse)
    }
    fn fit<'py>(&self, py: Python<'py>, x: &Input) -> PyResult<Bound<'py, PyDict>> {
        let fit = py.detach(|| self.0.fit(x.view())).map_err(invalid)?;
        let attrs = PyDict::new(py);
        attrs.set_item("embedding_", fit.embedding.into_pyarray(py))?;
        attrs.set_item("learning_rate_", fit.learning_rate)?;
        attrs.set_item("kl_divergence_", fit.kl_divergence)?;
        // scikit-learn reports the zero-based index of the last step.
        attrs.set_item("n_iter_", fit.iterations - 1)?;
        Ok(attrs)
    }
}

#[pyfunction]
pub fn scale_distances<'py>(
    py: Python<'py>,
    x: &Input,
    dimensions: usize,
    metric: (&str, f64),
    settings: Option<Iteration>,
    start: (&str, Option<X<'_>>),
) -> PyResult<Bound<'py, PyDict>> {
    let metric = distance(metric.0, metric.1)?;
    let attrs = PyDict::new(py);
    let (z, d) =
        if let Some((metric_mds, n_init, max_iter, eps, seed, normalized_stress)) = settings {
            let init = match start {
                (_, Some(a)) => MdsInit::Coordinates(a.as_array().to_owned()),
                ("classical_mds", None) => MdsInit::Classical,
                ("random", None) => MdsInit::Random,
                _ => return Err(invalid("expected classical_mds or random initialization")),
            };
            let cfg = MDS {
                n_components: dimensions,
                metric,
                metric_mds,
                n_init,
                max_iter,
                eps,
                seed,
                init,
                normalized_stress,
            };
            let fit = py.detach(|| cfg.fit(x.view())).map_err(invalid)?;
            attrs.set_item("stress_", fit.stress)?;
            attrs.set_item("n_iter_", fit.iterations)?;
            (fit.embedding, fit.dissimilarity_matrix)
        } else {
            let fit = py
                .detach(|| ClassicalMDS(dimensions).fit_with_metric(x.view(), metric))
                .map_err(invalid)?;
            attrs.set_item("eigenvalues_", fit.eigenvalues.into_pyarray(py))?;
            (fit.embedding, fit.dissimilarity_matrix)
        };
    attrs.set_item("embedding_", z.into_pyarray(py))?;
    attrs.set_item("dissimilarity_matrix_", d.into_pyarray(py))?;
    Ok(attrs)
}

enum Fit {
    Geodesic(Box<IsomapProjection>),
    Local(LocalProjection),
}

#[pyclass(frozen)]
pub struct NeighborhoodMap(Fit);

fn dense(x: &Input) -> PyResult<&Matrix> {
    match x.view() {
        Features::Dense(a) => Ok(a),
        _ => Err(invalid("LLE requires dense features")),
    }
}

#[pymethods]
impl NeighborhoodMap {
    #[staticmethod]
    #[pyo3(signature = (x, n_components, metric, limits, single=false, path_method="D"))]
    fn isomap(
        py: Python<'_>,
        x: &Input,
        n_components: usize,
        metric: (&str, f64),
        limits: (Option<usize>, Option<f64>),
        single: bool,
        path_method: &str,
    ) -> PyResult<Self> {
        use sklearn_rust::manifold::IsomapPathMethod;
        let method = match path_method {
            "D" => IsomapPathMethod::Dijkstra,
            "FW" => IsomapPathMethod::FloydWarshall,
            "auto" => IsomapPathMethod::Auto,
            _ => return Err(invalid("path_method must be 'auto', 'D' or 'FW'")),
        };
        let neighbors = match limits {
            (Some(k), None) => IsomapNeighbors::Count(k),
            (None, Some(r)) => IsomapNeighbors::Radius(r),
            _ => return Err(invalid("set exactly one of n_neighbors and radius")),
        };
        let cfg = Isomap {
            n_components,
            neighbors,
            metric: distance(metric.0, metric.1)?,
        };
        let fit = py
            .detach(|| {
                if single {
                    cfg.fit_f32_graph_with_path_method(x.view(), method)
                } else {
                    cfg.fit_with_path_method(x.view(), method)
                }
            })
            .map_err(invalid)?;
        Ok(Self(Fit::Geodesic(Box::new(fit))))
    }
    #[staticmethod]
    fn lle(
        py: Python<'_>,
        x: &Input,
        n_components: usize,
        n_neighbors: usize,
        method: &str,
        options: (f64, f64, f64),
    ) -> PyResult<Self> {
        let x = dense(x)?;
        let (reg, hessian_tol, modified_tol) = options;
        let method = match method {
            "standard" => LleMethod::Standard,
            "modified" => LleMethod::Modified,
            "hessian" => LleMethod::Hessian,
            "ltsa" => LleMethod::Ltsa,
            _ => return Err(invalid("expected standard, modified, hessian or ltsa")),
        };
        let cfg = LocallyLinearEmbedding {
            n_components,
            n_neighbors,
            reg,
            method,
            hessian_tol,
            modified_tol,
        };
        let fit = py.detach(|| cfg.fit(x)).map_err(invalid)?;
        Ok(Self(Fit::Local(fit)))
    }
    fn attributes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let attrs = PyDict::new(py);
        let z = match &self.0 {
            Fit::Geodesic(fit) => {
                attrs.set_item("dist_matrix_", fit.dist_matrix.clone().into_pyarray(py))?;
                attrs.set_item("eigenvalues_", fit.eigenvalues.clone().into_pyarray(py))?;
                attrs.set_item("n_connected_components_", fit.n_connected_components)?;
                attrs.set_item("_error", fit.reconstruction_error())?;
                &fit.embedding
            }
            Fit::Local(fit) => {
                attrs.set_item("reconstruction_error_", fit.reconstruction_error)?;
                &fit.embedding
            }
        };
        attrs.set_item("embedding_", z.clone().into_pyarray(py))?;
        Ok(attrs)
    }
    fn transform<'py>(&self, py: Python<'py>, x: &Input) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let z = match &self.0 {
            Fit::Geodesic(fit) => py.detach(|| fit.transform(x.view())),
            Fit::Local(fit) => {
                let a = dense(x)?;
                py.detach(|| fit.transform(a))
            }
        };
        Ok(z.map_err(invalid)?.into_pyarray(py))
    }
}
