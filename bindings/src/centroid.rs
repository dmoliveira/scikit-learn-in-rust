use super::{X, Y, features::Input, invalid, state};
use numpy::{IntoPyArray, PyArray1, PyArray2, PyUntypedArrayMethods};
use pyo3::prelude::*;
use sklearn_rust::cluster::{
    BisectingClusters, BisectingKMeans, BisectingStrategy, CentroidInit, Clusters,
    DenseKMeansInput, KMeans, MiniBatchClusters, MiniBatchKMeans,
};
use sklearn_rust::{Labels, Matrix, csr::Features};

#[derive(Clone, serde::Serialize, serde::Deserialize)]
enum Fit {
    Lloyd(Clusters),
    Bisect(Box<BisectingClusters>),
    Mini(Box<MiniBatchClusters>),
}

impl Fit {
    fn predict(&self, x: Features<'_>) -> sklearn_rust::Result<Labels> {
        match self {
            Self::Lloyd(model) => model.predict(x),
            Self::Bisect(model) => model.predict(x),
            Self::Mini(model) => model.predict(x),
        }
    }
}

fn predict_wide(py: Python<'_>, model: &Clusters, x: X<'_>) -> PyResult<Labels> {
    let rows = x.shape()[0];
    #[cfg(target_os = "macos")]
    if model.can_bound_labels() {
        let mut labels = vec![0; rows];
        if prediction_blocks(&x, |start, block| {
            let dst = &mut labels[start..start + block.nrows()];
            Ok(py.detach(|| model.bounded_labels(block, dst)))
        })? {
            return Ok(Labels::from_vec(labels));
        }
        // An extreme or nonfinite block needs the original error ordering
        // and global inertia reduction. Replay every row, including the prefix.
    }
    let mut prediction = model.dense_prediction(rows).map_err(invalid)?;
    prediction_blocks(&x, |_, block| {
        py.detach(|| prediction.push(block)).map_err(invalid)?;
        Ok(true)
    })?;
    prediction.finish().map_err(invalid)
}

fn prediction_blocks(
    x: &X<'_>,
    mut push: impl FnMut(usize, &Matrix) -> PyResult<bool>,
) -> PyResult<bool> {
    let (rows, width) = x.as_array().dim();
    let capacity = ((8 << 20) / size_of::<f64>() / width).max(1).min(rows);
    let mut owned = Vec::with_capacity(capacity * width);
    for start in (0..rows).step_by(capacity) {
        let end = (start + capacity).min(rows);
        let source = x
            .as_slice()
            .ok()
            .and_then(|values| values.get(start * width..end * width))
            .ok_or_else(|| invalid("expected contiguous dense rows for the whole query"))?;
        owned.extend_from_slice(source);
        // The NumPy view is only read while attached. Reuse the Rust-owned
        // buffer for the next block after all distance workers have returned.
        let block = Matrix::from_shape_vec((end - start, width), owned)
            .map_err(|_| invalid("invalid dense prediction block"))?;
        if !push(start, &block)? {
            return Ok(false);
        }
        owned = block.into_raw_vec_and_offset().0;
        owned.clear();
    }
    Ok(true)
}

#[pyclass(module = "sklearn_rust._native")]
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Centroids(Fit);

type MiniOptions = (usize, Option<usize>, Option<usize>, f64, bool, bool);

#[derive(FromPyObject)]
enum CentroidRows<'py> {
    Owned(PyRef<'py, Input>),
    Dense(X<'py>),
}

#[pymethods]
impl Centroids {
    fn __deepcopy__(&self, py: Python<'_>, _memo: &Bound<'_, PyAny>) -> Self {
        py.detach(|| Self(self.0.clone()))
    }

    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<state::Reduction<'py>> {
        state::reduce(py, self)
    }

    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (x, settings, initial, weights, mini, bisect, single=false))]
    fn new(
        py: Python<'_>,
        x: CentroidRows<'_>,
        settings: (usize, usize, u32, Option<usize>, f64),
        initial: (&str, Option<X<'_>>),
        weights: Option<Y<'_>>,
        mini: Option<MiniOptions>,
        bisect: Option<&str>,
        single: bool,
    ) -> PyResult<Self> {
        let (n_clusters, max_iter, seed, n_init, tol) = settings;
        let init = match initial {
            ("k-means++", None) => CentroidInit::KMeansPlusPlus,
            ("random", None) => CentroidInit::Random,
            ("centers", Some(a)) => CentroidInit::Centers(a.as_array().to_owned()),
            _ => {
                return Err(invalid(
                    "expected 'k-means++', 'random' or explicit centers",
                ));
            }
        };
        let weights = weights.map(|w| w.as_array().to_owned());
        let lloyd = KMeans {
            n_clusters,
            max_iter,
            seed: seed.into(),
        };
        let x: &Input = match &x {
            CentroidRows::Owned(rows) => rows,
            CentroidRows::Dense(rows) => {
                if mini.is_some() || bisect.is_some() {
                    return Err(invalid("expected owned input for this clustering strategy"));
                }
                let data = DenseKMeansInput::new(rows.as_array(), init).map_err(invalid)?;
                return py
                    .detach(move || data.fit(&lloyd, weights.as_ref(), n_init, tol))
                    .map(|fit| Self(Fit::Lloyd(fit)))
                    .map_err(invalid);
            }
        };
        py.detach(move || {
            if let Some(strategy) = bisect {
                let cfg = BisectingKMeans {
                    n_clusters,
                    max_iter,
                    seed,
                    tol,
                    init,
                    n_init: n_init.ok_or("bisecting requires a positive integer n_init")?,
                    strategy: match strategy {
                        "biggest_inertia" => BisectingStrategy::BiggestInertia,
                        "largest_cluster" => BisectingStrategy::LargestCluster,
                        _ => return Err("expected 'biggest_inertia' or 'largest_cluster'"),
                    },
                };
                let fit = match (single, weights.as_ref()) {
                    (true, w) => cfg.fit_f32_centers(x.view(), w),
                    (false, Some(w)) => cfg.fit_with_sample_weight(x.view(), w),
                    (false, None) => cfg.fit(x.view()),
                }?;
                return Ok(Fit::Bisect(Box::new(fit)));
            }
            let Some((
                batch_size,
                init_size,
                max_no_improvement,
                reassignment_ratio,
                compute_labels,
                online,
            )) = mini
            else {
                return lloyd
                    .fit_with_options(x.view(), weights.as_ref(), &init, n_init, tol)
                    .map(Fit::Lloyd);
            };
            let cfg = MiniBatchKMeans {
                n_clusters,
                init,
                seed,
                batch_size,
                max_iter,
                tol,
                max_no_improvement,
                init_size,
                n_init,
                reassignment_ratio,
                compute_labels,
            };
            let fit = match (online, weights.as_ref()) {
                (false, None) => cfg.fit(x.view()),
                (false, Some(w)) => cfg.fit_with_sample_weight(x.view(), w),
                (true, None) => cfg.partial_fit(x.view()),
                (true, Some(w)) => cfg.partial_fit_with_sample_weight(x.view(), w),
            }?;
            Ok(Fit::Mini(Box::new(fit)))
        })
        .map(Self)
        .map_err(invalid)
    }
    fn update(&mut self, py: Python<'_>, x: &Input, weights: Option<Y<'_>>) -> PyResult<()> {
        let Fit::Mini(fit) = &mut self.0 else {
            return Err(invalid("partial_fit requires MiniBatchKMeans"));
        };
        let weights = weights.map(|w| w.as_array().to_owned());
        py.detach(|| match weights {
            Some(ref w) => fit.partial_fit_with_sample_weight(x.view(), w),
            None => fit.partial_fit(x.view()),
        })
        .map_err(invalid)
    }
    fn predict<'py>(
        &self,
        py: Python<'py>,
        x: CentroidRows<'_>,
    ) -> PyResult<Bound<'py, PyArray1<usize>>> {
        let labels = match x {
            CentroidRows::Owned(x) => {
                let rows = x.view();
                py.detach(|| self.0.predict(rows)).map_err(invalid)?
            }
            CentroidRows::Dense(x) => match &self.0 {
                Fit::Lloyd(model)
                    if x.is_c_contiguous()
                        && !x.is_empty()
                        && x.shape()[1] == model.centers.ncols() =>
                {
                    predict_wide(py, model, x)?
                }
                _ => {
                    let owned = x.as_array().to_owned();
                    py.detach(|| self.0.predict((&owned).into()))
                        .map_err(invalid)?
                }
            },
        };
        Ok(labels.into_pyarray(py))
    }
    fn transform<'py>(&self, py: Python<'py>, x: &Input) -> PyResult<Bound<'py, PyArray2<f64>>> {
        Ok(py
            .detach(|| match &self.0 {
                Fit::Lloyd(m) => m.transform(x.view()),
                Fit::Bisect(m) => m.transform(x.view()),
                Fit::Mini(m) => m.transform(x.view()),
            })
            .map_err(invalid)?
            .into_pyarray(py))
    }
    fn score(&self, py: Python<'_>, x: &Input, weights: Option<Y<'_>>) -> PyResult<f64> {
        let weights = weights.map(|w| w.as_array().to_owned());
        py.detach(|| match (&self.0, weights.as_ref()) {
            (Fit::Lloyd(m), None) => m.score(x.view()),
            (Fit::Lloyd(m), Some(w)) => m.score_with_sample_weight(x.view(), w),
            (Fit::Bisect(m), None) => m.score(x.view()),
            (Fit::Bisect(m), Some(w)) => m.score_with_sample_weight(x.view(), w),
            (Fit::Mini(m), None) => m.score(x.view()),
            (Fit::Mini(m), Some(w)) => m.score_with_sample_weight(x.view(), w),
        })
        .map_err(invalid)
    }
    fn centers<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        match &self.0 {
            Fit::Lloyd(m) => &m.centers,
            Fit::Bisect(m) => &m.centers,
            Fit::Mini(m) => m.centers(),
        }
        .clone()
        .into_pyarray(py)
    }
    fn labels<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray1<usize>>> {
        match &self.0 {
            Fit::Lloyd(m) => Some(&m.labels),
            Fit::Bisect(m) => Some(&m.labels),
            Fit::Mini(m) => m.labels.as_ref(),
        }
        .map(|v| v.clone().into_pyarray(py))
    }
    fn counts<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray1<f64>>> {
        match &self.0 {
            Fit::Lloyd(_) | Fit::Bisect(_) => None,
            Fit::Mini(m) => Some(m.counts().clone().into_pyarray(py)),
        }
    }
    fn diagnostics(&self) -> (Option<f64>, Option<usize>, Option<usize>) {
        match &self.0 {
            Fit::Lloyd(m) => (Some(m.inertia), Some(m.iterations), None),
            Fit::Bisect(m) => (Some(m.inertia), None, None),
            Fit::Mini(m) => (m.inertia, m.n_iter, Some(m.n_steps)),
        }
    }
}
