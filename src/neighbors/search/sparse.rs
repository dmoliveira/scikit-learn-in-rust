//! Exact search with at least one compressed operand. Do not expand a
//! sparse row to walk a dense tree, or form the pairwise distance matrix.
use super::{
    DistanceMetric, Graph, Index, Metric, NearestNeighbors, finish_neighbors, push_neighbor,
};
use crate::{
    Result, check,
    csr::{CsrMatrix, Features},
    metrics::pairwise::{euclidean_distance, minkowski_distance, squared_distance},
};
use rayon::prelude::*;

/// Owns the fitted CSR rows in training order. Implicit zeros and stored
/// zeros have the same distance, including when the query row is empty.
#[derive(Clone)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(deny_unknown_fields)
)]
pub struct SparseIndex {
    train: CsrMatrix,
    #[cfg_attr(feature = "serde", serde(deserialize_with = "settings"))]
    defaults: NearestNeighbors,
    metric: Metric,
}

#[cfg(feature = "serde")]
fn settings<'de, D: serde::Deserializer<'de>>(
    d: D,
) -> std::result::Result<NearestNeighbors, D::Error> {
    let defaults = <NearestNeighbors as serde::Deserialize>::deserialize(d)?;
    defaults.validate().map_err(serde::de::Error::custom)?;
    Ok(defaults)
}

impl NearestNeighbors {
    /// Retain compressed training rows for exact Euclidean search.
    pub fn fit_sparse(&self, x: &CsrMatrix) -> Result<SparseIndex> {
        self.fit_sparse_with_metric(x, DistanceMetric::Euclidean)
    }

    /// Use the same distances as [`Self::fit_with_metric`] on compressed rows.
    pub fn fit_sparse_with_metric(
        &self,
        x: &CsrMatrix,
        metric: DistanceMetric,
    ) -> Result<SparseIndex> {
        self.validate()?;
        Ok(SparseIndex {
            metric: Metric::resolve(metric)?,
            train: x.clone(),
            defaults: *self,
        })
    }
}

impl SparseIndex {
    pub fn n_samples_fit(&self) -> usize {
        self.train.shape().0
    }

    pub fn effective_metric(&self) -> DistanceMetric {
        self.metric.distance()
    }

    /// Omit the query to search training rows, excluding only their own IDs.
    pub fn kneighbors(&self, x: Option<Features<'_>>, k: Option<usize>) -> Result<Graph> {
        let k = self
            .defaults
            .count(k, self.n_samples_fit() - usize::from(x.is_none()))?;
        scan((&self.train).into(), self.metric, x, k, f64::INFINITY)
    }

    /// All neighbors at or inside the radius, sorted by distance and row ID.
    pub fn radius_neighbors(&self, x: Option<Features<'_>>, radius: Option<f64>) -> Result<Graph> {
        scan(
            (&self.train).into(),
            self.metric,
            x,
            self.n_samples_fit(),
            self.defaults.cutoff(radius)?,
        )
    }
}

impl Index {
    /// Query a dense fit directly with compressed rows.
    pub fn kneighbors_sparse(&self, x: &CsrMatrix, k: Option<usize>) -> Result<Graph> {
        let k = self.defaults.count(k, self.n_samples_fit())?;
        scan(
            (&self.train).into(),
            self.metric,
            Some(x.into()),
            k,
            f64::INFINITY,
        )
    }

    /// Closed-radius search from compressed queries to dense training rows.
    pub fn radius_neighbors_sparse(&self, x: &CsrMatrix, radius: Option<f64>) -> Result<Graph> {
        scan(
            (&self.train).into(),
            self.metric,
            Some(x.into()),
            self.n_samples_fit(),
            self.defaults.cutoff(radius)?,
        )
    }
}

fn scan(
    train: Features<'_>,
    metric: Metric,
    x: Option<Features<'_>>,
    k: usize,
    radius: f64,
) -> Result<Graph> {
    let (rows, width) = train.shape();
    let queries = x.unwrap_or(train);
    match queries {
        Features::Dense(q) => check(q, width)?,
        Features::Sparse(q) if q.shape().1 != width => {
            return Err("expected matching feature count");
        }
        Features::Sparse(_) => {}
    }
    (0..queries.shape().0)
        .into_par_iter()
        .map(|i| {
            let mut edges = Vec::new();
            let mut cutoff = radius;
            for j in 0..rows {
                if x.is_none() && i == j {
                    continue;
                }
                let d = match metric {
                    Metric::Euclidean => euclidean_distance(queries, i, train, j),
                    Metric::SquaredEuclidean => squared_distance(queries, i, train, j),
                    Metric::Manhattan => minkowski_distance(queries, i, train, j, 1.),
                };
                if !d.is_finite() {
                    return Err("distance overflow; rescale input features");
                }
                if d <= cutoff
                    && let Some(bound) = push_neighbor(&mut edges, (j, d), k)
                {
                    cutoff = bound;
                }
            }
            finish_neighbors(&mut edges, k);
            Ok(edges)
        })
        .collect()
}
