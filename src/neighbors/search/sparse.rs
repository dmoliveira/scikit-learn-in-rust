//! Exact search with at least one compressed operand. Do not expand a
//! sparse row to walk a dense tree, or form the pairwise distance matrix.
use super::{
    DistanceMetric, Edge, Graph, Index, Metric, NearestNeighbors, finish_neighbors, push_neighbor,
};
use crate::{
    Result, check,
    csr::{CsrMatrix, Features},
    metrics::pairwise::{euclidean_distance, minkowski_distance},
};
use rayon::prelude::*;

/// Owns the fitted CSR rows in training order. Implicit zeros and stored
/// zeros have the same distance, including when the query row is empty.
#[derive(Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct SparseIndex {
    train: CsrMatrix,
    defaults: NearestNeighbors,
    metric: Metric,
    // Earlier sparse search records have no mode and use k by default.
    #[cfg_attr(feature = "serde", serde(skip_serializing_if = "std::ops::Not::not"))]
    by_radius: bool,
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for SparseIndex {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        use serde::de::Error;
        #[derive(serde::Deserialize)]
        #[serde(rename = "SparseIndex", deny_unknown_fields)]
        struct State {
            train: CsrMatrix,
            defaults: NearestNeighbors,
            metric: Metric,
            #[serde(default)]
            by_radius: bool,
        }
        let state = State::deserialize(d)?;
        state.defaults.validate().map_err(D::Error::custom)?;
        if state.by_radius && !state.metric.is_euclidean() {
            return Err(D::Error::custom(
                "radius transformers require Euclidean distance",
            ));
        }
        Ok(Self {
            train: state.train,
            defaults: state.defaults,
            metric: state.metric,
            by_radius: state.by_radius,
        })
    }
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
            by_radius: false,
        })
    }
}

impl SparseIndex {
    pub(in crate::neighbors) fn knn(x: &CsrMatrix, k: usize) -> Result<Self> {
        let rule = NearestNeighbors::new().with_n_neighbors(k);
        rule.count(None, x.shape().0)?;
        rule.fit_sparse(x)
    }

    pub(in crate::neighbors) fn radius(x: &CsrMatrix, radius: f64) -> Result<Self> {
        let mut index = NearestNeighbors::new().with_radius(radius).fit_sparse(x)?;
        index.by_radius = true;
        Ok(index)
    }

    pub fn n_samples_fit(&self) -> usize {
        self.train.shape().0
    }

    pub fn effective_metric(&self) -> DistanceMetric {
        self.metric.distance()
    }

    /// Apply the fitted k or radius rule to explicit dense or sparse queries.
    pub fn transform(&self, x: Features<'_>) -> Result<Graph> {
        if self.by_radius {
            self.radius_neighbors(Some(x), None)
        } else {
            self.kneighbors(Some(x), None)
        }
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
    /// Apply the fitted k or radius rule without expanding sparse queries.
    pub fn transform_sparse(&self, x: &CsrMatrix) -> Result<Graph> {
        if self.by_radius {
            self.radius_neighbors_sparse(x, None)
        } else {
            self.kneighbors_sparse(x, None)
        }
    }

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
    let queries = x.unwrap_or(train);
    check_queries(queries, train.shape().1)?;
    (0..queries.shape().0)
        .into_par_iter()
        .map(|i| {
            let mut edges = Vec::new();
            scan_row(train, metric, x, i, (k, radius), &mut edges)?;
            Ok(edges)
        })
        .collect()
}

fn check_queries(queries: Features<'_>, width: usize) -> Result<()> {
    match queries {
        Features::Dense(q) => check(q, width),
        Features::Sparse(q) if q.shape().1 != width => Err("expected matching feature count"),
        Features::Sparse(_) => Ok(()),
    }
}

fn scan_row(
    train: Features<'_>,
    metric: Metric,
    x: Option<Features<'_>>,
    i: usize,
    (k, mut cutoff): (usize, f64),
    edges: &mut Vec<Edge>,
) -> Result<()> {
    let queries = x.unwrap_or(train);
    edges.clear();
    for j in 0..train.shape().0 {
        if x.is_none() && i == j {
            continue;
        }
        let d = match metric {
            Metric::Euclidean => euclidean_distance(queries, i, train, j),
            Metric::Manhattan => minkowski_distance(queries, i, train, j, 1.),
        };
        if !d.is_finite() {
            return Err("distance overflow; rescale input features");
        }
        if d <= cutoff
            && let Some(bound) = push_neighbor(edges, (j, d), k)
        {
            cutoff = bound;
        }
    }
    finish_neighbors(edges, k);
    Ok(())
}

// Shared by the two fitted storage types. Dense pairs retain the accelerated
// kernels. A mixed or sparse pair reduces each row before reusing its buffer,
// so a large radius never requires a graph of all query/training pairs.
pub trait RowIndex: Sync {
    fn training(&self) -> Features<'_>;
    fn limits(&self) -> (usize, f64);
    fn dense_index(&self) -> Option<&Index>;
    #[cfg(feature = "serde")]
    fn is_euclidean(&self) -> bool;

    fn check_queries(&self, x: Features<'_>) -> Result<()> {
        check_queries(x, self.training().shape().1)
    }

    fn fill_rows<T: Send>(
        &self,
        x: Option<Features<'_>>,
        out: &mut [T],
        write: impl Fn(&[Edge], &mut [T]) -> Result<()> + Sync,
    ) -> Result<()> {
        let limits = self.limits();
        let train = self.training();
        let queries = x.unwrap_or(train);
        if let (Some(index), Features::Dense(q)) = (self.dense_index(), queries) {
            // Keep None for training queries, so only their own ID is excluded.
            return index.fill(x.map(|_| q), limits, out, write);
        }
        out.par_chunks_exact_mut(out.len() / queries.shape().0)
            .enumerate()
            .try_for_each_init(Vec::new, |edges, (i, dst)| {
                scan_row(train, Metric::Euclidean, x, i, limits, edges)?;
                write(edges, dst)
            })
    }

    fn map_rows<T: Default + Send>(
        &self,
        x: Option<Features<'_>>,
        predict: impl Fn(&[Edge]) -> Result<T> + Sync,
    ) -> Result<Vec<T>> {
        if let Some(q) = x {
            self.check_queries(q)?;
        }
        let mut out = Vec::new();
        out.resize_with(x.unwrap_or_else(|| self.training()).shape().0, T::default);
        self.fill_rows(x, &mut out, |edges, dst| {
            dst[0] = predict(edges)?;
            Ok(())
        })?;
        Ok(out)
    }
}

impl RowIndex for Index {
    fn training(&self) -> Features<'_> {
        (&self.train).into()
    }
    fn limits(&self) -> (usize, f64) {
        Index::limits(self)
    }
    fn dense_index(&self) -> Option<&Index> {
        Some(self)
    }
    #[cfg(feature = "serde")]
    fn is_euclidean(&self) -> bool {
        self.metric.is_euclidean()
    }
}

impl RowIndex for SparseIndex {
    fn training(&self) -> Features<'_> {
        (&self.train).into()
    }
    fn limits(&self) -> (usize, f64) {
        self.defaults.limits(self.by_radius, self.n_samples_fit())
    }
    fn dense_index(&self) -> Option<&Index> {
        None
    }
    #[cfg(feature = "serde")]
    fn is_euclidean(&self) -> bool {
        self.metric.is_euclidean()
    }
}
