//! Exact search with at least one compressed operand. Do not expand a
//! sparse row to walk a dense tree, or form the pairwise distance matrix.
use super::{
    DistanceMetric, Edge, Graph, Index, Metric, NearestNeighbors, check_points, finish_neighbors,
    push_neighbor,
};
use crate::{
    Result,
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
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "std::ops::Not::not")
    )]
    by_radius: bool,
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
    if let Some(q) = x {
        check_query(q, train.shape().1)?;
    }
    let mut graph = vec![Vec::new(); x.unwrap_or(train).shape().0];
    fill(train, metric, x, (k, radius), &mut graph, |edges, row| {
        row[0] = std::mem::take(edges);
        Ok(())
    })?;
    Ok(graph)
}

fn check_query(q: Features<'_>, width: usize) -> Result<()> {
    match q {
        Features::Dense(q) => check_points(q, width),
        Features::Sparse(q) if q.shape().1 != width => Err("expected matching feature count"),
        Features::Sparse(_) => Ok(()),
    }
}

// A response consumes each neighborhood before the next row. Only graph
// callers need to keep all edges, particularly for large closed balls.
fn fill<T: Send>(
    train: Features<'_>,
    metric: Metric,
    x: Option<Features<'_>>,
    (k, radius): (usize, f64),
    out: &mut [T],
    write: impl Fn(&mut Vec<Edge>, &mut [T]) -> Result<()> + Sync,
) -> Result<()> {
    let (rows, _) = train.shape();
    let queries = x.unwrap_or(train);
    out.par_chunks_exact_mut(out.len() / queries.shape().0)
        .enumerate()
        .try_for_each_init(Vec::new, |edges, (i, row)| {
            edges.clear();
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
                    && let Some(bound) = push_neighbor(edges, (j, d), k)
                {
                    cutoff = bound;
                }
            }
            finish_neighbors(edges, k);
            write(edges, row)
        })
}

// Shared reduction interface for supervised models and LOF. The concrete
// index stays visible to callers, and dense checkpoints keep their layout.
pub trait ResponseIndex: Sync {
    fn rows(&self) -> usize;
    fn columns(&self) -> usize;
    fn limits(&self) -> (usize, f64);
    fn set_limits(&mut self, settings: NearestNeighbors, by_radius: bool);
    // A checkpoint must associate the response table with the same metric
    // as its index. Missing response metrics in old records mean Euclidean.
    #[cfg(feature = "serde")]
    fn metric(&self) -> Metric;

    fn for_k(mut self, k: usize) -> Result<Self>
    where
        Self: Sized,
    {
        let settings = NearestNeighbors::new().with_n_neighbors(k);
        settings.count(None, self.rows())?;
        self.set_limits(settings, false);
        Ok(self)
    }

    fn for_radius(mut self, radius: f64) -> Result<Self>
    where
        Self: Sized,
    {
        let settings = NearestNeighbors::new().with_radius(radius);
        settings.validate()?;
        self.set_limits(settings, true);
        Ok(self)
    }

    // Callers validate the query and allocate one output slice per query row.
    fn responses<T: Send>(
        &self,
        x: Option<Features<'_>>,
        out: &mut [T],
        write: impl Fn(&[Edge], &mut [T]) -> Result<()> + Sync,
    ) -> Result<()>;

    fn check_query(&self, x: Features<'_>) -> Result<()> {
        check_query(x, self.columns())
    }

    fn reduce<T: Send + Default>(
        &self,
        x: Option<Features<'_>>,
        f: impl Fn(&[Edge]) -> Result<T> + Sync,
    ) -> Result<Vec<T>> {
        if let Some(q) = x {
            self.check_query(q)?;
        }
        let mut out = Vec::new();
        out.resize_with(x.map_or_else(|| self.rows(), |q| q.shape().0), T::default);
        self.responses(x, &mut out, |edges, row| {
            row[0] = f(edges)?;
            Ok(())
        })?;
        Ok(out)
    }
}

impl ResponseIndex for Index {
    fn rows(&self) -> usize {
        self.n_samples_fit()
    }
    fn columns(&self) -> usize {
        self.train.ncols()
    }
    fn limits(&self) -> (usize, f64) {
        self.limits()
    }
    fn set_limits(&mut self, settings: NearestNeighbors, by_radius: bool) {
        self.defaults = settings;
        self.by_radius = by_radius;
    }
    #[cfg(feature = "serde")]
    fn metric(&self) -> Metric {
        self.metric
    }
    fn responses<T: Send>(
        &self,
        x: Option<Features<'_>>,
        out: &mut [T],
        write: impl Fn(&[Edge], &mut [T]) -> Result<()> + Sync,
    ) -> Result<()> {
        let q = match x {
            Some(Features::Sparse(_)) => {
                return fill(
                    (&self.train).into(),
                    self.metric,
                    x,
                    self.limits(),
                    out,
                    |edges, row| write(edges, row),
                );
            }
            Some(Features::Dense(q)) => Some(q),
            None => None,
        };
        self.fill(q, self.limits(), out, write)
    }
}

impl ResponseIndex for SparseIndex {
    fn rows(&self) -> usize {
        self.n_samples_fit()
    }
    fn columns(&self) -> usize {
        self.train.shape().1
    }
    fn limits(&self) -> (usize, f64) {
        if self.by_radius {
            (self.rows(), self.defaults.radius)
        } else {
            (self.defaults.n_neighbors, f64::INFINITY)
        }
    }
    fn set_limits(&mut self, settings: NearestNeighbors, by_radius: bool) {
        self.defaults = settings;
        self.by_radius = by_radius;
    }
    #[cfg(feature = "serde")]
    fn metric(&self) -> Metric {
        self.metric
    }
    fn responses<T: Send>(
        &self,
        x: Option<Features<'_>>,
        out: &mut [T],
        write: impl Fn(&[Edge], &mut [T]) -> Result<()> + Sync,
    ) -> Result<()> {
        fill(
            (&self.train).into(),
            self.metric,
            x,
            self.limits(),
            out,
            |edges, row| write(edges, row),
        )
    }
}
