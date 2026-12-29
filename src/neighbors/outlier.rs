#[cfg(feature = "serde")]
use super::search::Metric;
use super::{Index, SparseIndex, search::ResponseIndex};
use crate::{
    Array1, Matrix, Result, Vector, check,
    csr::{CsrMatrix, Features},
    impute::Mean,
    preprocessing::quantile,
};

/// Local density ratio. The default cutoff is -1.5; a contamination
/// fraction replaces it with a training-score quantile.
/// A distance or final score outside the finite `f64` range is an error.
#[derive(Clone, Copy, Debug)]
pub struct LocalOutlierFactor {
    pub n_neighbors: usize,
    pub contamination: Option<f64>,
}

impl Default for LocalOutlierFactor {
    fn default() -> Self {
        Self {
            n_neighbors: 20,
            contamination: None,
        }
    }
}

#[derive(Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct FittedLocalOutlierFactor<I = Index> {
    index: I,
    #[cfg(feature = "serde")]
    #[serde(skip_serializing_if = "Metric::is_euclidean")]
    metric: Metric,
    distances: Vector,
    density: Vector,
    pub n_neighbors: usize,
    pub negative_outlier_factor: Vector,
    pub offset: f64,
}

#[cfg(feature = "serde")]
impl<'de, I: ResponseIndex + serde::Deserialize<'de>> serde::Deserialize<'de>
    for FittedLocalOutlierFactor<I>
{
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        #[derive(serde::Deserialize)]
        #[serde(rename = "FittedLocalOutlierFactor", deny_unknown_fields)]
        struct State<I> {
            index: I,
            #[serde(default)]
            metric: Metric,
            distances: Vector,
            density: Vector,
            n_neighbors: usize,
            negative_outlier_factor: Vector,
            offset: f64,
        }
        let State {
            index,
            metric,
            distances,
            density,
            n_neighbors,
            negative_outlier_factor,
            offset,
        } = State::<I>::deserialize(d)?;
        let n = index.rows();
        if index.metric() != metric
            || index.limits() != (n_neighbors, f64::INFINITY)
            || n_neighbors >= n
            || distances.len() != n
            || density.len() != n
            || negative_outlier_factor.len() != n
            || distances.iter().any(|&v| !v.is_finite() || v < 0.)
            || density.iter().any(|&v| !v.is_finite() || v <= 0.)
            || negative_outlier_factor
                .iter()
                .any(|&v| !v.is_finite() || v > 0.)
            || !offset.is_finite()
            || offset > 0.
        {
            return Err(serde::de::Error::custom("invalid local outlier statistics"));
        }
        Ok(Self {
            index,
            metric,
            distances,
            density,
            n_neighbors,
            negative_outlier_factor,
            offset,
        })
    }
}

fn reachability(edges: &[(usize, f64)], distances: &Vector) -> f64 {
    let values = edges.iter().map(|&(i, d)| d.max(distances[i]));
    let mut mean = values.clone().map(|d| d / edges.len() as f64).sum::<f64>();
    if !mean.is_finite() {
        // Even three rounded copies of MAX / 3 can sum to infinity.
        // Retry with the original distances and divide only once.
        let mut exact = Mean::EMPTY;
        for d in values {
            exact.observe(d);
        }
        mean = exact.finish(edges.len());
    }
    // Same small denominator correction as scikit-learn for duplicate rows.
    mean + 1e-10
}

fn score(edges: &[(usize, f64)], distances: &Vector, densities: &Vector) -> Result<f64> {
    let reach = reachability(edges, distances);
    let local = 1. / reach;
    let total = edges
        .iter()
        .map(|&(i, _)| densities[i] / local)
        .sum::<f64>();
    if total.is_finite() {
        return Ok(-total / edges.len() as f64);
    }
    // Both the sum and an individual ratio can exceed MAX while their
    // average still fits. Factor out the shared reachability before summing.
    let mut mean = Mean::EMPTY;
    for &(i, _) in edges {
        mean.observe(densities[i]);
    }
    let value = -mean.finish(edges.len()) * reach;
    if !value.is_finite() {
        return Err("local outlier score overflow; rescale input features");
    }
    Ok(value)
}

impl LocalOutlierFactor {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn with_n_neighbors(mut self, k: usize) -> Self {
        self.n_neighbors = k;
        self
    }
    pub fn with_contamination(mut self, q: f64) -> Self {
        self.contamination = Some(q);
        self
    }
    pub fn fit(&self, x: &Matrix) -> Result<FittedLocalOutlierFactor> {
        self.fit_owned(x.clone())
    }
    pub fn fit_predict(&self, x: &Matrix) -> Result<Array1<isize>> {
        Ok(self.fit(x)?.training_labels())
    }
    pub fn fit_owned(&self, x: Matrix) -> Result<FittedLocalOutlierFactor> {
        check(&x, x.ncols())?;
        let k = self.checked_count(x.nrows())?;
        self.fit_checked(Index::knn(x, k)?, k)
    }
    /// Fit from CSR rows, excluding each row from its own training neighborhood.
    pub fn fit_sparse(&self, x: &CsrMatrix) -> Result<FittedLocalOutlierFactor<SparseIndex>> {
        let k = self.checked_count(x.shape().0)?;
        self.fit_checked(SparseIndex::knn(x, k)?, k)
    }

    fn checked_count(&self, rows: usize) -> Result<usize> {
        if rows < 2 || self.contamination.is_some_and(|q| !(q > 0. && q <= 0.5)) {
            return Err("LOF needs at least two rows and contamination in (0, 0.5]");
        }
        Ok(self.n_neighbors.min(rows - 1))
    }

    /// Use a dense or CSR index's metric for reachability, density and novelty
    /// scores. Training excludes each row's own ID and caps k at `n - 1`.
    pub fn fit_index<I: ResponseIndex>(&self, index: I) -> Result<FittedLocalOutlierFactor<I>> {
        let k = self.checked_count(index.rows())?;
        self.fit_checked(index.for_k(k)?, k)
    }

    fn fit_checked<I: ResponseIndex>(
        &self,
        index: I,
        k: usize,
    ) -> Result<FittedLocalOutlierFactor<I>> {
        // Three passes trade repeated queries for O(n) retained statistics,
        // without storing all n*k edges or the pairwise distance matrix.
        let distances = Vector::from_vec(index.reduce(None, |edges| Ok(edges[k - 1].1))?);
        let densities =
            Vector::from_vec(index.reduce(None, |edges| Ok(1. / reachability(edges, &distances)))?);
        let scores =
            Vector::from_vec(index.reduce(None, |edges| score(edges, &distances, &densities))?);
        let offset = if let Some(q) = self.contamination {
            let mut sorted = scores.to_vec();
            sorted.sort_unstable_by(f64::total_cmp);
            quantile(&sorted, q)
        } else {
            -1.5
        };
        Ok(FittedLocalOutlierFactor {
            #[cfg(feature = "serde")]
            metric: index.metric(),
            index,
            distances,
            density: densities,
            n_neighbors: k,
            negative_outlier_factor: scores,
            offset,
        })
    }
}

impl<I> FittedLocalOutlierFactor<I> {
    pub fn index(&self) -> &I {
        &self.index
    }
    /// Training scores leave out each observation itself.
    pub fn training_labels(&self) -> Array1<isize> {
        self.negative_outlier_factor
            .mapv(|v| if v < self.offset { -1 } else { 1 })
    }
}

impl<I: ResponseIndex> FittedLocalOutlierFactor<I> {
    /// Novelty scoring treats each query as a new observation, even if its
    /// coordinates happen to occur in the training set.
    pub fn score_samples(&self, x: &Matrix) -> Result<Vector> {
        self.score_rows(x.into())
    }

    /// Score dense or compressed novelty queries against the stored training densities.
    pub fn score_rows(&self, x: Features<'_>) -> Result<Vector> {
        self.index
            .reduce(Some(x), |edges| {
                score(edges, &self.distances, &self.density)
            })
            .map(Vector::from_vec)
    }
    pub fn decision_function(&self, x: &Matrix) -> Result<Vector> {
        Ok(self.score_samples(x)? - self.offset)
    }
    pub fn predict(&self, x: &Matrix) -> Result<Array1<isize>> {
        Ok(self
            .decision_function(x)?
            .mapv_into_any(|v| if v < 0. { -1 } else { 1 }))
    }
}
