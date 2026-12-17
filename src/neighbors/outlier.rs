use super::Index;
use crate::{Array1, Matrix, Result, Vector, check, preprocessing::quantile};

/// Local density ratio. The default cutoff is -1.5; a contamination
/// fraction replaces it with a training-score quantile.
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
pub struct FittedLocalOutlierFactor {
    index: Index,
    distances: Vector,
    density: Vector,
    pub n_neighbors: usize,
    pub negative_outlier_factor: Vector,
    pub offset: f64,
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for FittedLocalOutlierFactor {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        #[derive(serde::Deserialize)]
        #[serde(rename = "FittedLocalOutlierFactor", deny_unknown_fields)]
        struct State {
            #[serde(deserialize_with = "Index::read_euclidean")]
            index: Index,
            distances: Vector,
            density: Vector,
            n_neighbors: usize,
            negative_outlier_factor: Vector,
            offset: f64,
        }
        let State {
            index,
            distances,
            density,
            n_neighbors,
            negative_outlier_factor,
            offset,
        } = State::deserialize(d)?;
        let n = index.n_samples_fit();
        if index.limits() != (n_neighbors, f64::INFINITY)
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
            distances,
            density,
            n_neighbors,
            negative_outlier_factor,
            offset,
        })
    }
}

fn mean_reachability(edges: &[(usize, f64)], distances: &Vector) -> f64 {
    let reach = edges.iter().map(|&(i, d)| d.max(distances[i]));
    let mut mean = reach.clone().map(|d| d / edges.len() as f64).sum::<f64>();
    if !mean.is_finite() {
        // Even MAX / 3 added three times can overflow. Reachability is
        // nonnegative, so the difference in an online mean always fits.
        mean = reach
            .enumerate()
            .fold(0., |avg, (i, d)| avg + (d - avg) / (i + 1) as f64);
    }
    // Same small denominator correction as scikit-learn for duplicate rows.
    mean + 1e-10
}

fn score(edges: &[(usize, f64)], distances: &Vector, densities: &Vector) -> Result<f64> {
    let reach = mean_reachability(edges, distances);
    let local = reach.recip();
    let neighbors = edges.iter().map(|&(i, _)| densities[i]);
    let n = edges.len() as f64;
    let total = neighbors.clone().map(|d| d / local).sum::<f64>();
    if total.is_finite() {
        return Ok(-total / n);
    }
    // Individual ratios may overflow before averaging. Fitted densities
    // are bounded by 1e10, so average those before applying the common scale.
    let ratio = (neighbors.sum::<f64>() / n) * reach;
    if !ratio.is_finite() {
        return Err("local outlier score overflow; rescale input features");
    }
    Ok(-ratio)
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
        if x.nrows() < 2 || self.contamination.is_some_and(|q| !(q > 0. && q <= 0.5)) {
            return Err("LOF needs at least two rows and contamination in (0, 0.5]");
        }
        let k = self.n_neighbors.min(x.nrows() - 1);
        let index = Index::knn(x, k)?;
        // Three passes trade repeated queries for O(n) retained statistics,
        // without storing all n*k edges or the pairwise distance matrix.
        let distances = Vector::from_vec(index.leave_one_out(|edges| edges[k - 1].1)?);
        let densities = Vector::from_vec(
            index.leave_one_out(|edges| mean_reachability(edges, &distances).recip())?,
        );
        let scores = Vector::from_vec(index.map(None, index.limits(), |edges| {
            score(edges, &distances, &densities)
        })?);
        let offset = if let Some(q) = self.contamination {
            let mut sorted = scores.to_vec();
            sorted.sort_unstable_by(f64::total_cmp);
            quantile(&sorted, q)
        } else {
            -1.5
        };
        Ok(FittedLocalOutlierFactor {
            index,
            distances,
            density: densities,
            n_neighbors: k,
            negative_outlier_factor: scores,
            offset,
        })
    }
}

impl FittedLocalOutlierFactor {
    pub fn index(&self) -> &Index {
        &self.index
    }
    /// Training scores leave out each observation itself.
    pub fn training_labels(&self) -> Array1<isize> {
        self.negative_outlier_factor
            .mapv(|v| if v < self.offset { -1 } else { 1 })
    }
    /// Novelty scoring treats each query as a new observation, even if its
    /// coordinates happen to occur in the training set.
    pub fn score_samples(&self, x: &Matrix) -> Result<Vector> {
        self.index
            .map(Some(x), self.index.limits(), |edges| {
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
