//! Exact neighbor search, Gaussian kernel density and supervised distance learning.
use crate::{
    Axis, Labels, Matrix, Result, Vector, check,
    csr::{CsrMatrix, Features},
    distance2,
    impute::Mean,
};
use rayon::prelude::*;
use std::collections::BTreeMap;

mod centroid;
mod exact;
mod outlier;
mod search;
pub use crate::cluster::DistanceMetric;
pub(crate) use exact::neighbor_mean;
pub use exact::{
    FittedKNeighborsClassifier, FittedKNeighborsRegressor, FittedRadiusNeighborsClassifier,
    FittedRadiusNeighborsRegressor, KNeighborsClassifier, KNeighborsRegressor,
    MultiNeighborClassifier, MultiNeighborRegressor, RadiusNeighborsClassifier,
    RadiusNeighborsRegressor, Weights,
};
pub use outlier::{FittedLocalOutlierFactor, LocalOutlierFactor};
pub use search::{Index, NearestNeighbors, SearchAlgorithm, SparseIndex};
#[cfg(feature = "serde")]
use search::{Metric, ResponseIndex};
pub(crate) use search::{finish_neighbors, push_neighbor};

/// The optional backend retains its KD-tree, ball-tree and generic estimators.
#[cfg(feature = "full")]
pub use ferrolearn_neighbors::{self as backend, balltree, kdtree};

/// Classify by Euclidean distance to class means or Manhattan distance to
/// coordinate-wise class medians, with uniform priors.
/// Dense and CSR fits keep the same dense class-by-feature table. Storage
/// after fitting is independent of the number of training rows.
#[derive(Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct NearestCentroid {
    labels: Vec<usize>,
    index: Index,
    #[cfg(feature = "serde")]
    #[serde(skip_serializing_if = "Metric::is_euclidean")]
    metric: Metric,
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for NearestCentroid {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        #[derive(serde::Deserialize)]
        #[serde(rename = "NearestCentroid", deny_unknown_fields)]
        struct State {
            labels: Vec<usize>,
            index: Index,
            #[serde(default)]
            metric: Metric,
        }
        let State {
            labels,
            index,
            metric,
        } = State::deserialize(d)?;
        if labels.len() < 2
            || labels.len() != index.n_samples_fit()
            || !labels.is_sorted_by(|a, b| a < b)
            || index.limits() != (1, f64::INFINITY)
            || index.metric() != metric
            || metric == Metric::SquaredEuclidean
        {
            return Err(serde::de::Error::custom("invalid class centroid state"));
        }
        Ok(Self {
            labels,
            index,
            metric,
        })
    }
}

impl NearestCentroid {
    /// Use Euclidean distance to the class means.
    pub fn fit(x: &Matrix, y: &Labels) -> Result<Self> {
        Self::fit_with_metric(x, y, DistanceMetric::Euclidean)
    }

    /// Count each omitted coordinate as zero, including entire empty rows.
    pub fn fit_sparse(x: &CsrMatrix, y: &Labels) -> Result<Self> {
        Self::fit_with_metric(x, y, DistanceMetric::Euclidean)
    }

    /// Fit dense or CSR rows. Euclidean distance uses class means.
    /// Manhattan distance uses the median in each class and feature,
    /// including implicit zeros. An even count uses the midpoint of the two
    /// middle values.
    /// Equivalent Minkowski powers 2 and 1 select the same two rules.
    ///
    /// ```
    /// use sklearn_rust::{array, neighbors::{DistanceMetric, NearestCentroid}};
    /// let x = array![[0.], [0.], [9.], [5.], [6.], [7.]];
    /// let y = array![3, 3, 3, 7, 7, 7];
    /// let medians = NearestCentroid::fit_with_metric(&x, &y, DistanceMetric::Manhattan)?;
    /// assert_eq!(medians.centroids(), &array![[0.], [6.]]);
    /// assert_eq!(medians.predict(&array![[4.]])?, array![7]);
    /// assert_eq!(NearestCentroid::fit(&x, &y)?.predict(&array![[4.]])?, array![3]);
    /// # Ok::<(), sklearn_rust::Error>(())
    /// ```
    pub fn fit_with_metric<'a>(
        x: impl Into<Features<'a>>,
        y: &Labels,
        metric: DistanceMetric,
    ) -> Result<Self> {
        let medians = match metric {
            DistanceMetric::Euclidean | DistanceMetric::Minkowski(2.) => false,
            DistanceMetric::Manhattan | DistanceMetric::Minkowski(1.) => true,
            _ => return Err("class centers require Euclidean or Manhattan distance"),
        };
        let x = x.into();
        x.validate(|_| true)?;
        let (n, width) = x.shape();
        if n != y.len() {
            return Err("expected one label per sample");
        }
        let mut groups = BTreeMap::<usize, Vec<usize>>::new();
        for (i, &label) in y.iter().enumerate() {
            groups.entry(label).or_default().push(i);
        }
        if groups.len() < 2 {
            return Err("nearest centroid needs at least two classes; got one class");
        }

        // A CSR width need not fit even one dense row. Check the output
        // size before allocating workspace for the first class.
        let too_wide = "too many features for the dense class centroids";
        let cells = groups.len().checked_mul(width).ok_or(too_wide)?;
        let mut values = Vec::new();
        values.try_reserve_exact(cells).map_err(|_| too_wide)?;
        let mut means = Vec::new();
        if !medians {
            means.try_reserve_exact(width).map_err(|_| too_wide)?;
            means.resize(width, Mean::EMPTY);
        }
        let mut labels = Vec::with_capacity(groups.len());
        for (label, rows) in groups {
            labels.push(label);
            if medians {
                centroid::medians(x, &rows, &mut values)?;
                continue;
            }
            let count = rows.len();
            for i in rows {
                x.visit(i, |j, value| means[j].observe(value));
            }
            for mean in &mut means {
                values.push(mean.finish(count));
                *mean = Mean::EMPTY;
            }
        }
        let centers = Matrix::from_shape_vec((labels.len(), width), values).unwrap();
        let index = NearestNeighbors::new()
            .with_n_neighbors(1)
            .fit_owned_with_metric(centers, metric)?;
        Ok(Self {
            labels,
            #[cfg(feature = "serde")]
            metric: index.metric(),
            index,
        })
    }

    pub fn classes(&self) -> &[usize] {
        &self.labels
    }
    pub fn centroids(&self) -> &Matrix {
        &self.index.train
    }
    /// The fitted rule, canonicalized to Euclidean or Manhattan.
    pub fn effective_metric(&self) -> DistanceMetric {
        self.index.effective_metric()
    }

    /// A tie goes to the smallest class ID.
    pub fn predict(&self, x: &Matrix) -> Result<Labels> {
        self.index
            .map_neighbors(x, |edges| self.labels[edges[0].0])
            .map(Labels::from_vec)
    }

    /// Compare compressed queries directly with the fitted class centers.
    pub fn predict_sparse(&self, x: &CsrMatrix) -> Result<Labels> {
        if self.effective_metric() == DistanceMetric::Euclidean
            && let Some(labels) = centroid::predict(self.centroids(), &self.labels, x)
        {
            return Ok(labels);
        }
        let nearest = self.index.kneighbors_sparse(x, None)?;
        Ok(Labels::from_iter(
            nearest.iter().map(|edges| self.labels[edges[0].0]),
        ))
    }
}

/// Sparse distance graph, one list of (training index, distance) per query.
pub type Graph = Vec<Vec<(usize, f64)>>;

pub struct KNeighborsTransformer(pub usize);
pub struct RadiusNeighborsTransformer(pub f64);

impl KNeighborsTransformer {
    pub fn fit(&self, x: &Matrix) -> Result<Index> {
        check(x, x.ncols())?;
        Index::knn(x.clone(), self.0)
    }
}

impl RadiusNeighborsTransformer {
    pub fn fit(&self, x: &Matrix) -> Result<Index> {
        check(x, x.ncols())?;
        Index::radius(x.clone(), self.0)
    }
}

#[derive(Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct KernelDensity {
    train: Matrix,
    bandwidth: f64,
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for KernelDensity {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        #[derive(serde::Deserialize)]
        #[serde(rename = "KernelDensity", deny_unknown_fields)]
        struct State {
            train: Matrix,
            bandwidth: f64,
        }
        let State { train, bandwidth } = State::deserialize(d)?;
        Self::fit_owned(train, bandwidth).map_err(serde::de::Error::custom)
    }
}

impl KernelDensity {
    pub fn fit(x: &Matrix, bandwidth: f64) -> Result<Self> {
        Self::fit_owned(x.clone(), bandwidth)
    }

    pub fn fit_owned(x: Matrix, bandwidth: f64) -> Result<Self> {
        check(&x, x.ncols())?;
        if !bandwidth.is_finite() || bandwidth <= 0. {
            return Err("invalid bandwidth");
        }
        Ok(Self {
            train: x,
            bandwidth,
        })
    }

    /// Gaussian log density using a running log-sum-exp accumulator.
    pub fn score_samples(&self, x: &Matrix) -> Result<Vector> {
        check(x, self.train.ncols())?;
        let log_norm = (self.train.nrows() as f64).ln()
            + x.ncols() as f64 * (self.bandwidth.ln() + 0.5 * std::f64::consts::TAU.ln());
        let values: Vec<_> = x
            .axis_iter(Axis(0))
            .into_par_iter()
            .map(|query| {
                let mut max = f64::NEG_INFINITY;
                let mut sum = 0.;
                for row in self.train.rows() {
                    let log = gaussian_exponent(query, row, self.bandwidth);
                    if log > max {
                        sum = sum * (max - log).exp() + 1.;
                        max = log;
                    } else if log.is_finite() {
                        sum += (log - max).exp();
                    }
                }
                max + sum.ln() - log_norm
            })
            .collect();
        Ok(Vector::from_vec(values))
    }
}

fn gaussian_exponent(
    query: ndarray::ArrayView1<'_, f64>,
    row: ndarray::ArrayView1<'_, f64>,
    bandwidth: f64,
) -> f64 {
    let squared = distance2(query, row);
    if squared.is_normal() {
        return -0.5 * squared / bandwidth / bandwidth;
    }
    // Squaring can overflow or erase a gap of exactly one bandwidth.
    // Divide the difference first, scaling the endpoints separately only
    // when subtraction itself overflows. Halve before the final product.
    query
        .iter()
        .zip(row)
        .map(|(&a, &b)| {
            let gap = a - b;
            let z = if gap.is_finite() {
                gap / bandwidth
            } else {
                a / bandwidth - b / bandwidth
            };
            -0.5 * z * z
        })
        .sum()
}

/// Learn a linear embedding maximizing leave-one-out stochastic neighbor accuracy.
/// For n rows projected onto r axes, evaluating the pairwise probabilities
/// takes O(n²r) work but only O(nr) additional space.
pub struct NeighborhoodComponentsAnalysis {
    pub n_components: usize,
    pub max_iter: usize,
}

#[derive(Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct Projection {
    pub components: Matrix,
    pub n_iter: usize,
    /// Sum of probabilities of a correct stochastic leave-one-out prediction.
    pub objective: f64,
    pub gradient_norm: f64,
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for Projection {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        #[derive(serde::Deserialize)]
        #[serde(rename = "Projection", deny_unknown_fields)]
        struct State {
            components: Matrix,
            n_iter: usize,
            objective: f64,
            gradient_norm: f64,
        }
        let State {
            components,
            n_iter,
            objective,
            gradient_norm,
        } = State::deserialize(d)?;
        if components.is_empty()
            || components.nrows() > components.ncols()
            || components.iter().any(|v| !v.is_finite())
            || !objective.is_finite()
            || objective < 0.
            || !gradient_norm.is_finite()
            || gradient_norm < 0.
        {
            return Err(serde::de::Error::custom("invalid neighborhood projection"));
        }
        Ok(Self {
            components,
            n_iter,
            objective,
            gradient_norm,
        })
    }
}

impl Projection {
    pub fn transform(&self, x: &Matrix) -> Result<Matrix> {
        check(x, self.components.ncols())?;
        Ok(x.dot(&self.components.t()))
    }
}

// Keep just the shift, normalizer and hit probability for each row. Recompute
// both directed probabilities when forming each row of the embedding gradient.
fn objective(x: &Matrix, y: &Labels, params: &[f64], gradient: &mut [f64]) -> f64 {
    let shape = (params.len() / x.ncols(), x.ncols());
    let a = ndarray::ArrayView2::from_shape(shape, params).unwrap();
    let z = x.dot(&a.t());
    let stats: Vec<_> = z
        .axis_iter(Axis(0))
        .into_par_iter()
        .with_min_len(32)
        .enumerate()
        .map(|(i, zi)| {
            let (mut min, mut sum, mut hits) = (f64::INFINITY, 0., 0.);
            for (j, zj) in z.rows().into_iter().enumerate() {
                if i == j {
                    continue;
                }
                let d = distance2(zi, zj);
                if d < min {
                    let scale = (d - min).exp();
                    sum *= scale;
                    hits *= scale;
                    min = d;
                }
                let weight = (min - d).exp();
                sum += weight;
                if y[i] == y[j] {
                    hits += weight;
                }
            }
            (min, 1. / sum, hits / sum)
        })
        .collect();
    let mut dz = Matrix::zeros(z.dim());
    dz.axis_iter_mut(Axis(0))
        .into_par_iter()
        .with_min_len(32)
        .enumerate()
        .for_each(|(i, mut row)| {
            let zi = z.row(i);
            for (j, zj) in z.rows().into_iter().enumerate() {
                if i == j {
                    continue;
                }
                let d = distance2(zi, zj);
                let same = f64::from(y[i] == y[j]);
                let contribution =
                    |(min, inv, hit): (f64, f64, f64)| (min - d).exp() * inv * (same - hit);
                let factor = 2. * (contribution(stats[i]) + contribution(stats[j]));
                for ((g, &a), &b) in row.iter_mut().zip(zi).zip(zj) {
                    *g += factor * (a - b);
                }
            }
        });
    let da = dz.t().dot(x);
    for (g, &v) in gradient.iter_mut().zip(&da) {
        *g = v;
    }
    -stats.iter().map(|s| s.2).sum::<f64>()
}

impl NeighborhoodComponentsAnalysis {
    pub fn fit(&self, x: &Matrix, y: &Labels) -> Result<Projection> {
        if self.n_components > x.ncols() {
            return Err("too many components");
        }
        let a = Matrix::from_shape_fn((self.n_components, x.ncols()), |(i, j)| f64::from(i == j));
        self.fit_initialized(x, y, &a, 1e-5)
    }
    pub fn fit_initialized(
        &self,
        x: &Matrix,
        y: &Labels,
        init: &Matrix,
        tol: f64,
    ) -> Result<Projection> {
        check(x, x.ncols())?;
        check(init, x.ncols())?;
        if x.nrows() < 2
            || x.nrows() != y.len()
            || self.n_components != init.nrows()
            || self.n_components > x.ncols()
            || self.max_iter == 0
            || !tol.is_finite()
            || tol < 0.
        {
            return Err("invalid NCA dimensions or optimizer settings");
        }
        let fit = crate::lbfgs::minimize(
            init.iter().copied().collect(),
            self.max_iter,
            tol,
            |params, gradient| objective(x, y, params, gradient),
        )?;
        Ok(Projection {
            components: Matrix::from_shape_vec(init.dim(), fit.params).unwrap(),
            n_iter: fit.iterations,
            gradient_norm: fit.gradient_norm,
            objective: -fit.loss,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::array;

    #[test]
    fn symmetric_gradient_matches_central_differences() {
        let x = array![
            [1., 0., 0.5],
            [0., 1., 2.],
            [0.1, 0.4, -1.],
            [1., 1., 0.],
            [0.3, 0.2, 0.]
        ];
        let y = array![1, 2, 1, 2, 2];
        let mut a = [0.4, 0.2, -0.3, 0.7, -1., 0.5];
        let mut g = [0.; 6];
        objective(&x, &y, &a, &mut g);
        for i in 0..a.len() {
            let old = a[i];
            a[i] = old + 1e-6;
            let high = objective(&x, &y, &a, &mut [0.; 6]);
            a[i] = old - 1e-6;
            let low = objective(&x, &y, &a, &mut [0.; 6]);
            a[i] = old;
            assert!(((high - low) / 2e-6 - g[i]).abs() < 1e-8);
        }
    }
}
