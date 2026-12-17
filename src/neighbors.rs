//! Exact neighbor search, Gaussian kernel density and supervised distance learning.
use crate::{
    Axis, Labels, Matrix, Result, Vector, check,
    csr::{CsrMatrix, Features},
    distance2,
    impute::Mean,
    reduction::roundoff,
};
use ndarray::ArrayView1;
use rayon::prelude::*;
use std::borrow::Cow;
use std::collections::BTreeMap;

mod centroid;
mod exact;
mod outlier;
mod search;
pub use crate::cluster::DistanceMetric;
pub(crate) use exact::weighted;
pub use exact::{
    FittedKNeighborsClassifier, FittedKNeighborsRegressor, FittedRadiusNeighborsClassifier,
    FittedRadiusNeighborsRegressor, KNeighborsClassifier, KNeighborsRegressor,
    RadiusNeighborsClassifier, RadiusNeighborsRegressor, Weights,
};
pub use outlier::{FittedLocalOutlierFactor, LocalOutlierFactor};
pub use search::{Index, NearestNeighbors, SparseIndex};
pub(crate) use search::{finish_neighbors, push_neighbor};

/// The optional backend retains its KD-tree, ball-tree and generic estimators.
#[cfg(feature = "full")]
pub use ferrolearn_neighbors::{self as backend, balltree, kdtree};

/// Classify by Euclidean distance to the class means, with uniform priors.
/// Dense and CSR fits keep the same dense class-by-feature table. Storage
/// after fitting is independent of the number of training rows.
#[derive(Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct NearestCentroid {
    labels: Vec<usize>,
    index: Index,
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for NearestCentroid {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        #[derive(serde::Deserialize)]
        #[serde(rename = "NearestCentroid", deny_unknown_fields)]
        struct State {
            labels: Vec<usize>,
            #[serde(deserialize_with = "Index::read_euclidean")]
            index: Index,
        }
        let State { labels, index } = State::deserialize(d)?;
        if labels.len() < 2
            || labels.len() != index.n_samples_fit()
            || !labels.is_sorted_by(|a, b| a < b)
            || index.limits() != (1, f64::INFINITY)
        {
            return Err(serde::de::Error::custom("invalid class centroid state"));
        }
        Ok(Self { labels, index })
    }
}

impl NearestCentroid {
    pub fn fit(x: &Matrix, y: &Labels) -> Result<Self> {
        Self::fit_rows(x.into(), y)
    }

    /// Count each omitted coordinate as zero, including entire empty rows.
    pub fn fit_sparse(x: &CsrMatrix, y: &Labels) -> Result<Self> {
        Self::fit_rows(x.into(), y)
    }

    fn fit_rows(x: Features<'_>, y: &Labels) -> Result<Self> {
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

        // A CSR width need not fit even one dense row. Allocate the output
        // and just one row of compensated accumulators, reused by class.
        let too_wide = "too many features for the dense class centroids";
        let cells = groups.len().checked_mul(width).ok_or(too_wide)?;
        let mut values = Vec::new();
        values.try_reserve_exact(cells).map_err(|_| too_wide)?;
        let mut means = Vec::new();
        means.try_reserve_exact(width).map_err(|_| too_wide)?;
        means.resize(width, Mean::EMPTY);
        let mut labels = Vec::with_capacity(groups.len());
        for (label, rows) in groups {
            labels.push(label);
            let count = rows.len();
            for i in rows {
                x.visit(i, |j, value| means[j].observe(value, count));
            }
            for mean in &mut means {
                values.push(mean.finish(count as f64));
                *mean = Mean::EMPTY;
            }
        }
        let centers = Matrix::from_shape_vec((labels.len(), width), values).unwrap();
        check(&centers, width)?;
        Ok(Self {
            labels,
            index: Index::knn(centers, 1)?,
        })
    }

    pub fn classes(&self) -> &[usize] {
        &self.labels
    }
    pub fn centroids(&self) -> &Matrix {
        &self.index.train
    }

    /// A tie goes to the smallest class ID.
    pub fn predict(&self, x: &Matrix) -> Result<Labels> {
        self.index
            .map_neighbors(x, |edges| self.labels[edges[0].0])
            .map(Labels::from_vec)
    }

    /// Compare compressed queries directly with the fitted class means.
    pub fn predict_sparse(&self, x: &CsrMatrix) -> Result<Labels> {
        if let Some(labels) = centroid::predict(self.centroids(), &self.labels, x) {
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

fn gaussian_log_weight(query: ArrayView1<'_, f64>, row: ArrayView1<'_, f64>, h: f64) -> f64 {
    let squared = distance2(query, row);
    if squared.is_finite() && (h >= 1. || squared >= 2. * f64::MIN_POSITIVE * query.len() as f64) {
        return -0.5 * squared / h / h;
    }
    // A small bandwidth can magnify underflowed squares. Conversely,
    // opposite finite readings can overflow even before squaring. Divide
    // first in those cases, retaining a finite half-square when possible.
    query
        .iter()
        .zip(row)
        .map(|(&x, &y)| {
            let delta = x - y;
            let d = if delta.is_finite() {
                delta / h
            } else {
                x / h - y / h
            };
            -0.5 * d * d
        })
        .sum()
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
                let (mut sum, mut tail) = (0_f64, 0.);
                for row in self.train.rows() {
                    let log = gaussian_log_weight(query, row, self.bandwidth);
                    if log == f64::NEG_INFINITY {
                        continue;
                    }
                    let weight = if log > max {
                        // Move both parts of the accumulated mass into the
                        // new peak's units before adding its unit weight.
                        let factor = (max - log).exp();
                        let scaled = sum * factor;
                        tail = tail * factor + sum.mul_add(factor, -scaled);
                        sum = scaled;
                        max = log;
                        1.
                    } else {
                        (log - max).exp()
                    };
                    let next = sum + weight;
                    tail += roundoff(sum, weight, next);
                    sum = next;
                }
                max + (sum + tail).ln() - log_norm
            })
            .collect();
        Ok(Vector::from_vec(values))
    }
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
        let z = x.dot(&self.components.t());
        if !crate::finite_matrix(z.view()) {
            return Err("nonfinite neighborhood projection; rescale features");
        }
        Ok(z)
    }
}

// Both the loss and the gradient depend only on feature differences.
// A common offset can erase those differences in X Aᵀ or amplify tiny
// errors in the zero column sums of dZ when multiplying dZᵀ X. Shift a
// column only when every subtraction is exact (Sterbenz's lemma).
fn learning_coordinates(x: &Matrix) -> Cow<'_, Matrix> {
    let origin = x.map_axis(Axis(0), |col| {
        let (mut lo, mut hi) = (col[0], col[0]);
        for &v in col {
            lo = lo.min(v);
            hi = hi.max(v);
        }
        if lo > 0. && hi * 0.5 <= lo {
            lo
        } else if hi < 0. && lo * 0.5 >= hi {
            hi
        } else {
            0.
        }
    });
    if origin.iter().all(|&v| v == 0.) {
        Cow::Borrowed(x)
    } else {
        Cow::Owned(x - &origin)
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
        let coordinates = learning_coordinates(x);
        let fit = crate::lbfgs::minimize(
            init.iter().copied().collect(),
            self.max_iter,
            tol,
            |params, gradient| objective(&coordinates, y, params, gradient),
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
