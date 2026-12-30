//! Each query searches a single index and uses its neighbors for every output.
use super::{
    Index, KNeighborsClassifier, KNeighborsRegressor, RadiusNeighborsClassifier,
    RadiusNeighborsRegressor, ResponseIndex, SparseIndex, Voter, Weights, encode, neighbor_mean,
};
#[cfg(feature = "serde")]
use super::{Metric, WeightState};
use crate::{
    Array2, Labels, Matrix, Result, check,
    csr::{CsrMatrix, Features},
};

/// Independent class votes on a shared k-nearest or closed-radius neighborhood.
/// Output columns can have different class sets.
///
/// ```
/// use sklearn_rust::{array, neighbors::KNeighborsClassifier};
/// let x = array![[0.], [1.], [2.], [6.]];
/// let y = array![[1, 7], [1, 2], [4, 7], [4, 9]];
/// let model = KNeighborsClassifier::new().with_n_neighbors(2).fit_multiple(&x, &y)?;
/// let q = array![[0.3], [5.75]];
/// assert_eq!(model.predict(&q)?, array![[1, 2], [4, 7]]);
/// let p = model.predict_proba(&q)?;
/// assert_eq!(model.classes()[1], [2, 7, 9]);
/// assert_eq!(p[1], array![[0.5, 0.5, 0.], [0., 0.5, 0.5]]);
/// # Ok::<_, sklearn_rust::Error>(())
/// ```
#[derive(Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct MultiNeighborClassifier<I = Index> {
    index: I,
    #[cfg(feature = "serde")]
    #[serde(skip_serializing_if = "Metric::is_euclidean")]
    metric: Metric,
    #[cfg_attr(feature = "serde", serde(with = "WeightState"))]
    weights: Weights,
    classes: Vec<Vec<usize>>,
    encoded: Vec<Labels>,
    outlier_labels: Option<Vec<usize>>,
}

/// Column-wise weighted means with a single search per query row.
/// A target matrix with one column also gives a matrix of predictions.
#[derive(Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct MultiNeighborRegressor<I = Index> {
    index: I,
    #[cfg(feature = "serde")]
    #[serde(skip_serializing_if = "Metric::is_euclidean")]
    metric: Metric,
    #[cfg_attr(feature = "serde", serde(with = "WeightState"))]
    weights: Weights,
    targets: Matrix,
}

macro_rules! fits {
    ($rule:ident, $model:ident, $target:ty, $search:ident, $configure:ident, $limit:ident $(, $fallback:expr)?) => {
        impl $rule {
            /// Fit a nonempty samples-by-outputs target matrix on dense rows.
            pub fn fit_multiple(&self, x: &Matrix, y: &$target) -> Result<$model> {
                self.fit_multiple_owned(x.clone(), y.clone())
            }

            /// Move the dense training table into the shared index.
            pub fn fit_multiple_owned(&self, x: Matrix, y: $target) -> Result<$model> {
                check(&x, x.ncols())?;
                $model::new(Index::$search(x, self.$limit)?, y, self.weights $(, ($fallback)(self))?)
            }

            /// Share one compressed index across all response columns.
            pub fn fit_multiple_sparse(&self, x: &CsrMatrix, y: &$target) -> Result<$model<SparseIndex>> {
                $model::new(SparseIndex::$search(x, self.$limit)?, y.clone(), self.weights $(, ($fallback)(self))?)
            }

            /// Take a dense or CSR index and a target matrix in its training-row order.
            /// Keep its metric and search algorithm; use this rule's k or inclusive radius.
            pub fn fit_multiple_index<I: ResponseIndex>(&self, index: I, y: $target) -> Result<$model<I>> {
                $model::new(index.$configure(self.$limit)?, y, self.weights $(, ($fallback)(self))?)
            }
        }
    };
}

fits!(
    KNeighborsClassifier,
    MultiNeighborClassifier,
    Array2<usize>,
    knn,
    for_k,
    n_neighbors,
    |_| None
);
fits!(
    RadiusNeighborsClassifier,
    MultiNeighborClassifier,
    Array2<usize>,
    radius,
    for_radius,
    radius,
    |rule: &RadiusNeighborsClassifier| rule.outlier_label
);
fits!(
    KNeighborsRegressor,
    MultiNeighborRegressor,
    Matrix,
    knn,
    for_k,
    n_neighbors
);
fits!(
    RadiusNeighborsRegressor,
    MultiNeighborRegressor,
    Matrix,
    radius,
    for_radius,
    radius
);

impl<I: ResponseIndex> MultiNeighborClassifier<I> {
    fn new(index: I, y: Array2<usize>, weights: Weights, fallback: Option<usize>) -> Result<Self> {
        if y.ncols() == 0 || y.nrows() != index.rows() {
            return Err("expected one nonempty label row per sample");
        }
        let mut classes = Vec::with_capacity(y.ncols());
        let mut encoded = Vec::with_capacity(y.ncols());
        for column in y.columns() {
            let (labels, codes) = encode(index.rows(), column.to_owned())?;
            classes.push(labels);
            encoded.push(codes);
        }
        Ok(Self {
            #[cfg(feature = "serde")]
            metric: index.metric(),
            index,
            weights,
            classes,
            encoded,
            outlier_labels: fallback.map(|label| vec![label; y.ncols()]),
        })
    }

    /// Reuse the fitted index for graph queries.
    pub fn index(&self) -> &I {
        &self.index
    }

    /// Sorted class IDs for each output in target order.
    pub fn classes(&self) -> &[Vec<usize>] {
        &self.classes
    }

    /// Override the radius classifier's shared fallback with one label per output.
    /// Unseen labels receive an all-zero probability row for that output.
    pub fn with_outlier_labels(mut self, labels: Vec<usize>) -> Result<Self> {
        if self.index.limits().1.is_infinite() || labels.len() != self.classes.len() {
            return Err("expected one outlier label per radius output");
        }
        self.outlier_labels = Some(labels);
        Ok(self)
    }

    fn voter(&self, j: usize) -> Voter<'_> {
        Voter {
            classes: &self.classes[j],
            encoded: &self.encoded[j],
            weights: self.weights,
            outlier_label: self.outlier_labels.as_ref().map(|labels| labels[j]),
        }
    }

    /// One label per query and target, preferring the smallest ID on ties.
    pub fn predict<'a>(&self, x: impl Into<Features<'a>>) -> Result<Array2<usize>> {
        let x = x.into();
        self.index.check_query(x)?;
        let mut out = Array2::zeros((x.shape().0, self.classes.len()));
        self.index
            .responses(Some(x), out.as_slice_mut().unwrap(), |edges, row| {
                for (j, label) in row.iter_mut().enumerate() {
                    *label = self.voter(j).predict(edges)?;
                }
                Ok(())
            })?;
        Ok(out)
    }

    /// One queries-by-classes matrix per target. Write each row directly
    /// to its final matrix, without padding narrower class vocabularies.
    pub fn predict_proba<'a>(&self, x: impl Into<Features<'a>>) -> Result<Vec<Matrix>> {
        let x = x.into();
        self.index.check_query(x)?;
        let n = x.shape().0;
        let mut out: Vec<_> = self
            .classes
            .iter()
            .map(|c| Matrix::zeros((n, c.len())))
            .collect();
        // Group disjoint row slices by query so each worker can write all
        // its outputs before releasing the scratch neighbor list.
        let mut columns: Vec<_> = out
            .iter_mut()
            .map(|m| {
                let width = m.ncols();
                m.as_slice_mut().unwrap().chunks_exact_mut(width)
            })
            .collect();
        let mut rows = Vec::with_capacity(n * columns.len());
        for _ in 0..n {
            for column in &mut columns {
                rows.push(column.next().unwrap());
            }
        }
        self.index.responses(Some(x), &mut rows, |edges, slices| {
            for (j, row) in slices.iter_mut().enumerate() {
                self.voter(j).probabilities(edges, row)?;
            }
            Ok(())
        })?;
        Ok(out)
    }
}

impl<I: ResponseIndex> MultiNeighborRegressor<I> {
    fn new(index: I, targets: Matrix, weights: Weights) -> Result<Self> {
        if targets.nrows() != index.rows()
            || targets.ncols() == 0
            || targets.iter().any(|v| !v.is_finite())
        {
            return Err("expected one finite, nonempty target row per sample");
        }
        Ok(Self {
            #[cfg(feature = "serde")]
            metric: index.metric(),
            index,
            targets,
            weights,
        })
    }

    /// Reuse the fitted index for graph queries.
    pub fn index(&self) -> &I {
        &self.index
    }

    /// Empty radius neighborhoods produce NaN for every output.
    pub fn predict<'a>(&self, x: impl Into<Features<'a>>) -> Result<Matrix> {
        let x = x.into();
        self.index.check_query(x)?;
        let mut out = Matrix::zeros((x.shape().0, self.targets.ncols()));
        self.index
            .responses(Some(x), out.as_slice_mut().unwrap(), |edges, row| {
                if edges.is_empty() {
                    row.fill(f64::NAN);
                } else {
                    for (j, value) in row.iter_mut().enumerate() {
                        *value = neighbor_mean(edges, self.weights, |i| self.targets[[i, j]])?;
                    }
                }
                Ok(())
            })?;
        Ok(out)
    }
}

#[cfg(feature = "serde")]
mod checkpoint {
    use super::*;
    use serde::{Deserialize, Deserializer, de::Error};

    fn check_index(index: &impl ResponseIndex, metric: Metric) -> Result<()> {
        if index.metric() != metric || index.limits().0 > index.rows() {
            return Err("invalid multi-output neighbor index");
        }
        Ok(())
    }

    impl<'de, I: ResponseIndex + Deserialize<'de>> Deserialize<'de> for MultiNeighborRegressor<I> {
        fn deserialize<D: Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
            #[derive(Deserialize)]
            #[serde(rename = "MultiNeighborRegressor", deny_unknown_fields)]
            struct State<I> {
                index: I,
                #[serde(default)]
                metric: Metric,
                #[serde(with = "WeightState")]
                weights: Weights,
                targets: Matrix,
            }
            let State {
                index,
                metric,
                weights,
                targets,
            } = State::<I>::deserialize(d)?;
            check_index(&index, metric).map_err(D::Error::custom)?;
            Self::new(index, targets, weights).map_err(D::Error::custom)
        }
    }

    impl<'de, I: ResponseIndex + Deserialize<'de>> Deserialize<'de> for MultiNeighborClassifier<I> {
        fn deserialize<D: Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
            #[derive(Deserialize)]
            #[serde(rename = "MultiNeighborClassifier", deny_unknown_fields)]
            struct State<I> {
                index: I,
                #[serde(default)]
                metric: Metric,
                #[serde(with = "WeightState")]
                weights: Weights,
                classes: Vec<Vec<usize>>,
                encoded: Vec<Labels>,
                outlier_labels: Option<Vec<usize>>,
            }
            let State {
                index,
                metric,
                weights,
                classes,
                encoded,
                outlier_labels,
            } = State::<I>::deserialize(d)?;
            check_index(&index, metric).map_err(D::Error::custom)?;
            if classes.is_empty() || classes.len() != encoded.len() {
                return Err(D::Error::custom("invalid neighbor output count"));
            }
            for (ids, codes) in classes.iter().zip(&encoded) {
                super::super::checkpoint::validate_codes(index.rows(), ids, codes)
                    .map_err(D::Error::custom)?;
            }
            let model = Self {
                index,
                metric,
                weights,
                classes,
                encoded,
                outlier_labels: None,
            };
            match outlier_labels {
                Some(labels) => model.with_outlier_labels(labels).map_err(D::Error::custom),
                None => Ok(model),
            }
        }
    }
}
