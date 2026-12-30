#[cfg(feature = "serde")]
use super::search::Metric;
use super::{Graph, Index, SparseIndex, search::ResponseIndex};
use crate::{
    Labels, Matrix, Result, Vector, argmax, check, class_ids,
    csr::{CsrMatrix, Features},
};
use ndarray::ArrayViewMut1;

mod average;
mod multiple;
mod vote;
pub(crate) use average::neighbor_mean;
pub use multiple::{MultiNeighborClassifier, MultiNeighborRegressor};

#[cfg(feature = "full")]
pub use ferrolearn_neighbors::Weights;

#[cfg(not(feature = "full"))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Weights {
    Uniform,
    Distance,
}

/// Exact voting with deterministic ties (training row, then class ID).
/// Fits use Euclidean distance unless you supply an index to [`Self::fit_index`].
///
/// ```
/// use sklearn_rust::{array, neighbors::{KNeighborsClassifier, Weights}};
/// let m = KNeighborsClassifier::new().with_n_neighbors(2).with_weights(Weights::Distance)
///     .fit(&array![[0.], [3.]], &array![10, 20])?;
/// assert_eq!(m.predict(&array![[2.]])?, array![20]);
///
/// use sklearn_rust::neighbors::{DistanceMetric, NearestNeighbors};
/// let x = array![[3., 0.], [2., 2.]];
/// let index = NearestNeighbors::new().fit_with_metric(&x, DistanceMetric::Manhattan)?;
/// let m = KNeighborsClassifier::new().with_n_neighbors(1).fit_index(index, array![10, 20])?;
/// assert_eq!(m.predict(&array![[0., 0.]])?, array![10]);
/// # Ok::<_, sklearn_rust::Error>(())
/// ```
#[derive(Clone, Copy, Debug)]
pub struct KNeighborsClassifier {
    pub n_neighbors: usize,
    pub weights: Weights,
}

/// Regression over exact neighbors. Use [`Self::fit_multiple`]
/// to share the search across target columns.
#[derive(Clone, Copy, Debug)]
pub struct KNeighborsRegressor {
    pub n_neighbors: usize,
    pub weights: Weights,
}

/// Vote over every point within an inclusive distance cutoff. By default an empty
/// neighborhood is an error. An outlier label may be outside the known classes.
#[derive(Clone, Copy, Debug)]
pub struct RadiusNeighborsClassifier {
    pub radius: f64,
    pub weights: Weights,
    pub outlier_label: Option<usize>,
}

/// Average targets inside a closed ball, returning NaN for empty balls.
#[derive(Clone, Copy, Debug)]
pub struct RadiusNeighborsRegressor {
    pub radius: f64,
    pub weights: Weights,
}

// The full build re-exports the backend's Weights enum. Both builds use
// the same representation, including when a model moves between workers.
#[cfg(feature = "serde")]
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(remote = "Weights")]
enum WeightState {
    Uniform,
    Distance,
}

#[derive(Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct FittedKNeighborsClassifier<I = Index> {
    index: I,
    #[cfg(feature = "serde")]
    #[serde(skip_serializing_if = "Metric::is_euclidean")]
    metric: Metric,
    #[cfg_attr(feature = "serde", serde(with = "WeightState"))]
    weights: Weights,
    classes: Vec<usize>,
    encoded: Labels,
    outlier_label: Option<usize>,
}

#[derive(Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct FittedKNeighborsRegressor<I = Index> {
    index: I,
    #[cfg(feature = "serde")]
    #[serde(skip_serializing_if = "Metric::is_euclidean")]
    metric: Metric,
    #[cfg_attr(feature = "serde", serde(with = "WeightState"))]
    weights: Weights,
    targets: Vector,
}

pub type FittedRadiusNeighborsClassifier<I = Index> = FittedKNeighborsClassifier<I>;
pub type FittedRadiusNeighborsRegressor<I = Index> = FittedKNeighborsRegressor<I>;

#[cfg(feature = "serde")]
mod checkpoint {
    use super::*;
    use serde::{Deserialize, Deserializer, de::Error};

    pub(super) fn validate_codes(rows: usize, classes: &[usize], encoded: &Labels) -> Result<()> {
        if encoded.len() != rows || classes.len() > rows || !classes.is_sorted_by(|a, b| a < b) {
            return Err("invalid neighbor classifier state");
        }
        let mut seen = vec![false; classes.len()];
        for &code in encoded {
            *seen.get_mut(code).ok_or("invalid neighbor class code")? = true;
        }
        if seen.contains(&false) {
            return Err("missing neighbor class");
        }
        Ok(())
    }

    impl<'de, I: ResponseIndex + Deserialize<'de>> Deserialize<'de> for FittedKNeighborsClassifier<I> {
        fn deserialize<D: Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
            #[derive(Deserialize)]
            #[serde(rename = "FittedKNeighborsClassifier", deny_unknown_fields)]
            struct State<I> {
                index: I,
                #[serde(default)]
                metric: Metric,
                #[serde(with = "WeightState")]
                weights: Weights,
                classes: Vec<usize>,
                encoded: Labels,
                outlier_label: Option<usize>,
            }
            let State {
                index,
                metric,
                weights,
                classes,
                encoded,
                outlier_label,
            } = State::<I>::deserialize(d)?;
            let (k, radius) = index.limits();
            let n = index.rows();
            if index.metric() != metric
                || k > n
                || (radius.is_infinite() && outlier_label.is_some())
            {
                return Err(D::Error::custom("invalid neighbor classifier state"));
            }
            validate_codes(n, &classes, &encoded).map_err(D::Error::custom)?;
            Ok(Self {
                index,
                metric,
                weights,
                classes,
                encoded,
                outlier_label,
            })
        }
    }

    impl<'de, I: ResponseIndex + Deserialize<'de>> Deserialize<'de> for FittedKNeighborsRegressor<I> {
        fn deserialize<D: Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
            #[derive(Deserialize)]
            #[serde(rename = "FittedKNeighborsRegressor", deny_unknown_fields)]
            struct State<I> {
                index: I,
                #[serde(default)]
                metric: Metric,
                #[serde(with = "WeightState")]
                weights: Weights,
                targets: Vector,
            }
            let State {
                index,
                metric,
                weights,
                targets,
            } = State::<I>::deserialize(d)?;
            if index.metric() != metric
                || index.limits().0 > index.rows()
                || targets.len() != index.rows()
                || targets.iter().any(|v| !v.is_finite())
            {
                return Err(D::Error::custom("invalid neighbor regression state"));
            }
            Ok(Self {
                index,
                metric,
                weights,
                targets,
            })
        }
    }
}

macro_rules! neighbor_options {
    ($config:ident, $fitted:ident, $targets:ty) => {
        impl Default for $config {
            fn default() -> Self {
                Self {
                    n_neighbors: 5,
                    weights: Weights::Uniform,
                }
            }
        }

        impl $config {
            pub fn new() -> Self {
                Self::default()
            }

            pub fn with_n_neighbors(mut self, k: usize) -> Self {
                self.n_neighbors = k;
                self
            }

            pub fn with_weights(mut self, weights: Weights) -> Self {
                self.weights = weights;
                self
            }

            pub fn fit(&self, x: &Matrix, y: &$targets) -> Result<$fitted> {
                self.fit_owned(x.clone(), y.clone())
            }
        }

        impl<I> $fitted<I> {
            pub fn index(&self) -> &I {
                &self.index
            }
        }
        impl $fitted {
            /// Sorted (training index, distance) pairs for each query.
            pub fn kneighbors(&self, x: &Matrix) -> Result<Graph> {
                self.index.kneighbors(Some(x), None)
            }
            pub fn radius_neighbors(&self, x: &Matrix) -> Result<Graph> {
                self.index.radius_neighbors(Some(x), None)
            }
        }
    };
}

neighbor_options!(KNeighborsClassifier, FittedKNeighborsClassifier, Labels);
neighbor_options!(KNeighborsRegressor, FittedKNeighborsRegressor, Vector);

macro_rules! radius_options {
    ($config:ident,$fitted:ident,$targets:ty $(,$field:ident)?) => {
        impl Default for $config {
            fn default()->Self {Self{radius:1.,weights:Weights::Uniform,$($field:None,)?}}
        }
        impl $config {
            pub fn new()->Self {Self::default()}
            pub fn with_radius(mut self,r:f64)->Self {self.radius=r;self}
            pub fn with_weights(mut self,w:Weights)->Self {self.weights=w;self}
            pub fn fit(&self,x:&Matrix,y:&$targets)->Result<$fitted> {
                self.fit_owned(x.clone(),y.clone())
            }
        }
    }
}
radius_options!(
    RadiusNeighborsClassifier,
    FittedRadiusNeighborsClassifier,
    Labels,
    outlier_label
);
radius_options!(
    RadiusNeighborsRegressor,
    FittedRadiusNeighborsRegressor,
    Vector
);

// Scale inverse distances by the smallest one to keep all weights in [0, 1].
// With exact matches, only those rows receive weight, including duplicates.
fn weighted(
    edges: &[(usize, f64)],
    weights: Weights,
) -> impl Iterator<Item = (usize, f64)> + Clone {
    let min = edges[0].1;
    edges.iter().map(move |&(i, d)| {
        let w = if weights == Weights::Uniform || d == 0. {
            1.
        } else {
            min / d
        };
        (i, w)
    })
}

impl KNeighborsClassifier {
    /// Take a dense or CSR index and labels in its training-row order.
    /// Keep its distance and search algorithm, replacing its limits with this rule's k.
    pub fn fit_index<I: ResponseIndex>(
        &self,
        index: I,
        y: Labels,
    ) -> Result<FittedKNeighborsClassifier<I>> {
        FittedKNeighborsClassifier::new(index.for_k(self.n_neighbors)?, y, self.weights, None)
    }

    pub fn fit_owned(&self, x: Matrix, y: Labels) -> Result<FittedKNeighborsClassifier> {
        check(&x, x.ncols())?;
        FittedKNeighborsClassifier::new(Index::knn(x, self.n_neighbors)?, y, self.weights, None)
    }
    /// Keep training rows compressed for voting and graph queries.
    pub fn fit_sparse(
        &self,
        x: &CsrMatrix,
        y: &Labels,
    ) -> Result<FittedKNeighborsClassifier<SparseIndex>> {
        FittedKNeighborsClassifier::new(
            SparseIndex::knn(x, self.n_neighbors)?,
            y.clone(),
            self.weights,
            None,
        )
    }
}

impl RadiusNeighborsClassifier {
    /// Take a dense or CSR index and labels in its training-row order.
    /// The radius is in the index's distance units, including squared units.
    pub fn fit_index<I: ResponseIndex>(
        &self,
        index: I,
        y: Labels,
    ) -> Result<FittedRadiusNeighborsClassifier<I>> {
        FittedKNeighborsClassifier::new(
            index.for_radius(self.radius)?,
            y,
            self.weights,
            self.outlier_label,
        )
    }

    pub fn with_outlier_label(mut self, label: Option<usize>) -> Self {
        self.outlier_label = label;
        self
    }
    pub fn fit_owned(&self, x: Matrix, y: Labels) -> Result<FittedRadiusNeighborsClassifier> {
        check(&x, x.ncols())?;
        FittedKNeighborsClassifier::new(
            Index::radius(x, self.radius)?,
            y,
            self.weights,
            self.outlier_label,
        )
    }
    /// Use a closed Euclidean ball over compressed training rows.
    pub fn fit_sparse(
        &self,
        x: &CsrMatrix,
        y: &Labels,
    ) -> Result<FittedRadiusNeighborsClassifier<SparseIndex>> {
        FittedKNeighborsClassifier::new(
            SparseIndex::radius(x, self.radius)?,
            y.clone(),
            self.weights,
            self.outlier_label,
        )
    }
}

const EMPTY: &str = "no neighbors within radius; set outlier_label or increase radius";

fn encode(rows: usize, y: Labels) -> Result<(Vec<usize>, Labels)> {
    let mut classes = class_ids(rows, &y)?;
    classes.shrink_to_fit();
    let encoded = y.mapv_into(|label| classes.binary_search(&label).unwrap());
    Ok((classes, encoded))
}

// A column borrows only the response data, independently of the search index.
struct Voter<'a> {
    classes: &'a [usize],
    encoded: &'a Labels,
    weights: Weights,
    outlier_label: Option<usize>,
}

impl Voter<'_> {
    fn predict(&self, edges: &[(usize, f64)]) -> Result<usize> {
        if edges.is_empty() {
            return self.outlier_label.ok_or(EMPTY);
        }
        // Avoid a heap allocation per query for small class sets.
        let mut local = [0.; 32];
        let mut large;
        let votes = if let Some(row) = local.get_mut(..self.classes.len()) {
            ArrayViewMut1::from(row)
        } else {
            large = Vector::zeros(self.classes.len());
            large.view_mut()
        };
        let winner = vote::tally(edges, self.weights, self.encoded, votes, false);
        Ok(self.classes[winner])
    }

    fn probabilities(&self, edges: &[(usize, f64)], row: &mut [f64]) -> Result<()> {
        let mut row = ArrayViewMut1::from(row);
        if edges.is_empty() {
            let label = self.outlier_label.ok_or(EMPTY)?;
            if let Ok(j) = self.classes.binary_search(&label) {
                row[j] = 1.;
            }
        } else {
            vote::tally(edges, self.weights, self.encoded, row, true);
        }
        Ok(())
    }
}

impl<I: ResponseIndex> FittedKNeighborsClassifier<I> {
    fn new(index: I, y: Labels, weights: Weights, outlier_label: Option<usize>) -> Result<Self> {
        let (classes, encoded) = encode(index.rows(), y)?;
        Ok(Self {
            #[cfg(feature = "serde")]
            metric: index.metric(),
            index,
            weights,
            classes,
            encoded,
            outlier_label,
        })
    }
    pub fn classes(&self) -> &[usize] {
        &self.classes
    }

    fn voter(&self) -> Voter<'_> {
        Voter {
            classes: &self.classes,
            encoded: &self.encoded,
            weights: self.weights,
            outlier_label: self.outlier_label,
        }
    }

    pub fn predict(&self, x: &Matrix) -> Result<Labels> {
        self.predict_rows(x.into())
    }

    /// Predict from dense or compressed queries regardless of training storage.
    pub fn predict_rows(&self, x: Features<'_>) -> Result<Labels> {
        let voter = self.voter();
        self.index
            .reduce(Some(x), |edges| voter.predict(edges))
            .map(Labels::from_vec)
    }

    /// Columns are in ascending order of class ID.
    pub fn predict_proba(&self, x: &Matrix) -> Result<Matrix> {
        self.predict_proba_rows(x.into())
    }

    /// Compute class probabilities without constructing a query-by-training graph.
    pub fn predict_proba_rows(&self, x: Features<'_>) -> Result<Matrix> {
        self.index.check_query(x)?;
        let mut out = Matrix::zeros((x.shape().0, self.classes.len()));
        let voter = self.voter();
        self.index
            .responses(Some(x), out.as_slice_mut().unwrap(), |edges, row| {
                voter.probabilities(edges, row)
            })?;
        Ok(out)
    }
}

impl KNeighborsRegressor {
    /// Take a dense or CSR index and targets in its training-row order.
    /// Use this rule's k and weight by the selected distance when requested.
    pub fn fit_index<I: ResponseIndex>(
        &self,
        index: I,
        y: Vector,
    ) -> Result<FittedKNeighborsRegressor<I>> {
        FittedKNeighborsRegressor::new(index.for_k(self.n_neighbors)?, y, self.weights)
    }

    pub fn fit_owned(&self, x: Matrix, y: Vector) -> Result<FittedKNeighborsRegressor> {
        check(&x, x.ncols())?;
        FittedKNeighborsRegressor::new(Index::knn(x, self.n_neighbors)?, y, self.weights)
    }
    /// Keep training rows compressed for regression and graph queries.
    pub fn fit_sparse(
        &self,
        x: &CsrMatrix,
        y: &Vector,
    ) -> Result<FittedKNeighborsRegressor<SparseIndex>> {
        FittedKNeighborsRegressor::new(
            SparseIndex::knn(x, self.n_neighbors)?,
            y.clone(),
            self.weights,
        )
    }
}

impl RadiusNeighborsRegressor {
    /// Take a dense or CSR index and targets in its training-row order.
    /// Both the radius and inverse-distance weights use the index's distance units.
    pub fn fit_index<I: ResponseIndex>(
        &self,
        index: I,
        y: Vector,
    ) -> Result<FittedRadiusNeighborsRegressor<I>> {
        FittedKNeighborsRegressor::new(index.for_radius(self.radius)?, y, self.weights)
    }

    pub fn fit_owned(&self, x: Matrix, y: Vector) -> Result<FittedRadiusNeighborsRegressor> {
        check(&x, x.ncols())?;
        FittedKNeighborsRegressor::new(Index::radius(x, self.radius)?, y, self.weights)
    }
    /// Empty balls yield NaN, including for compressed queries.
    pub fn fit_sparse(
        &self,
        x: &CsrMatrix,
        y: &Vector,
    ) -> Result<FittedRadiusNeighborsRegressor<SparseIndex>> {
        FittedKNeighborsRegressor::new(
            SparseIndex::radius(x, self.radius)?,
            y.clone(),
            self.weights,
        )
    }
}

impl<I: ResponseIndex> FittedKNeighborsRegressor<I> {
    fn new(index: I, targets: Vector, weights: Weights) -> Result<Self> {
        if targets.len() != index.rows() || targets.iter().any(|v| !v.is_finite()) {
            return Err("expected one finite target per sample");
        }
        Ok(Self {
            #[cfg(feature = "serde")]
            metric: index.metric(),
            index,
            targets,
            weights,
        })
    }

    pub fn predict(&self, x: &Matrix) -> Result<Vector> {
        self.predict_rows(x.into())
    }

    /// Average the selected targets for dense or compressed queries.
    pub fn predict_rows(&self, x: Features<'_>) -> Result<Vector> {
        self.index
            .reduce(Some(x), |edges| {
                if edges.is_empty() {
                    return Ok(f64::NAN);
                }
                neighbor_mean(edges, self.weights, |i| self.targets[i])
            })
            .map(Vector::from_vec)
    }
}
