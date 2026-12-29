use super::{Graph, Index, SparseIndex, search::ResponseIndex};
use crate::{
    Labels, Matrix, Result, Vector, argmax, check, class_ids,
    csr::{CsrMatrix, Features},
};
use ndarray::ArrayViewMut1;

mod average;
pub(crate) use average::neighbor_mean;

#[cfg(feature = "full")]
pub use ferrolearn_neighbors::Weights;

#[cfg(not(feature = "full"))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Weights {
    Uniform,
    Distance,
}

/// Exact Euclidean voting with deterministic ties (training row, then class ID).
///
/// ```
/// use sklearn_rust::{array, neighbors::{KNeighborsClassifier, Weights}};
/// let m = KNeighborsClassifier::new().with_n_neighbors(2).with_weights(Weights::Distance)
///     .fit(&array![[0.], [3.]], &array![10, 20])?;
/// assert_eq!(m.predict(&array![[2.]])?, array![20]);
/// # Ok::<_, sklearn_rust::Error>(())
/// ```
#[derive(Clone, Copy, Debug)]
pub struct KNeighborsClassifier {
    pub n_neighbors: usize,
    pub weights: Weights,
}

/// Single-output regression over exact Euclidean neighbors.
#[derive(Clone, Copy, Debug)]
pub struct KNeighborsRegressor {
    pub n_neighbors: usize,
    pub weights: Weights,
}

/// Vote over every point in a closed Euclidean ball. By default an empty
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

    impl<'de, I: ResponseIndex + Deserialize<'de>> Deserialize<'de> for FittedKNeighborsClassifier<I> {
        fn deserialize<D: Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
            #[derive(Deserialize)]
            #[serde(rename = "FittedKNeighborsClassifier", deny_unknown_fields)]
            struct State<I> {
                index: I,
                #[serde(with = "WeightState")]
                weights: Weights,
                classes: Vec<usize>,
                encoded: Labels,
                outlier_label: Option<usize>,
            }
            let State {
                index,
                weights,
                classes,
                encoded,
                outlier_label,
            } = State::<I>::deserialize(d)?;
            let (k, radius) = index.limits();
            let n = index.rows();
            if !index.euclidean()
                || k > n
                || (radius.is_infinite() && outlier_label.is_some())
                || encoded.len() != n
                || classes.len() > n
                || !classes.is_sorted_by(|a, b| a < b)
            {
                return Err(D::Error::custom("invalid neighbor classifier state"));
            }
            let mut seen = vec![false; classes.len()];
            for &code in &encoded {
                *seen
                    .get_mut(code)
                    .ok_or_else(|| D::Error::custom("invalid neighbor class code"))? = true;
            }
            if seen.contains(&false) {
                return Err(D::Error::custom("missing neighbor class"));
            }
            Ok(Self {
                index,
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
                #[serde(with = "WeightState")]
                weights: Weights,
                targets: Vector,
            }
            let State {
                index,
                weights,
                targets,
            } = State::<I>::deserialize(d)?;
            if !index.euclidean()
                || index.limits().0 > index.rows()
                || targets.len() != index.rows()
                || targets.iter().any(|v| !v.is_finite())
            {
                return Err(D::Error::custom("invalid neighbor regression state"));
            }
            Ok(Self {
                index,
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

impl<I: ResponseIndex> FittedKNeighborsClassifier<I> {
    fn new(index: I, y: Labels, weights: Weights, outlier_label: Option<usize>) -> Result<Self> {
        let mut classes = class_ids(index.rows(), &y)?;
        classes.shrink_to_fit();
        let encoded = y.mapv_into(|label| classes.binary_search(&label).unwrap());
        Ok(Self {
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

    fn add_votes(&self, edges: &[(usize, f64)], mut votes: ArrayViewMut1<f64>) {
        for (i, w) in weighted(edges, self.weights) {
            votes[self.encoded[i]] += w;
        }
    }

    pub fn predict(&self, x: &Matrix) -> Result<Labels> {
        self.predict_rows(x.into())
    }

    /// Predict from dense or compressed queries regardless of training storage.
    pub fn predict_rows(&self, x: Features<'_>) -> Result<Labels> {
        self.index
            .reduce(Some(x), |edges| {
                if edges.is_empty() {
                    return self.outlier_label.ok_or(EMPTY);
                }
                // Avoid a heap allocation per query for small class sets.
                let mut local = [0.; 32];
                let mut large;
                let mut votes = if let Some(row) = local.get_mut(..self.classes.len()) {
                    ArrayViewMut1::from(row)
                } else {
                    large = Vector::zeros(self.classes.len());
                    large.view_mut()
                };
                self.add_votes(edges, votes.view_mut());
                Ok(self.classes[argmax(votes.view())])
            })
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
        self.index
            .responses(Some(x), out.as_slice_mut().unwrap(), |edges, row| {
                let mut row = ArrayViewMut1::from(row);
                if edges.is_empty() {
                    let label = self.outlier_label.ok_or(EMPTY)?;
                    if let Ok(j) = self.classes.binary_search(&label) {
                        row[j] = 1.;
                    }
                } else {
                    self.add_votes(edges, row.view_mut());
                    row /= row.sum();
                }
                Ok(())
            })?;
        Ok(out)
    }
}

impl KNeighborsRegressor {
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
