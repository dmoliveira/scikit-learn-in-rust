use super::{Graph, Index};
use crate::{
    Labels, Matrix, Result, Vector, argmax, check, classes, reduction::roundoff, supervised,
};
use ndarray::ArrayViewMut1;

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
pub struct FittedKNeighborsClassifier {
    index: Index,
    #[cfg_attr(feature = "serde", serde(with = "WeightState"))]
    weights: Weights,
    classes: Vec<usize>,
    encoded: Labels,
    outlier_label: Option<usize>,
}

#[derive(Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct FittedKNeighborsRegressor {
    index: Index,
    #[cfg_attr(feature = "serde", serde(with = "WeightState"))]
    weights: Weights,
    targets: Vector,
}

pub type FittedRadiusNeighborsClassifier = FittedKNeighborsClassifier;
pub type FittedRadiusNeighborsRegressor = FittedKNeighborsRegressor;

#[cfg(feature = "serde")]
mod checkpoint {
    use super::*;
    use serde::{Deserialize, Deserializer, de::Error};

    impl<'de> Deserialize<'de> for FittedKNeighborsClassifier {
        fn deserialize<D: Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
            #[derive(Deserialize)]
            #[serde(rename = "FittedKNeighborsClassifier", deny_unknown_fields)]
            struct State {
                #[serde(deserialize_with = "Index::read_euclidean")]
                index: Index,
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
            } = State::deserialize(d)?;
            let (k, radius) = index.limits();
            let n = index.n_samples_fit();
            if k > n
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

    impl<'de> Deserialize<'de> for FittedKNeighborsRegressor {
        fn deserialize<D: Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
            #[derive(Deserialize)]
            #[serde(rename = "FittedKNeighborsRegressor", deny_unknown_fields)]
            struct State {
                #[serde(deserialize_with = "Index::read_euclidean")]
                index: Index,
                #[serde(with = "WeightState")]
                weights: Weights,
                targets: Vector,
            }
            let State {
                index,
                weights,
                targets,
            } = State::deserialize(d)?;
            if index.limits().0 > index.n_samples_fit()
                || targets.len() != index.n_samples_fit()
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

        impl $fitted {
            pub fn index(&self) -> &Index {
                &self.index
            }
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
fn weight(weights: Weights, nearest: f64, distance: f64) -> f64 {
    if weights == Weights::Uniform || distance == 0. {
        1.
    } else {
        nearest / distance
    }
}

// Both regression and imputation supply nonempty, distance-ordered rows.
pub(crate) fn neighbor_mean(
    edges: &[(usize, f64)],
    weights: Weights,
    value: impl Fn(usize) -> f64,
) -> f64 {
    let nearest = edges[0].1;
    let reduce = |scale: f64| {
        let (mut sum, mut tail, mut residual) = (0., 0., 0.);
        let (mut mass, mut mass_error) = (0., 0.);
        let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
        for &(i, d) in edges {
            let w = weight(weights, nearest, d);
            if w == 0. && nearest == 0. {
                break; // Only exact matches contribute.
            }
            let y = value(i);
            lo = lo.min(y);
            hi = hi.max(y);
            let next_mass = mass + w;
            mass_error += roundoff(mass, w, next_mass);
            mass = next_mass;
            // A tiny relative weight can round to zero even when its
            // product with a large target is significant.
            let term = if w.is_normal() {
                y * w
            } else {
                let ratio = y / d;
                if ratio.is_normal() {
                    ratio * nearest
                } else {
                    // Avoid losing a subnormal ratio before multiplying
                    // by a nearest distance greater than one.
                    (y * nearest) / d
                }
            } * scale;
            let next = sum + term;
            // Repeated large terms can leave opposing errors in sum and
            // tail. Keep a small target even if it rounds out of both.
            let error = roundoff(sum, term, next);
            let corrected = tail + error;
            residual += roundoff(tail, error, corrected);
            tail = corrected;
            sum = next;
        }
        // Divide once, after recovering small terms between opposing values.
        (
            (sum + tail + residual) / ((mass + mass_error) * scale),
            lo,
            hi,
        )
    };
    let (mut mean, lo, hi) = reduce(1.);
    if !mean.is_finite() {
        // Retry overflowing partial or corrected sums in power-of-two units.
        mean = reduce(0.5 / edges.len().next_power_of_two() as f64).0;
    }
    // Roundoff in the weight mass must not move a convex mean outside
    // the range of the contributing targets, even at the finite limit.
    mean.clamp(lo, hi)
}

impl KNeighborsClassifier {
    pub fn fit_owned(&self, x: Matrix, y: Labels) -> Result<FittedKNeighborsClassifier> {
        FittedKNeighborsClassifier::new(Index::knn(x, self.n_neighbors)?, y, self.weights, None)
    }
}

impl RadiusNeighborsClassifier {
    pub fn with_outlier_label(mut self, label: Option<usize>) -> Self {
        self.outlier_label = label;
        self
    }
    pub fn fit_owned(&self, x: Matrix, y: Labels) -> Result<FittedRadiusNeighborsClassifier> {
        FittedKNeighborsClassifier::new(
            Index::radius(x, self.radius)?,
            y,
            self.weights,
            self.outlier_label,
        )
    }
}

const EMPTY: &str = "no neighbors within radius; set outlier_label or increase radius";

impl FittedKNeighborsClassifier {
    fn new(
        index: Index,
        y: Labels,
        weights: Weights,
        outlier_label: Option<usize>,
    ) -> Result<Self> {
        let mut classes = classes(&index.train, &y)?;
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
        for &(i, d) in edges {
            votes[self.encoded[i]] += weight(self.weights, edges[0].1, d);
        }
    }

    pub fn predict(&self, x: &Matrix) -> Result<Labels> {
        self.index
            .try_map_neighbors(x, |edges| {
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
        check(x, self.index.train.ncols())?;
        let mut out = Matrix::zeros((x.nrows(), self.classes.len()));
        self.index.fill(
            Some(x),
            self.index.limits(),
            out.as_slice_mut().unwrap(),
            |edges, row| {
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
            },
        )?;
        Ok(out)
    }
}

impl KNeighborsRegressor {
    pub fn fit_owned(&self, x: Matrix, y: Vector) -> Result<FittedKNeighborsRegressor> {
        supervised(&x, &y)?;
        let index = Index::knn(x, self.n_neighbors)?;
        Ok(FittedKNeighborsRegressor {
            index,
            weights: self.weights,
            targets: y,
        })
    }
}

impl RadiusNeighborsRegressor {
    pub fn fit_owned(&self, x: Matrix, y: Vector) -> Result<FittedRadiusNeighborsRegressor> {
        supervised(&x, &y)?;
        Ok(FittedKNeighborsRegressor {
            index: Index::radius(x, self.radius)?,
            weights: self.weights,
            targets: y,
        })
    }
}

impl FittedKNeighborsRegressor {
    pub fn predict(&self, x: &Matrix) -> Result<Vector> {
        self.index
            .map_neighbors(x, |edges| {
                if edges.is_empty() {
                    return f64::NAN;
                }
                neighbor_mean(edges, self.weights, |i| self.targets[i])
            })
            .map(Vector::from_vec)
    }
}
