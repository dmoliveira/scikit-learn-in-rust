use super::{Graph, Index};
use crate::{
    Labels, Matrix, Result, Vector, argmax, check, classes, reduction::roundoff, supervised,
};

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
pub(crate) fn weighted(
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

    // Keep both counts and their low parts on the stack for small class sets.
    fn with_row<T>(&self, f: impl FnOnce(&mut [f64]) -> T) -> T {
        let n = self.classes.len();
        if let Some(row) = [0.; 32].get_mut(..n) {
            f(row)
        } else {
            f(&mut vec![0.; n])
        }
    }

    fn probabilities(&self, edges: &[(usize, f64)], row: &mut [f64]) {
        let nearest = edges[0].1;
        if self.weights == Weights::Uniform || nearest == 0. {
            // Integer counts are exact. With distance weights, only
            // duplicates of the query vote when the nearest distance is zero.
            let mut count = 0.;
            for (i, w) in weighted(edges, self.weights) {
                row[self.encoded[i]] += w;
                count += w;
            }
            for v in row {
                *v /= count;
            }
            return;
        }
        self.with_row(|errors| {
            // If even a finite distance can make a weight subnormal, shift
            // all votes together. 128 bits cover the 52 subnormal places
            // plus a 64-bit row count, and the common factor cancels below.
            let scale = if nearest < f64::MIN_POSITIVE * f64::MAX {
                nearest * 2_f64.powi(128)
            } else {
                nearest
            };
            let (mut total, mut low) = (0., 0.);
            for &(i, distance) in edges {
                let w = scale / distance;
                let error = (-w).mul_add(distance, scale) / distance;
                let j = self.encoded[i];
                let next = row[j] + w;
                errors[j] += roundoff(row[j], w, next) + error;
                row[j] = next;
                let next = total + w;
                low += roundoff(total, w, next) + error;
                total = next;
            }
            // A small weight can round out of both sums but still change
            // the nearest representable probability. Correct the quotient
            // before comparing classes, including for label-only queries.
            for (v, &error) in row.iter_mut().zip(errors.iter()) {
                let p = *v / total;
                let remainder = (-p).mul_add(total, *v) + (error - p * low);
                *v = p + remainder / (total + low);
            }
        });
    }

    pub fn predict(&self, x: &Matrix) -> Result<Labels> {
        self.index
            .try_map_neighbors(x, |edges| {
                if edges.is_empty() {
                    return self.outlier_label.ok_or(EMPTY);
                }
                Ok(self.with_row(|row| {
                    self.probabilities(edges, row);
                    self.classes[argmax((&*row).into())]
                }))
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
                if edges.is_empty() {
                    let label = self.outlier_label.ok_or(EMPTY)?;
                    if let Ok(j) = self.classes.binary_search(&label) {
                        row[j] = 1.;
                    }
                } else {
                    self.probabilities(edges, row);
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
                let neighbors = weighted(edges, self.weights);
                let total: f64 = neighbors.clone().map(|(_, w)| w).sum();
                neighbors.map(|(i, w)| self.targets[i] * (w / total)).sum()
            })
            .map(Vector::from_vec)
    }
}
