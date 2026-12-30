use super::OutOfBag;
use crate::{
    Axis, Labels, Matrix, Result, Vector, argmax,
    csr::Features,
    mt19937::Mt19937,
    sample_weight::Rules,
    tree::{
        DecisionTreeClassifier, DecisionTreeRegressor, Tree, TreeOptions, check_features, encode,
        forest::exact_leaf_mean,
        split::{self, Target},
    },
};
use rayon::prelude::*;

#[cfg(feature = "serde")]
mod checkpoint;
mod oob;
mod sampling;

/// Draw rows and columns independently for each tree. Counts here are
/// absolute. Use `fit_with_sampling` to specify a fractional row count.
#[derive(Clone, Copy, Debug)]
pub struct BaggingOptions {
    /// Number of sequential fits (default 10, must be positive).
    pub n_estimators: usize,
    /// Positive row count; `None` draws as many rows as the input has.
    pub max_samples: Option<usize>,
    /// Positive column count up to the input width; `None` uses that width.
    pub max_features: Option<usize>,
    /// Draw rows with replacement (default true). Without replacement the
    /// row count must not exceed the training size.
    pub bootstrap: bool,
    /// Draw columns with replacement (default false).
    pub bootstrap_features: bool,
    /// MT19937 seed (default 0), restarted on each fit. Also seeds the
    /// native trees, whose split tie order can differ from scikit-learn.
    pub random_state: u32,
}

impl Default for BaggingOptions {
    fn default() -> Self {
        Self {
            n_estimators: 10,
            max_samples: None,
            max_features: None,
            bootstrap: true,
            bootstrap_features: false,
            random_state: 0,
        }
    }
}

/// Average class probabilities of bagged CART trees (unlimited depth, Gini
/// by default). Supply dense (NaNs allowed) or finite CSR rows and one `usize` label
/// per row. Tree comparisons use `f32`; exact vote ties favor the lowest label.
///
/// ```
/// use sklearn_rust::{array, csr::CsrMatrix, ensemble::BaggingClassifier};
/// let x = CsrMatrix::new((4, 1), vec![0, 0, 0, 1, 2], vec![0, 0], vec![1., 1.])?;
/// let fit = BaggingClassifier::new().with_n_estimators(3)
///     .fit(&x, &array![4, 4, 9, 9])?;
/// assert_eq!(fit.predict(&array![[0.], [1.]])?, array![4, 9]);
/// # Ok::<(), sklearn_rust::Error>(())
/// ```
///
/// With one bootstrap draw of four rows, only row 1 is missing from
/// the first tree's sample `[0, 3, 2, 0]`. Inspect counts before scoring:
///
/// ```
/// use sklearn_rust::{array, Matrix, ensemble::BaggingClassifier};
/// let (fit, _) = BaggingClassifier::new().with_n_estimators(1)
///     .fit_with_oob(&Matrix::zeros((4, 1)), &array![1, 2, 3, 4], None, None)?;
/// let held = fit.out_of_bag.unwrap();
/// assert_eq!(held.counts, array![0, 1, 0, 0]);
/// assert_eq!(held.predictions.row(1), array![0.5, 0., 0.25, 0.25]);
/// # Ok::<(), sklearn_rust::Error>(())
/// ```
#[derive(Clone, Copy, Debug, Default)]
pub struct BaggingClassifier {
    pub options: BaggingOptions,
    /// Tree template; the ensemble sets its seed for each fit.
    pub estimator: DecisionTreeClassifier,
}

/// Average predictions of bagged least-squares CART trees (unlimited depth
/// by default). Supply dense (NaNs allowed) or finite CSR rows and one finite `f64`
/// target per row. Tree comparisons use `f32`.
#[derive(Clone, Copy, Debug, Default)]
pub struct BaggingRegressor {
    pub options: BaggingOptions,
    /// Tree template; the ensemble sets its seed for each fit.
    pub estimator: DecisionTreeRegressor,
}

#[derive(Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
struct Member {
    features: Option<Vec<usize>>,
    tree: Tree,
}

#[derive(Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct FittedBaggingClassifier {
    members: Vec<Member>,
    width: usize,
    classes: Vec<usize>,
    /// Held-out probabilities in class order and unweighted accuracy.
    #[cfg_attr(feature = "serde", serde(skip_serializing_if = "Option::is_none"))]
    pub out_of_bag: Option<OutOfBag>,
}

#[derive(Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct FittedBaggingRegressor {
    members: Vec<Member>,
    width: usize,
    /// Held-out means and unweighted R².
    #[cfg_attr(feature = "serde", serde(skip_serializing_if = "Option::is_none"))]
    pub out_of_bag: Option<OutOfBag>,
}

impl Member {
    fn leaf(&self, x: Features<'_>, i: usize) -> &Vector {
        self.tree
            .descend(0, |local| {
                let j = self.features.as_ref().map_or(local, |ids| ids[local]);
                match x {
                    Features::Dense(a) => a[[i, j]],
                    Features::Sparse(a) => a.value(i, j),
                }
            })
            .1
    }
}

impl BaggingOptions {
    fn train(
        self,
        x: Features<'_>,
        y: Target<'_>,
        template: TreeOptions,
        weights: Option<&Vector>,
        fraction: Option<f64>,
        oob_score: bool,
    ) -> Result<(Vec<Member>, usize, Option<OutOfBag>)> {
        let (n, p) = x.shape();
        if oob_score && !self.bootstrap {
            return Err("out-of-bag scoring requires bootstrap");
        }
        let cols = self.max_features.unwrap_or(p);
        if self.n_estimators == 0 || !(1..=p).contains(&cols) {
            return Err("invalid bagging estimator or feature count");
        }
        let mut counts = Vector::ones(n);
        split::validate(
            x,
            y,
            weights.unwrap_or(&counts),
            template,
            Rules::COMMON_SIGN,
        )?;
        let rows = sampling::Rows::new(self, n, weights, fraction)?;
        let training = split::Training::new(x);
        let mut seeds = Mt19937::new(self.random_state);
        let mut members = Vec::new();
        members
            .try_reserve_exact(self.n_estimators)
            .map_err(|_| "too many estimators")?;
        let mut held = oob_score.then(|| oob::Votes::new(y));
        for _ in 0..self.n_estimators {
            // Tree and bag start from the same per-member seed, independently.
            let mut rng = Mt19937::new(seeds.interval(i32::MAX as usize - 1) as u32);
            let tree_seed = rng.clone().interval(i32::MAX as usize - 1) as u64;
            let features = if self.bootstrap_features {
                Some((0..cols).map(|_| rng.interval(p - 1)).collect())
            } else if cols < p {
                let mut ids = rng.subset(p, cols);
                ids.shrink_to_fit();
                Some(ids)
            } else {
                None
            };
            // Multiplicities avoid copying rows and keep all class columns
            // aligned even when a bag omits a class entirely.
            rows.draw(&mut rng, &mut counts);
            let options = TreeOptions {
                random_state: tree_seed,
                ..template
            };
            let tree =
                split::grow_selected(&training, y, &counts, options, false, features.as_deref())?;
            let member = Member { features, tree };
            if let Some(votes) = &mut held {
                votes.record(x, &member, &counts);
            }
            members.push(member);
        }
        drop(training);
        Ok((
            members,
            rows.count,
            held.map(oob::Votes::finish).transpose()?,
        ))
    }
}

macro_rules! bagging {
    ($name:ident, $target:ty, $fitted:ident) => {
        impl $name {
            pub fn new() -> Self {
                Self::default()
            }
            pub fn with_n_estimators(mut self, n: usize) -> Self {
                self.options.n_estimators = n;
                self
            }
            pub fn with_random_state(mut self, seed: u32) -> Self {
                self.options.random_state = seed;
                self
            }
            pub fn with_max_samples(mut self, n: Option<usize>) -> Self {
                self.options.max_samples = n;
                self
            }
            pub fn with_max_features(mut self, n: Option<usize>) -> Self {
                self.options.max_features = n;
                self
            }
            pub fn with_bootstrap(mut self, enabled: bool) -> Self {
                self.options.bootstrap = enabled;
                self
            }
            pub fn with_bootstrap_features(mut self, enabled: bool) -> Self {
                self.options.bootstrap_features = enabled;
                self
            }
            /// Sample uniformly using integer draws.
            pub fn fit<'a>(&self, x: impl Into<Features<'a>>, y: &$target) -> Result<$fitted> {
                self.fit_with_sampling(x, y, None, None).map(|(fit, _)| fit)
            }
            /// Use weights as draw probabilities. Each tree fits the resulting
            /// integer multiplicities. Explicit unit weights use the weighted RNG
            /// stream, which can give a different seeded sample from `fit`.
            pub fn fit_with_sample_weight<'a>(
                &self,
                x: impl Into<Features<'a>>,
                y: &$target,
                weights: &Vector,
            ) -> Result<$fitted> {
                self.fit_with_sampling(x, y, Some(weights), None)
                    .map(|(fit, _)| fit)
            }
            /// Return the fit and the number of draws per tree, as in
            /// [`Self::fit_with_sampling`]. Requires bootstrap. Only trees
            /// that omitted a row contribute to its held-out prediction.
            /// The score includes every row, regardless of its sampling
            /// weight. Rows with no votes have zeros; classifiers count
            /// those as a vote for the first class when computing accuracy.
            pub fn fit_with_oob<'a>(
                &self,
                x: impl Into<Features<'a>>,
                y: &$target,
                weights: Option<&Vector>,
                fraction: Option<f64>,
            ) -> Result<($fitted, usize)> {
                self.fit_impl(x.into(), y, weights, fraction, true)
            }
        }
        impl $fitted {
            /// Original column IDs in draw order for each tree, including
            /// repetitions. `None` means all columns in their original order.
            pub fn feature_subsets(&self) -> impl ExactSizeIterator<Item = Option<&[usize]>> {
                self.members.iter().map(|member| member.features.as_deref())
            }
        }
    };
}

bagging!(BaggingClassifier, Labels, FittedBaggingClassifier);
bagging!(BaggingRegressor, Vector, FittedBaggingRegressor);

impl BaggingClassifier {
    /// Return the fit and draw count per tree. A fraction in (0, 1] replaces
    /// an unset `max_samples` and multiplies the row count or signed sum of
    /// weights, rounded down to at least one. Weights must be finite, with a
    /// common sign and finite nonzero total. Without replacement there must
    /// be enough rows with positive sampling probability.
    pub fn fit_with_sampling<'a>(
        &self,
        x: impl Into<Features<'a>>,
        y: &Labels,
        weights: Option<&Vector>,
        fraction: Option<f64>,
    ) -> Result<(FittedBaggingClassifier, usize)> {
        self.fit_impl(x.into(), y, weights, fraction, false)
    }

    fn fit_impl(
        &self,
        x: Features<'_>,
        y: &Labels,
        weights: Option<&Vector>,
        fraction: Option<f64>,
        oob_score: bool,
    ) -> Result<(FittedBaggingClassifier, usize)> {
        let (classes, codes) = encode(y);
        let target = Target::Classes(&codes, classes.len(), self.estimator.criterion);
        let (members, count, out_of_bag) = self.options.train(
            x,
            target,
            self.estimator.options,
            weights,
            fraction,
            oob_score,
        )?;
        Ok((
            FittedBaggingClassifier {
                members,
                width: x.shape().1,
                classes,
                out_of_bag,
            },
            count,
        ))
    }
}

impl BaggingRegressor {
    /// Fit and return the draw count per tree, with the same fractional and
    /// weighted sampling rules as [`BaggingClassifier::fit_with_sampling`].
    pub fn fit_with_sampling<'a>(
        &self,
        x: impl Into<Features<'a>>,
        y: &Vector,
        weights: Option<&Vector>,
        fraction: Option<f64>,
    ) -> Result<(FittedBaggingRegressor, usize)> {
        self.fit_impl(x.into(), y, weights, fraction, false)
    }

    fn fit_impl(
        &self,
        x: Features<'_>,
        y: &Vector,
        weights: Option<&Vector>,
        fraction: Option<f64>,
        oob_score: bool,
    ) -> Result<(FittedBaggingRegressor, usize)> {
        let (members, count, out_of_bag) = self.options.train(
            x,
            Target::Numbers(y),
            self.estimator.options,
            weights,
            fraction,
            oob_score,
        )?;
        Ok((
            FittedBaggingRegressor {
                members,
                width: x.shape().1,
                out_of_bag,
            },
            count,
        ))
    }
}

impl FittedBaggingClassifier {
    /// Sorted labels corresponding to the probability columns.
    pub fn classes(&self) -> &[usize] {
        &self.classes
    }

    pub fn predict_proba<'a>(&self, x: impl Into<Features<'a>>) -> Result<Matrix> {
        let x = x.into();
        check_features(x, self.width)?;
        let mut out = Matrix::zeros((x.shape().0, self.classes.len()));
        out.axis_iter_mut(Axis(0))
            .into_par_iter()
            .with_min_len(256)
            .enumerate()
            .for_each(|(i, mut row)| {
                for m in &self.members {
                    row += m.leaf(x, i);
                }
                row /= self.members.len() as f64;
            });
        Ok(out)
    }

    pub fn predict<'a>(&self, x: impl Into<Features<'a>>) -> Result<Labels> {
        Ok(self
            .predict_proba(x)?
            .map_axis(Axis(1), |p| self.classes()[argmax(p)]))
    }
}

impl FittedBaggingRegressor {
    pub fn predict<'a>(&self, x: impl Into<Features<'a>>) -> Result<Vector> {
        let x = x.into();
        check_features(x, self.width)?;
        let mut out = Vector::zeros(x.shape().0);
        let scale = 1. / self.members.len() as f64;
        out.as_slice_mut()
            .unwrap()
            .par_iter_mut()
            .with_min_len(256)
            .enumerate()
            .for_each(|(i, value)| {
                let leaves = self.members.iter().map(|m| m.leaf(x, i)[0]);
                for v in leaves.clone() {
                    let term = scale * v;
                    // Scaling first can erase subnormal contributions. Near
                    // MAX even a sum of scaled leaves can round to infinity.
                    if (v != 0. && term.abs() <= f64::MIN_POSITIVE) || v.abs() > f64::MAX / 2. {
                        *value = exact_leaf_mean(leaves);
                        return;
                    }
                    *value += term;
                }
            });
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::array;

    #[test]
    fn leaf_probabilities_not_majority_votes() -> Result<()> {
        let x = Matrix::ones((4, 1));
        let model = BaggingClassifier::new()
            .with_bootstrap(false)
            .fit(&x, &array![9, 3, 9, 3])?;
        assert_eq!(model.classes(), [3, 9]);
        assert_eq!(model.predict_proba(&array![[0.]])?, array![[0.5, 0.5]]);
        assert_eq!(model.predict(&array![[0.]])?, array![3]);
        Ok(())
    }

    #[test]
    fn bootstrap_counts_and_omitted_classes() -> Result<()> {
        // Seed zero's first bag draws rows 0, 3, 2, 0.
        let x = Matrix::ones((4, 1));
        let query = array![[2.]];
        let model = BaggingClassifier::new()
            .with_n_estimators(1)
            .fit(&x, &array![8, 1, 6, 6])?;
        assert_eq!(model.predict_proba(&query)?, array![[0., 0.5, 0.5]]);
        let reg = BaggingRegressor::new().with_n_estimators(1);
        let y = array![2., 100., 6., 10.];
        assert_eq!(reg.fit(&x, &y)?.predict(&query)?, array![5.]);
        assert!(
            reg.with_bootstrap(false)
                .with_max_samples(Some(5))
                .fit(&x, &y)
                .is_err()
        );
        assert!(reg.with_max_features(Some(0)).fit(&x, &y).is_err());
        Ok(())
    }
}
