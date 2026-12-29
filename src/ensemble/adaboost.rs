use crate::{
    Axis, Labels, Matrix, Result, Vector, argmax,
    csr::Features,
    logit::log_probabilities,
    mt19937::Mt19937,
    sample_weight::Rules,
    tree::{
        DecisionTreeClassifier, DecisionTreeRegressor, Tree, TreeOptions, encode,
        split::{self, Target, Training},
    },
};
use rayon::prelude::*;

#[cfg(feature = "serde")]
mod checkpoint;

/// Shared sequential boosting settings. Trees are refit from scratch; no
/// warm start. A perfect learner ends training immediately.
#[derive(Clone, Copy, Debug)]
pub struct AdaBoostOptions {
    /// Maximum number of rounds (default 50, must be positive).
    pub n_estimators: usize,
    /// Positive finite multiplier on each non-perfect learner's weight (default 1).
    pub learning_rate: f64,
    /// MT19937 seed for tree seeds and R2 draws, restarted on each fit
    /// (default 0). Native tree split ties may differ from scikit-learn.
    pub random_state: u32,
}

impl Default for AdaBoostOptions {
    fn default() -> Self {
        Self {
            n_estimators: 50,
            learning_rate: 1.,
            random_state: 0,
        }
    }
}

/// Discrete SAMME with weighted CART stumps by default. Accepts finite
/// dense or CSR features (`f32` tree comparisons) and one `usize` label
/// per row. A first round no better than random guessing is an error;
/// later such rounds are discarded. Vote ties favor the smallest label.
///
/// ```
/// use sklearn_rust::{array, csr::CsrMatrix, ensemble::AdaBoostClassifier};
/// let x = CsrMatrix::new((4, 1), vec![0, 0, 0, 1, 2], vec![0, 0], vec![1., 1.])?;
/// let fit = AdaBoostClassifier::new().fit(&x, &array![4, 4, 9, 9])?;
/// assert_eq!(fit.estimator_errors(), [0.]);
/// assert_eq!(fit.predict(&array![[1.], [0.]])?, array![9, 4]);
/// # Ok::<(), sklearn_rust::Error>(())
/// ```
#[derive(Clone, Copy, Debug)]
pub struct AdaBoostClassifier {
    pub options: AdaBoostOptions,
    /// Gini tree by default. The ensemble overrides its seed.
    pub estimator: DecisionTreeClassifier,
}

impl Default for AdaBoostClassifier {
    fn default() -> Self {
        Self {
            options: AdaBoostOptions::default(),
            estimator: DecisionTreeClassifier::new().with_max_depth(Some(1)),
        }
    }
}

/// Transform absolute residuals scaled by the largest positive-weight residual.
#[derive(Clone, Copy, Debug, Default)]
pub enum AdaBoostLoss {
    /// `r` (default).
    #[default]
    Linear,
    /// `r²`.
    Square,
    /// `1 - exp(-r)`.
    Exponential,
}

/// AdaBoost.R2 with weighted resampling and depth-three least-squares CART
/// by default. Accepts finite dense or CSR features (`f32` tree comparisons)
/// and one finite `f64` target per row. Mean loss ≥ 0.5 stops training;
/// retain the rejected tree only if it is the sole predictor.
#[derive(Clone, Copy, Debug)]
pub struct AdaBoostRegressor {
    pub options: AdaBoostOptions,
    /// Tree template; the ensemble overrides its seed.
    pub estimator: DecisionTreeRegressor,
    pub loss: AdaBoostLoss,
}

impl Default for AdaBoostRegressor {
    fn default() -> Self {
        Self {
            options: AdaBoostOptions::default(),
            estimator: DecisionTreeRegressor::new().with_max_depth(Some(3)),
            loss: AdaBoostLoss::Linear,
        }
    }
}

#[derive(Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
struct Stages {
    trees: Vec<Tree>,
    weights: Vec<f64>,
    errors: Vec<f64>,
}

#[derive(Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct FittedAdaBoostClassifier {
    stages: Stages,
    classes: Vec<usize>,
}
#[derive(Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct FittedAdaBoostRegressor {
    stages: Stages,
}

fn check_rows(x: Features<'_>, width: usize) -> Result<()> {
    if x.shape().1 != width {
        return Err("expected matching feature count");
    }
    x.validate(|v| (*v as f32).is_finite())
}

macro_rules! adaboost {
    ($name:ident, $target:ty, $fitted:ident) => {
        impl $name {
            pub fn new() -> Self {
                Self::default()
            }
            pub fn with_n_estimators(mut self, n: usize) -> Self {
                self.options.n_estimators = n;
                self
            }
            pub fn with_learning_rate(mut self, rate: f64) -> Self {
                self.options.learning_rate = rate;
                self
            }
            pub fn with_random_state(mut self, seed: u32) -> Self {
                self.options.random_state = seed;
                self
            }
            pub fn fit<'a>(&self, x: impl Into<Features<'a>>, y: &$target) -> Result<$fitted> {
                self.fit_with_sample_weight(x, y, &Vector::ones(y.len()))
            }
        }
        impl $fitted {
            /// One weight per retained learner, without padding after early stopping.
            pub fn estimator_weights(&self) -> &[f64] {
                &self.stages.weights
            }
            /// Weighted training losses in fitting order.
            pub fn estimator_errors(&self) -> &[f64] {
                &self.stages.errors
            }
        }
    };
}
adaboost!(AdaBoostClassifier, Labels, FittedAdaBoostClassifier);
adaboost!(AdaBoostRegressor, Vector, FittedAdaBoostRegressor);

enum Objective {
    Samme(usize),
    R2,
}

impl AdaBoostOptions {
    fn train(
        self,
        objective: Objective,
        mass: f64,
        initial: &Vector,
        fit: impl Fn(&Vector, &mut Mt19937) -> Result<(Tree, Vector)>,
    ) -> Result<Stages> {
        if self.n_estimators == 0 || self.learning_rate <= 0. || !self.learning_rate.is_finite() {
            return Err("expected positive n_estimators and finite positive learning_rate");
        }
        let mut rng = Mt19937::new(self.random_state);
        let mut weights = initial / mass;
        let mut stages = Stages {
            trees: Vec::new(),
            weights: Vec::new(),
            errors: Vec::new(),
        };
        let (cutoff, offset) = match objective {
            // Compute the ratio directly: 1 - 1/3 rounds above 2/3.
            Objective::Samme(k) => {
                let others = (k - 1) as f64;
                (others / k as f64, others.max(1.).ln())
            }
            Objective::R2 => (0.5, 0.),
        };
        let mut total = 0.;
        for round in 0..self.n_estimators {
            for (w, &original) in weights.iter_mut().zip(initial) {
                if original > 0. {
                    *w = w.max(f64::EPSILON);
                }
            }
            let (tree, losses) = fit(&weights, &mut rng)?;
            let error = weights.dot(&losses) / weights.sum();
            if !error.is_finite() {
                return Err("non-finite boosting loss");
            }
            if error > 0. && error >= cutoff {
                if round == 0 {
                    if matches!(objective, Objective::Samme(_)) {
                        return Err("first classifier is no better than random guessing");
                    }
                    stages.trees.push(tree);
                    stages.weights.push(0.);
                    stages.errors.push(error);
                }
                break;
            }
            let alpha = if error == 0. {
                1.
            } else {
                self.learning_rate * (((1. - error) / error).ln() + offset)
            };
            total += alpha;
            if !total.is_finite() || alpha <= 0. {
                return Err("invalid boosting weight; rescale the learning rate");
            }
            stages.trees.push(tree);
            stages.weights.push(alpha);
            stages.errors.push(error);
            if error == 0. || round + 1 == self.n_estimators {
                break;
            }
            // SAMME multiplies mistakes by exp(alpha); R2 multiplies by
            // beta^((1-loss)*rate). Both normalize to the same update for
            // their respective losses. Shift before exponentiating.
            let peak = losses.iter().copied().fold(0., f64::max);
            for (w, loss) in weights.iter_mut().zip(losses) {
                *w *= (alpha * (loss - peak)).exp();
            }
            weights /= weights.sum();
        }
        Ok(stages)
    }
}

impl AdaBoostClassifier {
    /// Nonnegative finite initial weights, one per row. Zero weights stay zero.
    pub fn fit_with_sample_weight<'a>(
        &self,
        x: impl Into<Features<'a>>,
        y: &Labels,
        w: &Vector,
    ) -> Result<FittedAdaBoostClassifier> {
        let x = x.into();
        let (classes, codes) = encode(y);
        let target = Target::Classes(&codes, classes.len(), self.estimator.criterion);
        let template = self.estimator.options;
        check_rows(x, x.shape().1)?;
        let mass = split::validate(x, target, w, template, Rules::FINITE_MASS)?;
        let training = Training::new(x);
        let stages =
            self.options
                .train(Objective::Samme(classes.len()), mass, w, |weights, rng| {
                    let options = TreeOptions {
                        random_state: rng.interval(i32::MAX as usize - 1) as u64,
                        ..template
                    };
                    let tree = split::grow(&training, target, weights, options, false)?;
                    let losses = Vector::from_shape_fn(y.len(), |i| {
                        f64::from(argmax(tree.leaf_at(x, i).1.view()) != codes[i])
                    });
                    Ok((tree, losses))
                })?;
        Ok(FittedAdaBoostClassifier { stages, classes })
    }
}

impl FittedAdaBoostClassifier {
    pub fn classes(&self) -> &[usize] {
        &self.classes
    }

    fn votes(&self, x: Features<'_>) -> Result<Matrix> {
        check_rows(x, self.stages.trees[0].n_features())?;
        let mut votes = Matrix::zeros((x.shape().0, self.classes.len()));
        votes
            .axis_iter_mut(Axis(0))
            .into_par_iter()
            .with_min_len(256)
            .enumerate()
            .for_each(|(i, mut row)| {
                for (tree, &weight) in self.stages.trees.iter().zip(&self.stages.weights) {
                    row[argmax(tree.leaf_at(x, i).1.view())] += weight;
                }
            });
        Ok(votes)
    }

    pub fn predict<'a>(&self, x: impl Into<Features<'a>>) -> Result<Labels> {
        Ok(self
            .votes(x.into())?
            .map_axis(Axis(1), |row| self.classes()[argmax(row)]))
    }

    /// Centered SAMME votes. A binary classifier returns one column,
    /// the second class's score minus the first class's score.
    pub fn decision_function<'a>(&self, x: impl Into<Features<'a>>) -> Result<Matrix> {
        let mut votes = self.votes(x.into())?;
        let k = votes.ncols();
        if k == 1 {
            votes.fill(0.);
        } else {
            votes /= self.stages.weights.iter().sum::<f64>();
            if k == 2 {
                return Ok(Matrix::from_shape_fn((votes.nrows(), 1), |(i, _)| {
                    2. * (votes[[i, 1]] - votes[[i, 0]])
                }));
            }
            votes.mapv_inplace(|v| (k as f64 * v - 1.) / (k - 1) as f64);
        }
        Ok(votes)
    }

    /// SAMME softmax probabilities in sorted class order, not vote fractions.
    pub fn predict_proba<'a>(&self, x: impl Into<Features<'a>>) -> Result<Matrix> {
        let mut votes = self.votes(x.into())?;
        let k = votes.ncols() as f64;
        if k == 1. {
            votes.fill(1.);
            return Ok(votes);
        }
        // Centered class scores are (k * vote_fraction - 1) / (k - 1).
        // The common offset cancels in softmax.
        votes /= self.stages.weights.iter().sum::<f64>();
        votes *= k / (k - 1.).powi(2);
        Ok(log_probabilities(votes).mapv_into(f64::exp))
    }
}

impl AdaBoostRegressor {
    pub fn with_loss(mut self, loss: AdaBoostLoss) -> Self {
        self.loss = loss;
        self
    }

    /// Nonnegative finite initial sampling weights, one per row. Zero-weight
    /// rows are excluded from both draws and residual normalization.
    pub fn fit_with_sample_weight<'a>(
        &self,
        x: impl Into<Features<'a>>,
        y: &Vector,
        w: &Vector,
    ) -> Result<FittedAdaBoostRegressor> {
        let x = x.into();
        let template = self.estimator.options;
        check_rows(x, x.shape().1)?;
        let mass = split::validate(x, Target::Numbers(y), w, template, Rules::FINITE_MASS)?;
        let training = Training::new(x);
        let unit = Vector::ones(y.len());
        let stages = self.options.train(Objective::R2, mass, w, |weights, rng| {
            let seed = rng.interval(i32::MAX as usize - 1) as u64;
            let mut mass = 0.;
            let mut cdf: Vec<_> = weights
                .iter()
                .map(|w| {
                    mass += w;
                    mass
                })
                .collect();
            for c in &mut cdf {
                *c /= mass;
            }
            let ids: Vec<_> = (0..y.len())
                .map(|_| {
                    let u = rng.uniform();
                    cdf.partition_point(|&c| c <= u)
                })
                .collect();
            let options = TreeOptions {
                random_state: seed,
                ..template
            };
            let tree = split::grow_resampled(&training, y, &unit, options, ids)?;
            let mut losses = Vector::from_shape_fn(y.len(), |i| tree.leaf_at(x, i).1[0]);
            let mut max = 0_f64;
            for ((v, &target), &weight) in losses.iter_mut().zip(y).zip(weights) {
                *v = if weight > 0. { (*v - target).abs() } else { 0. };
                max = max.max(*v);
            }
            if max > 0. {
                losses.mapv_inplace(|v| {
                    let r = v / max;
                    match self.loss {
                        AdaBoostLoss::Linear => r,
                        AdaBoostLoss::Square => r * r,
                        AdaBoostLoss::Exponential => -(-r).exp_m1(),
                    }
                });
            }
            Ok((tree, losses))
        })?;
        Ok(FittedAdaBoostRegressor { stages })
    }
}

fn weighted_median(values: &mut [(f64, f64)]) -> f64 {
    values.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    let half = values.iter().map(|v| v.1).sum::<f64>() * 0.5;
    let mut cumulative = 0.;
    for &(value, weight) in values.iter() {
        cumulative += weight;
        if cumulative >= half {
            return value;
        }
    }
    unreachable!()
}

impl FittedAdaBoostRegressor {
    /// Weighted median, taking the smaller prediction at exactly half the mass.
    pub fn predict<'a>(&self, x: impl Into<Features<'a>>) -> Result<Vector> {
        let x = x.into();
        check_rows(x, self.stages.trees[0].n_features())?;
        let mut out = Vector::zeros(x.shape().0);
        out.as_slice_mut()
            .unwrap()
            .par_iter_mut()
            .with_min_len(256)
            .enumerate()
            .for_each_init(
                || Vec::with_capacity(self.stages.trees.len()),
                |values, (i, v)| {
                    values.clear();
                    values.extend(
                        self.stages
                            .trees
                            .iter()
                            .zip(&self.stages.weights)
                            .map(|(tree, &w)| (tree.leaf_at(x, i).1[0], w)),
                    );
                    *v = weighted_median(values);
                },
            );
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::array;

    #[test]
    fn samme_adjusts_for_class_count_and_shrinkage() -> Result<()> {
        // A stump can isolate only one class. It misses one of three rows.
        let x = array![[0.], [1.], [2.]];
        let m = AdaBoostClassifier::new()
            .with_n_estimators(1)
            .with_learning_rate(0.5)
            .fit(&x, &array![2, 4, 9])?;
        assert!((m.estimator_weights()[0] - 2_f64.ln()).abs() < 1e-12);
        assert_eq!(m.classes(), [2, 4, 9]);
        let p = m.predict_proba(&x)?;
        assert!((p[[0, 0]] - 0.75_f64.exp() / (0.75_f64.exp() + 2.)).abs() < 1e-12);
        Ok(())
    }

    #[test]
    fn perfect_and_chance_learners_stop_differently() -> Result<()> {
        let x = Matrix::ones((2, 1));
        let clf = AdaBoostClassifier::new();
        let y = array![8, 3];
        assert!(clf.fit(&x, &y).is_err());
        assert!(clf.fit(&Matrix::ones((3, 1)), &array![8, 3, 5]).is_err());
        let m = clf.fit_with_sample_weight(&x, &y, &array![1., 0.])?;
        assert_eq!(m.estimator_weights(), [1.]);
        assert_eq!(m.estimator_errors(), [0.]);
        assert_eq!(m.predict(&x)?, array![8, 8]);
        let single = clf.fit(&x, &array![3, 3])?;
        assert_eq!(single.predict_proba(&x)?, Matrix::ones((2, 1)));

        // The first R2 sample contains only row 1; loss is exactly 1/2.
        let reg = AdaBoostRegressor::new().fit(&x, &array![0., 2.])?;
        assert_eq!(reg.estimator_weights(), [0.]);
        assert_eq!(reg.predict(&x)?, array![2., 2.]);
        Ok(())
    }

    #[test]
    fn r2_excludes_zero_weight_outlier_and_takes_lower_median() -> Result<()> {
        assert_eq!(weighted_median(&mut [(10., 2.), (-1., 1.), (4., 1.)]), 4.);
        let x = Matrix::ones((3, 1));
        let y = array![3., 3., 100.];
        let reg = AdaBoostRegressor::new().with_loss(AdaBoostLoss::Square);
        let m = reg.fit_with_sample_weight(&x, &y, &array![1., 2., 0.])?;
        assert_eq!(m.estimator_errors(), [0.]);
        assert_eq!(
            m.predict(&Matrix::ones((257, 1)))?,
            Vector::from_elem(257, 3.)
        );
        assert!(
            reg.fit_with_sample_weight(&x, &y, &array![1., -1., 1.])
                .is_err()
        );
        assert!(reg.with_learning_rate(f64::NAN).fit(&x, &y).is_err());
        Ok(())
    }
}
