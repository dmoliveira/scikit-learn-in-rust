use super::{
    ClassificationCriterion, MaxFeatures, Tree, TreeOptions, check_features, encode,
    split::{self, Target},
};
use crate::{
    Array2, Axis, Labels, Matrix, Result, Vector, argmax,
    metrics::native::{accuracy_score, r2_score},
};
use rand::{
    Rng, SeedableRng,
    distr::{Distribution, weighted::WeightedIndex},
    rngs::StdRng,
};
use rayon::prelude::*;
use std::ops::Deref;

#[cfg(feature = "serde")]
mod checkpoint;

/// Balance classes before sampling or independently inside each sample.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ForestClassWeight {
    #[default]
    None,
    /// Give each class equal total weight in the training population.
    Balanced,
    /// Balance the classes present in each bootstrap draw. Without bootstrap,
    /// use the same population weights as `Balanced`.
    BalancedSubsample,
}

/// Shared settings for a collection of independently seeded trees.
#[derive(Clone, Copy, Debug)]
pub struct ForestOptions {
    pub tree: TreeOptions,
    pub n_estimators: usize,
    pub bootstrap: bool,
    pub max_samples: Option<usize>,
    pub oob_score: bool,
}

impl Default for ForestOptions {
    fn default() -> Self {
        Self {
            tree: TreeOptions::default(),
            n_estimators: 100,
            bootstrap: true,
            max_samples: None,
            oob_score: false,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct RandomForestClassifier {
    pub options: ForestOptions,
    pub criterion: ClassificationCriterion,
}
#[derive(Clone, Copy, Debug)]
pub struct RandomForestRegressor {
    pub options: ForestOptions,
}
#[derive(Clone, Copy, Debug)]
pub struct ExtraTreesClassifier {
    pub options: ForestOptions,
    pub criterion: ClassificationCriterion,
}
#[derive(Clone, Copy, Debug)]
pub struct ExtraTreesRegressor {
    pub options: ForestOptions,
}

/// Predictions averaged over trees that never sampled a given row.
/// Rows without votes contain zeros; inspect `counts` before using the score.
#[derive(Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(deny_unknown_fields))]
pub struct OutOfBag {
    #[cfg_attr(
        feature = "serde",
        serde(deserialize_with = "crate::matrix_state::read")
    )]
    pub predictions: Matrix,
    pub counts: Labels,
    #[cfg_attr(feature = "serde", serde(with = "crate::float_bits"))]
    pub score: f64,
}

#[derive(Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct Forest {
    trees: Vec<Tree>,
    importance: Vector,
    pub out_of_bag: Option<OutOfBag>,
}

#[derive(Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct FittedForestClassifier {
    forest: Forest,
    classes: Vec<usize>,
}
#[derive(Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct FittedForestRegressor(Forest);

impl Deref for FittedForestClassifier {
    type Target = Forest;
    fn deref(&self) -> &Forest {
        &self.forest
    }
}
impl Deref for FittedForestRegressor {
    type Target = Forest;
    fn deref(&self) -> &Forest {
        &self.0
    }
}

impl Forest {
    pub fn trees(&self) -> &[Tree] {
        &self.trees
    }
    pub fn n_features(&self) -> usize {
        self.importance.len()
    }
    pub fn feature_importances(&self) -> &Vector {
        &self.importance
    }

    pub fn apply(&self, x: &Matrix) -> Result<Array2<usize>> {
        super::apply_trees(&self.trees, x)
    }
    // Parallelize over queries. Per-row summation always follows estimator order.
    fn average(&self, x: &Matrix, outputs: usize) -> Result<Matrix> {
        check_features(x, self.n_features())?;
        let mut result = Matrix::zeros((x.nrows(), outputs));
        result
            .axis_iter_mut(Axis(0))
            .into_par_iter()
            .enumerate()
            .for_each(|(i, mut row)| {
                for t in &self.trees {
                    row += t.leaf(x.row(i)).1;
                }
                row /= self.trees.len() as f64;
            });
        Ok(result)
    }
}

impl FittedForestClassifier {
    pub fn classes(&self) -> &[usize] {
        &self.classes
    }
    pub fn predict_proba(&self, x: &Matrix) -> Result<Matrix> {
        self.average(x, self.classes.len())
    }
    pub fn predict_log_proba(&self, x: &Matrix) -> Result<Matrix> {
        Ok(self.predict_proba(x)?.mapv_into(f64::ln))
    }
    pub fn predict(&self, x: &Matrix) -> Result<Labels> {
        Ok(self
            .predict_proba(x)?
            .map_axis(Axis(1), |p| self.classes[argmax(p)]))
    }
}

impl FittedForestRegressor {
    pub fn predict(&self, x: &Matrix) -> Result<Vector> {
        Ok(self.average(x, 1)?.remove_axis(Axis(1)))
    }
}

struct Bootstrap {
    n: usize,
    draws: usize,
    distribution: Option<WeightedIndex<f64>>,
}

impl Bootstrap {
    fn counts(&self, seed: u64) -> Vector {
        let mut rng = StdRng::seed_from_u64(seed);
        let mut counts = Vector::zeros(self.n);
        for _ in 0..self.draws {
            let i = match &self.distribution {
                Some(dist) => dist.sample(&mut rng),
                None => rng.random_range(0..self.n),
            };
            counts[i] += 1.;
        }
        counts
    }

    // Replay seeds instead of retaining an n_samples × n_estimators mask.
    fn out_of_bag(
        &self,
        x: &Matrix,
        y: Target<'_>,
        trees: &[Tree],
        seeds: &[(u64, u64)],
    ) -> Result<OutOfBag> {
        let outputs = match y {
            Target::Numbers(_) => 1,
            Target::Classes(_, k, _) => k,
        };
        let mut predictions = Matrix::zeros((self.n, outputs));
        let mut counts = Labels::zeros(self.n);
        for (tree, &(seed, _)) in trees.iter().zip(seeds) {
            let drawn = self.counts(seed);
            for (i, &n) in drawn.iter().enumerate() {
                if n == 0. {
                    let mut row = predictions.row_mut(i);
                    row += tree.leaf(x.row(i)).1;
                    counts[i] += 1;
                }
            }
        }
        for (mut row, &n) in predictions.rows_mut().into_iter().zip(&counts) {
            row /= n.max(1) as f64;
        }
        let score = match y {
            Target::Numbers(values) => r2_score(values, &predictions.column(0).to_owned())?,
            Target::Classes(codes, _, _) => {
                accuracy_score(codes, &predictions.map_axis(Axis(1), argmax))?
            }
        };
        Ok(OutOfBag {
            predictions,
            counts,
            score,
        })
    }
}

fn balance(weights: &mut Vector, codes: &Labels, classes: usize, sampled: bool) -> Result<()> {
    let mut totals = vec![0.; classes];
    for (&code, &weight) in codes.iter().zip(weights.iter()) {
        totals[code] += weight;
    }
    let present = totals.iter().filter(|&&mass| mass > 0.).count();
    let total: f64 = totals.iter().sum();
    if !total.is_finite() || (!sampled && present != classes) {
        return Err("balanced class_weight needs positive weight for every class");
    }
    // Match the reference's order of operations: a different rounding of
    // the class multiplier can change the winning label in a tied leaf.
    let k = present as f64;
    for (&code, weight) in codes.iter().zip(weights) {
        if *weight > 0. {
            let mass = totals[code];
            let factor = total / (k * mass);
            *weight = if factor.is_finite() && factor > 0. {
                *weight * factor
            } else {
                // A tiny class may need a multiplier larger than f64::MAX.
                (*weight / mass) * (total / k)
            };
        }
    }
    Ok(())
}

fn train(
    x: &Matrix,
    y: Target<'_>,
    weights: &Vector,
    options: ForestOptions,
    extra: bool,
    class_weight: ForestClassWeight,
) -> Result<Forest> {
    let n = x.nrows();
    split::validate(x, y, weights, options.tree)?;
    if options.n_estimators == 0
        || (!options.bootstrap && (options.max_samples.is_some() || options.oob_score))
    {
        return Err("need at least one tree; max_samples and out-of-bag scoring require bootstrap");
    }
    let draws = options.max_samples.unwrap_or(n);
    if draws == 0 {
        return Err("max_samples must be positive");
    }
    let per_draw = options.bootstrap && class_weight == ForestClassWeight::BalancedSubsample;
    let mut balanced;
    let weights = if !per_draw
        && class_weight != ForestClassWeight::None
        && let Target::Classes(codes, k, _) = y
    {
        balanced = weights.clone();
        balance(&mut balanced, codes, k, false)?;
        crate::sample_weight::check(Some(&balanced), n, crate::sample_weight::Rules::FINITE_MASS)?;
        &balanced
    } else {
        weights
    };
    // With bootstrap, weights specify draw probabilities. Otherwise the tree
    // directly uses the original row weights, as in scikit-learn 1.10.
    let distribution = if options.bootstrap && weights.iter().any(|&v| v != weights[0]) {
        Some(WeightedIndex::new(weights).map_err(|_| "invalid bootstrap probabilities")?)
    } else {
        None
    };
    let sampling = Bootstrap {
        n,
        draws,
        distribution,
    };
    let mut rng = StdRng::seed_from_u64(options.tree.random_state);
    let seeds: Vec<(u64, u64)> = (0..options.n_estimators).map(|_| rng.random()).collect();
    let trees: Vec<_> = seeds
        .par_iter()
        .map(|&(seed, random_state)| {
            let tree = TreeOptions {
                random_state,
                ..options.tree
            };
            let mut counts;
            let w = if options.bootstrap {
                counts = sampling.counts(seed);
                // Reweight the observed counts, never the sampling distribution:
                // OOB membership must still replay the original draws.
                if per_draw && let Target::Classes(codes, k, _) = y {
                    balance(&mut counts, codes, k, true)?;
                }
                &counts
            } else {
                weights
            };
            split::grow(x, y, w, tree, extra)
        })
        .collect::<Result<_>>()?;
    let mut importance = Vector::zeros(x.ncols());
    for t in &trees {
        importance += t.feature_importances();
    }
    let total = importance.sum();
    if total > 0. {
        importance /= total;
    }
    let out_of_bag = options
        .oob_score
        .then(|| sampling.out_of_bag(x, y, &trees, &seeds))
        .transpose()?;
    Ok(Forest {
        trees,
        importance,
        out_of_bag,
    })
}

macro_rules! builders {
    ($name:ident,$target:ty,$fitted:ty) => {
        impl $name {
            pub fn new() -> Self {
                Self::default()
            }
            pub fn with_n_estimators(mut self, n: usize) -> Self {
                self.options.n_estimators = n;
                self
            }
            pub fn with_bootstrap(mut self, v: bool) -> Self {
                self.options.bootstrap = v;
                self
            }
            pub fn with_oob_score(mut self, v: bool) -> Self {
                self.options.oob_score = v;
                self
            }
            pub fn with_max_samples(mut self, n: Option<usize>) -> Self {
                self.options.max_samples = n;
                self
            }
            pub fn with_random_state(mut self, seed: u64) -> Self {
                self.options.tree.random_state = seed;
                self
            }
            pub fn with_max_depth(mut self, d: Option<usize>) -> Self {
                self.options.tree.max_depth = d;
                self
            }
            pub fn with_max_features(mut self, n: MaxFeatures) -> Self {
                self.options.tree.max_features = n;
                self
            }
            pub fn with_min_samples_split(mut self, n: usize) -> Self {
                self.options.tree.min_samples_split = n;
                self
            }
            pub fn with_min_samples_leaf(mut self, n: usize) -> Self {
                self.options.tree.min_samples_leaf = n;
                self
            }
            pub fn fit(&self, x: &Matrix, y: &$target) -> Result<$fitted> {
                self.fit_with_sample_weight(x, y, &Vector::ones(y.len()))
            }
        }
    };
}
macro_rules! classifier {
    ($name:ident,$extra:expr) => {
        builders!($name, Labels, FittedForestClassifier);
        impl Default for $name {
            fn default() -> Self {
                Self {
                    options: ForestOptions {
                        bootstrap: !$extra,
                        tree: TreeOptions {
                            max_features: MaxFeatures::Sqrt,
                            ..Default::default()
                        },
                        ..Default::default()
                    },
                    criterion: ClassificationCriterion::Gini,
                }
            }
        }
        impl $name {
            pub fn with_criterion(mut self, c: ClassificationCriterion) -> Self {
                self.criterion = c;
                self
            }
            pub fn fit_with_sample_weight(
                &self,
                x: &Matrix,
                y: &Labels,
                w: &Vector,
            ) -> Result<FittedForestClassifier> {
                self.fit_with_class_weight(x, y, w, ForestClassWeight::None)
            }

            /// Combine row weights with a population or per-bootstrap class balance.
            pub fn fit_with_class_weight(
                &self,
                x: &Matrix,
                y: &Labels,
                w: &Vector,
                class_weight: ForestClassWeight,
            ) -> Result<FittedForestClassifier> {
                let (classes, codes) = encode(y);
                let target = Target::Classes(&codes, classes.len(), self.criterion);
                let forest = train(x, target, w, self.options, $extra, class_weight)?;
                Ok(FittedForestClassifier { forest, classes })
            }
        }
    };
}
macro_rules! regressor {
    ($name:ident,$extra:expr) => {
        builders!($name, Vector, FittedForestRegressor);
        impl Default for $name {
            fn default() -> Self {
                Self {
                    options: ForestOptions {
                        bootstrap: !$extra,
                        ..Default::default()
                    },
                }
            }
        }
        impl $name {
            pub fn fit_with_sample_weight(
                &self,
                x: &Matrix,
                y: &Vector,
                w: &Vector,
            ) -> Result<FittedForestRegressor> {
                train(
                    x,
                    Target::Numbers(y),
                    w,
                    self.options,
                    $extra,
                    ForestClassWeight::None,
                )
                .map(FittedForestRegressor)
            }
        }
    };
}
classifier!(RandomForestClassifier, false);
classifier!(ExtraTreesClassifier, true);
regressor!(RandomForestRegressor, false);
regressor!(ExtraTreesRegressor, true);
