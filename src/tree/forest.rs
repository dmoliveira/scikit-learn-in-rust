use super::{
    ClassificationCriterion, MaxFeatures, Node, Tree, TreeOptions, check_features, encode,
    multiple::row_weights,
    split::{self, ClassTargets, Multiple, Objective, Target},
};
use crate::{
    Array2, Axis, Labels, Matrix, Result, Vector, argmax,
    csr::Features,
    impute::Mean,
    metrics::native::{accuracy_score, r2_score},
    reduction::column_sums,
    sample_weight::{self, Rules},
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
mod multiple;
pub use multiple::{MultiForestClassifier, MultiForestRegressor};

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
    /// If true, nonzero sample weights may share either sign: only their
    /// ratios determine the draw probabilities. Otherwise trees use the
    /// weights directly and require nonnegative values.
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
/// Multi-output classifiers concatenate columns in vocabulary order. Their
/// score is exact row accuracy. Regressors average R² over the outputs.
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

// A finite leaf mean can have an unrepresentable sum. Revisit only the
// affected output, keeping ordinary predictions in their original order.
#[cold]
pub(crate) fn exact_leaf_mean(values: impl ExactSizeIterator<Item = f64>) -> f64 {
    let n = values.len();
    let mut mean = Mean::EMPTY;
    for v in values {
        mean.observe(v);
    }
    mean.finish(n)
}

// Keep independent paths in flight even when the first row reaches a leaf.
// A finished lane keeps its leaf id until the whole group is ready to vote.
fn add_votes(tree: &Tree, queries: &[f64], p: usize, scores: &mut [f64], outputs: usize) {
    const LANES: usize = 8;
    for (rows, dst) in queries
        .chunks(LANES * p)
        .zip(scores.chunks_mut(LANES * outputs))
    {
        let mut ids = [0; LANES];
        if rows.len() == LANES * p {
            loop {
                let mut advanced = false;
                for (i, id) in ids.iter_mut().enumerate() {
                    if let Node::Split {
                        feature,
                        threshold,
                        missing_left,
                        right,
                    } = tree.nodes[*id]
                    {
                        let left = super::raw_left(rows[i * p + feature], threshold, missing_left);
                        *id = if left { *id + 1 } else { right };
                        advanced = true;
                    }
                }
                if !advanced {
                    break;
                }
            }
        }
        for ((row, score), id) in rows
            .chunks_exact(p)
            .zip(dst.chunks_exact_mut(outputs))
            .zip(ids)
        {
            let (_, values) = tree.leaf_from(row.into(), id);
            for (v, &w) in score.iter_mut().zip(values) {
                *v += w;
            }
        }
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

    pub fn apply<'a>(&self, x: impl Into<Features<'a>>) -> Result<Array2<usize>> {
        super::apply_trees(&self.trees, x.into())
    }
    // Walk one tree over a block of queries while its upper nodes are hot.
    // Blocks are independent; each prediction still sums in estimator order.
    fn average(&self, x: Features<'_>, outputs: usize) -> Result<Matrix> {
        const BLOCK: usize = 512;
        check_features(x, self.n_features())?;
        let (n, p) = x.shape();
        let mut result = Matrix::zeros((n, outputs));
        result
            .as_slice_mut()
            .unwrap()
            .par_chunks_mut(BLOCK * outputs)
            .enumerate()
            .for_each(|(block, scores)| {
                if let Features::Dense(a) = x
                    && let Some(data) = a.as_slice()
                {
                    let first = block * BLOCK * p;
                    let queries = &data[first..first + scores.len() / outputs * p];
                    for t in &self.trees {
                        add_votes(t, queries, p, scores, outputs);
                    }
                } else {
                    for t in &self.trees {
                        for (i, row) in scores.chunks_exact_mut(outputs).enumerate() {
                            let (_, values) = t.leaf_at(x, block * BLOCK + i);
                            for (dst, &v) in row.iter_mut().zip(values) {
                                *dst += v;
                            }
                        }
                    }
                }
                for (k, v) in scores.iter_mut().enumerate() {
                    if v.is_finite() {
                        *v /= self.trees.len() as f64;
                    } else {
                        let i = block * BLOCK + k / outputs;
                        let j = k % outputs;
                        *v = exact_leaf_mean(self.trees.iter().map(|t| t.leaf_at(x, i).1[j]));
                    }
                }
            });
        Ok(result)
    }
}

impl FittedForestClassifier {
    pub fn classes(&self) -> &[usize] {
        &self.classes
    }
    pub fn predict_proba<'a>(&self, x: impl Into<Features<'a>>) -> Result<Matrix> {
        self.average(x.into(), self.classes.len())
    }
    pub fn predict_log_proba<'a>(&self, x: impl Into<Features<'a>>) -> Result<Matrix> {
        Ok(self.predict_proba(x)?.mapv_into(f64::ln))
    }
    pub fn predict<'a>(&self, x: impl Into<Features<'a>>) -> Result<Labels> {
        Ok(self
            .predict_proba(x)?
            .map_axis(Axis(1), |p| self.classes[argmax(p)]))
    }
}

impl FittedForestRegressor {
    pub fn predict<'a>(&self, x: impl Into<Features<'a>>) -> Result<Vector> {
        Ok(self.average(x.into(), 1)?.remove_axis(Axis(1)))
    }
}

struct Bootstrap {
    n: usize,
    draws: usize,
    distribution: Option<WeightedIndex<f64>>,
}

impl Bootstrap {
    fn distribution(weights: &Vector, mass: f64) -> Result<Option<WeightedIndex<f64>>> {
        if weights.iter().all(|&v| v == weights[0]) {
            return Ok(None);
        }
        // After the sign check, |wᵢ| / Σ|w| = wᵢ / Σw. Feed magnitudes
        // directly to the sampler without a second row-sized buffer.
        let values = weights.iter().map(|v| v.abs());
        let mass = mass.abs();
        let dist = if mass.is_subnormal() || mass > f64::MAX / 2. {
            // The sampler sums in row order, which can overflow even if
            // the checked reduction was finite. A subnormal total has the
            // opposite problem: too few distinct draw positions.
            WeightedIndex::new(values.map(|v| v / mass))
        } else {
            WeightedIndex::new(values)
        };
        dist.map(Some)
            .map_err(|_| "invalid bootstrap probabilities")
    }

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
        x: Features<'_>,
        y: impl ForestTarget,
        trees: &[Tree],
        seeds: &[(u64, u64)],
    ) -> Result<OutOfBag> {
        let mut predictions = Matrix::zeros((self.n, y.width()));
        let mut counts = Labels::zeros(self.n);
        for (tree, &(seed, _)) in trees.iter().zip(seeds) {
            let drawn = self.counts(seed);
            for (i, &n) in drawn.iter().enumerate() {
                if n == 0. {
                    let mut row = predictions.row_mut(i);
                    row += tree.leaf_at(x, i).1;
                    counts[i] += 1;
                }
            }
        }
        let mut overflow = Vec::new();
        for ((i, j), v) in predictions.indexed_iter_mut() {
            if v.is_finite() {
                *v /= counts[i].max(1) as f64;
            } else {
                overflow.push(((i, j), Mean::EMPTY));
            }
        }
        if !overflow.is_empty() {
            // Replay each draw just once more, even when many rows overflow.
            // A row must use only the trees that left it out of their sample.
            for (tree, &(seed, _)) in trees.iter().zip(seeds) {
                let drawn = self.counts(seed);
                for (index, mean) in &mut overflow {
                    let (i, j) = *index;
                    if drawn[i] == 0. {
                        mean.observe(tree.leaf_at(x, i).1[j]);
                    }
                }
            }
            for ((i, j), mean) in overflow {
                predictions[[i, j]] = mean.finish(counts[i]);
            }
        }
        let score = y.score(&predictions)?;
        Ok(OutOfBag {
            predictions,
            counts,
            score,
        })
    }
}

trait ForestTarget: Objective {
    fn width(self) -> usize;
    fn score(self, predictions: &Matrix) -> Result<f64>;
    fn balance(self, weights: &mut Vector, sampled: bool) -> Result<()>;
}

impl ForestTarget for Target<'_> {
    fn width(self) -> usize {
        match self {
            Self::Numbers(_) => 1,
            Self::Classes(_, k, _) => k,
        }
    }
    fn score(self, predictions: &Matrix) -> Result<f64> {
        match self {
            Self::Numbers(values) => r2_score(values, &predictions.column(0).to_owned()),
            Self::Classes(codes, _, _) => {
                accuracy_score(codes, &predictions.map_axis(Axis(1), argmax))
            }
        }
    }
    fn balance(self, weights: &mut Vector, sampled: bool) -> Result<()> {
        let Self::Classes(codes, k, _) = self else {
            return Err("class_weight requires class labels");
        };
        balance(weights, codes, k, sampled)
    }
}

// NumPy sums the logical vector in buffers. A one-ULP change can cost a
// whole draw when truncating a fractional max_samples at an integer.
pub(crate) fn population_sum(weights: ndarray::ArrayView1<'_, f64>) -> f64 {
    weights
        .axis_chunks_iter(Axis(0), 8192)
        .map(|block| column_sums(block, |w| [w])[0])
        .sum()
}

fn balance_scale(totals: &[f64], sampled: bool) -> Result<(f64, f64)> {
    let present = totals.iter().filter(|&&mass| mass > 0.).count();
    let total = if sampled {
        totals.iter().sum()
    } else {
        population_sum(totals.into())
    };
    if !total.is_finite() || present == 0 || (!sampled && present != totals.len()) {
        return Err("balanced class_weight needs positive weight for every class");
    }
    Ok((total, present as f64))
}

fn balance(weights: &mut Vector, codes: &Labels, classes: usize, sampled: bool) -> Result<()> {
    let mut totals = vec![0.; classes];
    for (&code, &weight) in codes.iter().zip(weights.iter()) {
        totals[code] += weight;
    }
    // Match the reference's order of operations: a different rounding of
    // the class multiplier can change the winning label in a tied leaf.
    let (total, k) = balance_scale(&totals, sampled)?;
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
    x: Features<'_>,
    y: impl ForestTarget,
    weights: &Vector,
    options: ForestOptions,
    extra: bool,
    class_weight: ForestClassWeight,
    fraction: Option<f64>,
) -> Result<(Forest, usize)> {
    let (n, p) = x.shape();
    let rules = if options.bootstrap {
        Rules::COMMON_SIGN
    } else {
        Rules::FINITE_MASS
    };
    let mass = split::validate(x, y, weights, options.tree, rules)?;
    if options.n_estimators == 0
        || (!options.bootstrap
            && (options.max_samples.is_some() || fraction.is_some() || options.oob_score))
    {
        return Err("need at least one tree; max_samples and out-of-bag scoring require bootstrap");
    }
    if fraction.is_some_and(|f| !(f > 0. && f <= 1.) || options.max_samples.is_some()) {
        return Err("expected a fraction in (0, 1] instead of an integer max_samples");
    }
    if options.max_samples == Some(0) {
        return Err("max_samples must be positive");
    }
    // The tree table is wider than the corresponding table of seed pairs.
    super::check_tree_count(options.n_estimators, 1)?;
    let per_draw = options.bootstrap && class_weight == ForestClassWeight::BalancedSubsample;
    let mut balanced;
    let mut sampling_mass = mass;
    let weights = if !per_draw && class_weight != ForestClassWeight::None {
        // Global balancing preserves a common sign: both the total and
        // each represented class mass change sign together.
        balanced = weights.mapv(f64::abs);
        y.balance(&mut balanced, false)?;
        sampling_mass = sample_weight::check(Some(&balanced), n, Rules::FINITE_MASS)?;
        &balanced
    } else {
        weights
    };
    // The count uses the signed total, after any global class adjustment.
    // A negative total always hits the one-draw minimum. The default
    // (one draw per row) is therefore distinct from the fraction 1.0.
    let draws = match fraction {
        None => options.max_samples.unwrap_or(n),
        Some(_) if mass < 0. => 1,
        Some(f) => {
            let count = f * population_sum(weights.view());
            if count >= usize::MAX as f64 {
                return Err("fractional bootstrap sample count overflow");
            }
            (count as usize).max(1)
        }
    };
    // With bootstrap, weights specify draw probabilities. Otherwise the tree
    // directly uses the original row weights, as in scikit-learn 1.10.
    let distribution = if options.bootstrap {
        Bootstrap::distribution(weights, sampling_mass)?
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
    let training = split::Training::new(x);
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
                if per_draw {
                    y.balance(&mut counts, true)?;
                }
                &counts
            } else {
                weights
            };
            split::grow(&training, y, w, tree, extra)
        })
        .collect::<Result<_>>()?;
    drop(training);
    let mut importance = Vector::zeros(p);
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
    let forest = Forest {
        trees,
        importance,
        out_of_bag,
    };
    Ok((forest, draws))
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
            /// Grow each tree best-first up to the specified leaf count.
            pub fn with_max_leaf_nodes(mut self, limit: Option<usize>) -> Self {
                self.options.tree.max_leaf_nodes = limit;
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
            /// Require this fraction of each tree's weight after sampling
            /// and any class balancing in every leaf.
            pub fn with_min_weight_fraction_leaf(mut self, fraction: f64) -> Self {
                self.options.tree.min_weight_fraction_leaf = fraction;
                self
            }
            /// Prune each tree using its own total weight after sampling and balancing.
            pub fn with_ccp_alpha(mut self, alpha: f64) -> Self {
                self.options.tree.ccp_alpha = alpha;
                self
            }
            pub fn fit<'a>(&self, x: impl Into<Features<'a>>, y: &$target) -> Result<$fitted> {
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
            /// Share each bootstrap draw and partition across target columns.
            pub fn fit_multiple<'a>(
                &self,
                x: impl Into<Features<'a>>,
                y: &Array2<usize>,
                weights: Option<&Vector>,
            ) -> Result<MultiForestClassifier> {
                let w = row_weights(y.nrows(), weights);
                self.fit_multiple_with_sampling(x, y, &w, ForestClassWeight::None, None)
                    .map(|(model, _)| model)
            }

            /// Combine row weights with the product of per-output class factors.
            /// Return the fitted model and the number of draws per tree.
            pub fn fit_multiple_with_sampling<'a>(
                &self,
                x: impl Into<Features<'a>>,
                y: &Array2<usize>,
                w: &Vector,
                class_weight: ForestClassWeight,
                fraction: Option<f64>,
            ) -> Result<(MultiForestClassifier, usize)> {
                let labels = ClassTargets::encode(y)?;
                let target = Multiple::Classes(&labels, self.criterion);
                let (forest, draws) = train(
                    x.into(),
                    target,
                    w,
                    self.options,
                    $extra,
                    class_weight,
                    fraction,
                )?;
                Ok((
                    MultiForestClassifier {
                        forest,
                        classes: labels.classes,
                    },
                    draws,
                ))
            }
            pub fn fit_with_sample_weight<'a>(
                &self,
                x: impl Into<Features<'a>>,
                y: &Labels,
                w: &Vector,
            ) -> Result<FittedForestClassifier> {
                self.fit_with_class_weight(x, y, w, ForestClassWeight::None)
            }

            /// Combine row weights with a population or per-bootstrap class balance.
            pub fn fit_with_class_weight<'a>(
                &self,
                x: impl Into<Features<'a>>,
                y: &Labels,
                w: &Vector,
                class_weight: ForestClassWeight,
            ) -> Result<FittedForestClassifier> {
                self.fit_with_sampling(x, y, w, class_weight, None)
                    .map(|(fit, _)| fit)
            }

            /// Fit and return the number of rows drawn per tree (all rows without
            /// bootstrap). A fraction in (0, 1] replaces an unset `max_samples`
            /// and multiplies the signed mass after global class balancing.
            /// Truncate to an integer with a minimum of one draw.
            pub fn fit_with_sampling<'a>(
                &self,
                x: impl Into<Features<'a>>,
                y: &Labels,
                w: &Vector,
                class_weight: ForestClassWeight,
                fraction: Option<f64>,
            ) -> Result<(FittedForestClassifier, usize)> {
                let (classes, codes) = encode(y);
                let target = Target::Classes(&codes, classes.len(), self.criterion);
                let (forest, draws) = train(
                    x.into(),
                    target,
                    w,
                    self.options,
                    $extra,
                    class_weight,
                    fraction,
                )?;
                Ok((FittedForestClassifier { forest, classes }, draws))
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
            /// Split on the mean squared error across target columns.
            pub fn fit_multiple<'a>(
                &self,
                x: impl Into<Features<'a>>,
                y: &Matrix,
                weights: Option<&Vector>,
            ) -> Result<MultiForestRegressor> {
                let w = row_weights(y.nrows(), weights);
                self.fit_multiple_with_sampling(x, y, &w, None)
                    .map(|(model, _)| model)
            }

            /// As in `fit_with_sampling`, with one response column per output.
            pub fn fit_multiple_with_sampling<'a>(
                &self,
                x: impl Into<Features<'a>>,
                y: &Matrix,
                w: &Vector,
                fraction: Option<f64>,
            ) -> Result<(MultiForestRegressor, usize)> {
                let (forest, draws) = train(
                    x.into(),
                    Multiple::Numbers(y),
                    w,
                    self.options,
                    $extra,
                    ForestClassWeight::None,
                    fraction,
                )?;
                Ok((
                    MultiForestRegressor {
                        forest,
                        outputs: y.ncols(),
                    },
                    draws,
                ))
            }

            pub fn fit_with_sample_weight<'a>(
                &self,
                x: impl Into<Features<'a>>,
                y: &Vector,
                w: &Vector,
            ) -> Result<FittedForestRegressor> {
                self.fit_with_sampling(x, y, w, None).map(|(fit, _)| fit)
            }

            /// Fit and return the number of rows drawn per tree (all rows without
            /// bootstrap). A fraction in (0, 1] replaces an unset `max_samples`
            /// and multiplies the signed weight sum, with a minimum of one draw.
            pub fn fit_with_sampling<'a>(
                &self,
                x: impl Into<Features<'a>>,
                y: &Vector,
                w: &Vector,
                fraction: Option<f64>,
            ) -> Result<(FittedForestRegressor, usize)> {
                train(
                    x.into(),
                    Target::Numbers(y),
                    w,
                    self.options,
                    $extra,
                    ForestClassWeight::None,
                    fraction,
                )
                .map(|(forest, draws)| (FittedForestRegressor(forest), draws))
            }
        }
    };
}
classifier!(RandomForestClassifier, false);
classifier!(ExtraTreesClassifier, true);
regressor!(RandomForestRegressor, false);
regressor!(ExtraTreesRegressor, true);
