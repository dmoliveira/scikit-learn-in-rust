//! Best-first histogram boosting on numeric columns. Only training rows
//! determine the cuts, initial prediction and Newton steps. NaNs occupy a
//! dedicated bin; when none reached a split, new NaNs follow the larger
//! child (right on a tie). Infinite features are ordered observations.
mod batch;
mod bins;
mod features;
#[cfg(test)]
mod stopping;
mod tree;

use crate::{
    Array2, Axis, Labels, Matrix, Result, Vector, argmax,
    logit::{binary_loss, curvature_factor, likelihood, log_probabilities},
    mt19937::Mt19937,
    sample_weight::{self, Rules},
};
use std::{ops::Deref, sync::Arc};
pub use tree::{HistNode, HistTree};

/// The two draws used by a single histogram fit. Keep these separate when
/// replaying a fit from a shared random stream: neither is the parent seed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HistBoostingSeeds {
    /// Holdout and binning each start an independent stream at this seed.
    pub split: u32,
    /// One stream for all candidate draws across nodes, trees and classes.
    pub features: u32,
}

impl HistBoostingSeeds {
    /// Start a fresh NumPy-compatible RandomState and draw two seeds.
    pub fn from_seed(seed: u32) -> Self {
        let mut rng = Mt19937::new(seed);
        // randint(u32::MAX) excludes its upper bound; interval includes it.
        let mut draw = || rng.interval(u32::MAX as usize - 1) as u32;
        Self {
            split: draw(),
            features: draw(),
        }
    }
}

/// Shared settings for histogram classification and regression.
/// Cuts use midpoints between distinct values when they fit in `max_bins`,
/// and averaged inverse-CDF quantiles otherwise. Above 200,000 training
/// rows, all columns share one sample of that size drawn with replacement.
/// Weights determine the draw probabilities or the exact CDF, never both.
#[derive(Clone, Copy, Debug)]
pub struct HistBoostingOptions {
    pub max_iter: usize,
    pub learning_rate: f64,
    /// Maximum number of non-missing bins, from 2 to 255.
    pub max_bins: usize,
    pub max_leaf_nodes: Option<usize>,
    pub max_depth: Option<usize>,
    pub min_samples_leaf: usize,
    /// Added to the summed Hessian in both split scores and leaf steps.
    pub l2_regularization: f64,
    /// Fraction of columns sampled without replacement at each split,
    /// rounded up. Equal gains favor the first sampled column in input order.
    pub max_features: f64,
    /// None enables stopping above 10,000 samples, before weighting.
    pub early_stopping: Option<bool>,
    /// None monitors training loss instead of holding out rows.
    pub validation_fraction: Option<f64>,
    /// Stop if none of these recent iterations beats the loss just before
    /// the window by more than `tol`. Keep all fitted iterations.
    pub n_iter_no_change: usize,
    pub tol: f64,
    /// Seeds the holdout, binning sample and feature draws. Must be in `0..=u32::MAX`.
    pub random_state: u64,
}

impl Default for HistBoostingOptions {
    fn default() -> Self {
        Self {
            max_iter: 100,
            learning_rate: 0.1,
            max_bins: 255,
            max_leaf_nodes: Some(31),
            max_depth: None,
            min_samples_leaf: 20,
            l2_regularization: 0.,
            max_features: 1.,
            early_stopping: None,
            validation_fraction: Some(0.1),
            n_iter_no_change: 10,
            tol: 1e-7,
            random_state: 0,
        }
    }
}

impl HistBoostingOptions {
    fn seeds(self) -> Result<HistBoostingSeeds> {
        self.random_state
            .try_into()
            .map(HistBoostingSeeds::from_seed)
            .map_err(|_| "expected 32-bit seed")
    }

    /// Check tree and stopping settings before consuming external seeds.
    pub fn validate(self) -> Result<()> {
        if self.max_iter == 0 || self.learning_rate <= 0. || !self.learning_rate.is_finite() {
            return Err("require positive max_iter and finite positive learning_rate");
        }
        if !(2..=255).contains(&self.max_bins)
            || self.min_samples_leaf == 0
            || self.max_depth == Some(0)
            || self.max_leaf_nodes.is_some_and(|n| n < 2)
            || !(self.max_features > 0. && self.max_features <= 1.)
        {
            return Err("invalid histogram bins, leaf, depth or feature limits");
        }
        if self.l2_regularization < 0. || !self.l2_regularization.is_finite() {
            return Err("l2_regularization must be finite and nonnegative");
        }
        if self.n_iter_no_change == 0
            || self.tol < 0.
            || !self.tol.is_finite()
            || self
                .validation_fraction
                .is_some_and(|f| !(f > 0. && f < 1.))
        {
            return Err("invalid early stopping parameters");
        }
        Ok(())
    }

    // The initial loss is entry zero. A full window needs one additional
    // entry for its pivot; avoid adding one to an unbounded patience.
    fn should_stop(&self, history: &[f64]) -> bool {
        if history.len() <= self.n_iter_no_change {
            return false;
        }
        let pivot = history.len() - self.n_iter_no_change - 1;
        let cutoff = history[pivot] - self.tol;
        history[pivot + 1..].iter().all(|&loss| loss >= cutoff)
    }
}

/// Histogram gradient boosting for binary and multiclass log loss.
/// Classes are sorted by label, including labels observed only at zero
/// weight. A single observed label still uses the binary link: prediction
/// returns that label, and probabilities have two columns. NaNs learn a
/// direction at each split; without missing training values, NaNs follow
/// the larger child.
#[derive(Clone, Copy, Debug, Default)]
pub struct HistGradientBoostingClassifier {
    pub options: HistBoostingOptions,
}

/// Histogram gradient boosting for half squared error.
/// NaNs learn a direction at each split; without missing training values,
/// NaNs follow the larger child.
#[derive(Clone, Copy, Debug, Default)]
pub struct HistGradientBoostingRegressor {
    pub options: HistBoostingOptions,
}

#[derive(Debug)]
pub struct FittedHistGradientBoostingClassifier {
    model: HistBoostedTrees,
    classes: Vec<usize>,
}

#[derive(Debug)]
pub struct FittedHistGradientBoostingRegressor(HistBoostedTrees);

impl Deref for FittedHistGradientBoostingClassifier {
    type Target = HistBoostedTrees;
    fn deref(&self) -> &HistBoostedTrees {
        &self.model
    }
}

impl Deref for FittedHistGradientBoostingRegressor {
    type Target = HistBoostedTrees;
    fn deref(&self) -> &HistBoostedTrees {
        &self.0
    }
}

#[derive(Debug)]
pub struct HistBoostedTrees {
    trees: Arc<[HistTree]>,
    thresholds: Vec<Vec<f64>>,
    init: Vector,
    importance: Vector,
    /// Weighted mean loss, starting at the baseline (iteration zero).
    pub train_loss: Vec<f64>,
    /// Same convention as `train_loss`, only for a validation holdout.
    pub validation_loss: Option<Vec<f64>>,
    /// Loss monitoring was enabled, even if every stage was fitted.
    pub do_early_stopping: bool,
    /// The loss window ended the fit strictly before `max_iter`.
    pub stopped_early: bool,
}

fn check_x(x: &Matrix, width: usize) -> Result<()> {
    if x.is_empty() || x.ncols() != width {
        return Err("expected nonempty X of matching width");
    }
    Ok(())
}

fn start(n: usize, init: &Vector) -> Matrix {
    let mut scores = Matrix::zeros((n, init.len()));
    scores += init;
    scores
}

fn update(x: &Matrix, scores: &mut Matrix, trees: &[HistTree]) {
    let width = scores.ncols();
    for (row, values) in x.rows().into_iter().zip(scores.rows_mut()) {
        let raw = values.into_slice().unwrap();
        for stage in trees.chunks_exact(width) {
            for (v, tree) in raw.iter_mut().zip(stage) {
                *v += tree.leaf(row).1;
            }
        }
    }
}

impl HistBoostedTrees {
    pub fn n_iter(&self) -> usize {
        self.trees.len() / self.n_trees_per_iteration()
    }
    pub fn n_trees_per_iteration(&self) -> usize {
        self.init.len()
    }
    /// Trees are ordered by iteration, then by class.
    pub fn trees(&self) -> &[HistTree] {
        &self.trees
    }
    /// Inclusive upper bounds, excluding the final open-ended bin and NaNs.
    /// A cut is at most 1e300. Undefined interpolations between infinities
    /// yield no usable cut and are omitted.
    pub fn bin_thresholds(&self) -> &[Vec<f64>] {
        &self.thresholds
    }
    pub fn baseline(&self) -> &Vector {
        &self.init
    }
    /// Normalized sum of regularized split gains for each feature.
    pub fn feature_importances(&self) -> &Vector {
        &self.importance
    }
    /// Leaf node indices, one column per tree.
    pub fn apply(&self, x: &Matrix) -> Result<Array2<usize>> {
        check_x(x, self.thresholds.len())?;
        Ok(Array2::from_shape_fn(
            (x.nrows(), self.trees.len()),
            |(i, j)| self.trees[j].leaf(x.row(i)).0,
        ))
    }
    fn scores(&self, x: &Matrix) -> Result<Matrix> {
        check_x(x, self.thresholds.len())?;
        let mut scores = start(x.nrows(), &self.init);
        if !batch::update(x, &mut scores, &self.trees) {
            update(x, &mut scores, &self.trees);
        }
        if scores.iter().any(|v| !v.is_finite()) {
            return Err("histogram prediction overflow");
        }
        Ok(scores)
    }
    /// Regression estimates, binary log odds or multiclass logits after each stage.
    /// The iterator shares the fitted trees and owns one running score matrix.
    pub fn staged_raw_predict(&self, x: Matrix) -> Result<impl Iterator<Item = Matrix> + use<>> {
        check_x(&x, self.thresholds.len())?;
        let mut scores = start(x.nrows(), &self.init);
        let trees = Arc::clone(&self.trees);
        let width = self.n_trees_per_iteration();
        Ok((0..trees.len()).step_by(width).map(move |i| {
            update(&x, &mut scores, &trees[i..i + width]);
            scores.clone()
        }))
    }
}

impl FittedHistGradientBoostingRegressor {
    pub fn predict(&self, x: &Matrix) -> Result<Vector> {
        Ok(self.scores(x)?.remove_axis(Axis(1)))
    }
    pub fn staged_predict(&self, x: Matrix) -> Result<impl Iterator<Item = Vector> + use<>> {
        Ok(self.staged_raw_predict(x)?.map(|r| r.remove_axis(Axis(1))))
    }
}

impl FittedHistGradientBoostingClassifier {
    pub fn classes(&self) -> &[usize] {
        &self.classes
    }
    pub fn decision_function(&self, x: &Matrix) -> Result<Matrix> {
        self.scores(x)
    }
    pub fn predict_log_proba(&self, x: &Matrix) -> Result<Matrix> {
        Ok(log_probabilities(self.scores(x)?))
    }
    pub fn predict_proba(&self, x: &Matrix) -> Result<Matrix> {
        Ok(self.predict_log_proba(x)?.mapv_into(f64::exp))
    }
    pub fn predict(&self, x: &Matrix) -> Result<Labels> {
        Ok(self.scores(x)?.map_axis(Axis(1), |r| {
            self.classes[if r.len() == 1 {
                usize::from(self.classes.len() == 2 && r[0] > 0.)
            } else {
                argmax(r)
            }]
        }))
    }
    pub fn staged_predict_proba(&self, x: Matrix) -> Result<impl Iterator<Item = Matrix> + use<>> {
        Ok(self
            .staged_raw_predict(x)?
            .map(|r| log_probabilities(r).mapv_into(f64::exp)))
    }
}

#[derive(Clone, Copy)]
enum Target<'a> {
    Numbers(&'a Vector),
    Classes(&'a Labels, usize),
}

// Tree zero can consume its Newton statistics directly. Only multiclass
// boosting needs to save additional, pre-stage gradients for later trees.
struct Gradients {
    current: Vec<(f64, f64)>,
    later: Matrix,
}

fn weighted_logit(g: f64, weight: f64, scores: &Matrix, i: usize, j: usize) -> (f64, f64) {
    let q = curvature_factor(g, scores, i, j);
    (weight * g, weight * (q * (1. - q)))
}

fn weight(w: Option<&Vector>, i: usize) -> f64 {
    w.map_or(1., |v| v[i])
}

impl Target<'_> {
    fn initial(self, rows: &[usize], w: Option<&Vector>) -> Result<Vector> {
        let contributors = rows.iter().copied().filter(|&i| weight(w, i) > 0.);
        let first = contributors.clone().next().ok_or("zero training weight")?;
        let mass: f64 = contributors.clone().map(|i| weight(w, i)).sum();
        Ok(match self {
            Self::Numbers(y) => {
                // Do not subtract a zero-weight outlier: even 0 * inf is NaN.
                let origin = y[first];
                let offset: f64 = contributors
                    .map(|i| (y[i] - origin) * (weight(w, i) / mass))
                    .sum();
                Vector::from_vec(vec![origin + offset])
            }
            Self::Classes(y, k) => {
                let mut priors = Vector::zeros(k.max(2));
                for i in contributors {
                    priors[y[i]] += weight(w, i);
                }
                if k <= 2 {
                    // The binomial link uses a wider boundary than softmax.
                    let eps = 10. * f64::EPSILON;
                    let p = (priors[1] / mass).clamp(eps, 1. - eps);
                    return Ok(Vector::from_vec(vec![p.ln() - (-p).ln_1p()]));
                }
                priors.mapv_inplace(|v| (v / mass).clamp(f64::EPSILON, 1. - f64::EPSILON).ln());
                priors -= priors.sum() / k as f64;
                priors
            }
        })
    }

    // Freeze every class derivative before growing any tree of this stage.
    fn evaluate(
        self,
        rows: &[usize],
        w: Option<&Vector>,
        scores: &Matrix,
        grad: &mut Gradients,
    ) -> Result<f64> {
        let mut mass = 0.;
        let mut total = 0.;
        // Both workspaces are packed, regardless of the caller's X layout.
        let width = scores.ncols();
        let packed = scores.as_slice().unwrap();
        let mut logits = vec![0.; width];
        let later = grad.later.as_slice_mut().unwrap();
        for &i in rows {
            // The gradient workspace starts at zero and weights never change.
            let wi = weight(w, i);
            if wi == 0. {
                continue;
            }
            let loss = match self {
                Self::Numbers(y) => {
                    let g = packed[i] - y[i];
                    grad.current[i] = (wi * g, wi);
                    0.5 * g * g
                }
                Self::Classes(y, 1 | 2) => {
                    // A correct but infinite binary margin has zero log loss;
                    // reject the overflow before the stable loss can mask it.
                    if !packed[i].is_finite() {
                        return Err("histogram logit overflow");
                    }
                    let (loss, g) = binary_loss(packed[i], y[i]);
                    grad.current[i] = weighted_logit(g, wi, scores, i, 0);
                    loss
                }
                Self::Classes(y, k) => {
                    logits.copy_from_slice(&packed[i * k..(i + 1) * k]);
                    if logits.iter().any(|v| !v.is_finite()) {
                        return Err("histogram logit overflow");
                    }
                    let loss = likelihood(&mut logits, y[i]);
                    grad.current[i] = weighted_logit(logits[0], wi, scores, i, 0);
                    later[i * (k - 1)..(i + 1) * (k - 1)].copy_from_slice(&logits[1..]);
                    loss
                }
            };
            total += wi * loss;
            mass += wi;
        }
        if mass == 0. {
            return Err("zero weight in histogram loss");
        }
        let mean = total / mass;
        if !mean.is_finite() {
            return Err("histogram loss overflow");
        }
        Ok(mean)
    }
}

fn train(
    x: &Matrix,
    y: Target<'_>,
    weights: Option<&Vector>,
    cfg: HistBoostingOptions,
    seeds: HistBoostingSeeds,
) -> Result<HistBoostedTrees> {
    cfg.validate()?;
    check_x(x, x.ncols())?;
    sample_weight::check(weights, x.nrows(), Rules::FINITE_MASS)?;
    // Stratification and min_samples_leaf count observations. Cuts, losses
    // and Newton statistics use their weights instead.
    let mut rows: Vec<_> = (0..x.nrows()).collect();
    let stopping = cfg.early_stopping.unwrap_or(rows.len() > 10_000);
    let held = if stopping && let Some(fraction) = cfg.validation_fraction {
        let classes = match y {
            Target::Classes(labels, k) => Some((labels, k)),
            Target::Numbers(_) => None,
        };
        crate::holdout::split(&mut rows, classes, fraction, &mut Mt19937::new(seeds.split))?
    } else {
        Vec::new()
    };
    let init = y.initial(&rows, weights)?;
    // Release the sorting and resampling scratch before allocating scores.
    let bins = bins::Bins::fit(x, weights, &rows, cfg.max_bins, seeds.split)?;
    let mut scores = start(x.nrows(), &init);
    let mut grad = Gradients {
        current: vec![(0., 0.); x.nrows()],
        later: Matrix::zeros((x.nrows(), init.len() - 1)),
    };
    let mut train_loss = vec![y.evaluate(&rows, weights, &scores, &mut grad)?];
    let mut validation_loss = if held.is_empty() {
        None
    } else {
        Some(vec![y.evaluate(&held, weights, &scores, &mut grad)?])
    };
    let mut trees = Vec::new();
    let mut features = features::Features::new(x.ncols(), cfg.max_features, seeds.features);
    let mut importance = Vector::zeros(x.ncols());
    let mut stopped_early = false;
    for iter in 0..cfg.max_iter {
        let first = trees.len();
        for j in 0..init.len() {
            if j > 0 {
                let col = grad.later.column(j - 1);
                for &i in &rows {
                    grad.current[i] = weighted_logit(col[i], weight(weights, i), &scores, i, j);
                }
            }
            let tree = tree::grow(&bins, &rows, &grad.current, cfg, &mut features)?;
            for node in tree.nodes() {
                if let HistNode::Split { feature, gain, .. } = node {
                    importance[*feature] += *gain;
                }
            }
            trees.push(tree);
        }
        update(x, &mut scores, &trees[first..]);
        train_loss.push(y.evaluate(&rows, weights, &scores, &mut grad)?);
        if let Some(loss) = &mut validation_loss {
            loss.push(y.evaluate(&held, weights, &scores, &mut grad)?);
        }
        // Monitor validation when present. Keep the entire triggering stage.
        let history = validation_loss.as_ref().unwrap_or(&train_loss);
        if stopping && cfg.should_stop(history) {
            stopped_early = iter + 1 < cfg.max_iter;
            break;
        }
    }
    let total = importance.sum();
    if !total.is_finite() {
        return Err("histogram gain sum overflow");
    }
    if total > 0. {
        importance /= total;
    }
    Ok(HistBoostedTrees {
        trees: trees.into(),
        thresholds: bins.thresholds,
        init,
        importance,
        train_loss,
        validation_loss,
        do_early_stopping: stopping,
        stopped_early,
    })
}

macro_rules! builders {
    ($name:ident, $target:ty, $fitted:ty) => {
        impl $name {
            pub fn new() -> Self {
                Self::default()
            }
            pub fn with_max_iter(mut self, n: usize) -> Self {
                self.options.max_iter = n;
                self
            }
            pub fn with_learning_rate(mut self, v: f64) -> Self {
                self.options.learning_rate = v;
                self
            }
            pub fn with_max_bins(mut self, n: usize) -> Self {
                self.options.max_bins = n;
                self
            }
            pub fn with_max_leaf_nodes(mut self, n: Option<usize>) -> Self {
                self.options.max_leaf_nodes = n;
                self
            }
            pub fn with_max_depth(mut self, n: Option<usize>) -> Self {
                self.options.max_depth = n;
                self
            }
            pub fn with_min_samples_leaf(mut self, n: usize) -> Self {
                self.options.min_samples_leaf = n;
                self
            }
            pub fn with_l2_regularization(mut self, v: f64) -> Self {
                self.options.l2_regularization = v;
                self
            }
            pub fn with_max_features(mut self, v: f64) -> Self {
                self.options.max_features = v;
                self
            }
            pub fn with_early_stopping(mut self, enabled: bool) -> Self {
                self.options.early_stopping = Some(enabled);
                self
            }
            pub fn with_validation_fraction(mut self, v: Option<f64>) -> Self {
                self.options.validation_fraction = v;
                self
            }
            pub fn with_n_iter_no_change(mut self, n: usize) -> Self {
                self.options.n_iter_no_change = n;
                self
            }
            pub fn with_tol(mut self, v: f64) -> Self {
                self.options.tol = v;
                self
            }
            pub fn with_random_state(mut self, seed: u64) -> Self {
                self.options.random_state = seed;
                self
            }
            pub fn fit(&self, x: &Matrix, y: &$target) -> Result<$fitted> {
                self.fit_with_seeds(x, y, None, self.options.seeds()?)
            }
            pub fn fit_with_sample_weight(
                &self,
                x: &Matrix,
                y: &$target,
                w: &Vector,
            ) -> Result<$fitted> {
                self.fit_with_seeds(x, y, Some(w), self.options.seeds()?)
            }
        }
    };
}
builders!(
    HistGradientBoostingClassifier,
    Labels,
    FittedHistGradientBoostingClassifier
);
builders!(
    HistGradientBoostingRegressor,
    Vector,
    FittedHistGradientBoostingRegressor
);

impl HistGradientBoostingClassifier {
    /// Fit with two draws from an external stream in place of `options.random_state`.
    pub fn fit_with_seeds(
        &self,
        x: &Matrix,
        y: &Labels,
        weights: Option<&Vector>,
        seeds: HistBoostingSeeds,
    ) -> Result<FittedHistGradientBoostingClassifier> {
        if y.len() != x.nrows() {
            return Err("expected one label and weight per sample");
        }
        let mut classes = y.to_vec();
        classes.sort_unstable();
        classes.dedup();
        classes.shrink_to_fit();
        if classes.is_empty() {
            return Err("expected at least one class");
        }
        let codes = y.mapv(|v| classes.binary_search(&v).unwrap());
        let model = train(
            x,
            Target::Classes(&codes, classes.len()),
            weights,
            self.options,
            seeds,
        )?;
        Ok(FittedHistGradientBoostingClassifier { model, classes })
    }
}

impl HistGradientBoostingRegressor {
    /// Fit with two draws from an external stream in place of `options.random_state`.
    pub fn fit_with_seeds(
        &self,
        x: &Matrix,
        y: &Vector,
        weights: Option<&Vector>,
        seeds: HistBoostingSeeds,
    ) -> Result<FittedHistGradientBoostingRegressor> {
        if y.len() != x.nrows() || y.iter().any(|v| !v.is_finite()) {
            return Err("expected one finite target per sample");
        }
        train(x, Target::Numbers(y), weights, self.options, seeds)
            .map(FittedHistGradientBoostingRegressor)
    }
}
