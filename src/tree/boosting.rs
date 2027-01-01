//! Stagewise CART on negative gradients. Use the same pre-stage scores for
//! every class, then apply the Newton step inside each fitted leaf.
use super::{
    MaxFeatures, Node, Tree, TreeOptions, apply_trees, check_features, encode,
    split::{self, Target},
};
use crate::{
    Array2, Axis, Labels, Matrix, Result, Vector, argmax,
    csr::Features,
    logit::{likelihood, log_probabilities},
};
use rand::{Rng, SeedableRng, rngs::StdRng, seq::index};
use rayon::prelude::*;
use std::{ops::Deref, sync::Arc};

#[cfg(feature = "serde")]
mod checkpoint;

#[derive(Clone, Copy, Debug)]
pub struct BoostingOptions {
    pub tree: TreeOptions,
    pub n_estimators: usize,
    pub learning_rate: f64,
    /// Fraction of rows drawn without replacement at each stage.
    pub subsample: f64,
    /// Start at zero instead of the weighted mean or log prior.
    pub init_zero: bool,
}

impl Default for BoostingOptions {
    fn default() -> Self {
        Self {
            tree: TreeOptions {
                max_depth: Some(3),
                ..Default::default()
            },
            n_estimators: 100,
            learning_rate: 0.1,
            subsample: 1.,
            init_zero: false,
        }
    }
}

/// Binomial or multinomial gradient boosting with log loss.
#[derive(Clone, Copy, Debug, Default)]
pub struct GradientBoostingClassifier {
    pub options: BoostingOptions,
}

/// Regression objective for [`GradientBoostingRegressor::fit_with_loss`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum BoostingRegressionLoss {
    #[default]
    SquaredError,
    AbsoluteError,
    /// Pinball loss at a probability strictly between zero and one.
    Quantile(f64),
}

impl BoostingRegressionLoss {
    fn quantile(self) -> Result<Option<f64>> {
        match self {
            Self::SquaredError => Ok(None),
            Self::AbsoluteError => Ok(Some(0.5)),
            Self::Quantile(q) if q > 0. && q < 1. => Ok(Some(q)),
            _ => Err("quantile must be strictly between zero and one"),
        }
    }
}

/// Gradient boosting with squared error by default.
#[derive(Clone, Copy, Debug, Default)]
pub struct GradientBoostingRegressor {
    pub options: BoostingOptions,
}

#[derive(Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct FittedGradientBoostingClassifier {
    model: BoostedTrees,
    classes: Vec<usize>,
}
#[derive(Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct FittedGradientBoostingRegressor(BoostedTrees);

impl Deref for FittedGradientBoostingClassifier {
    type Target = BoostedTrees;
    fn deref(&self) -> &BoostedTrees {
        &self.model
    }
}
impl Deref for FittedGradientBoostingRegressor {
    type Target = BoostedTrees;
    fn deref(&self) -> &BoostedTrees {
        &self.0
    }
}

#[derive(Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct BoostedTrees {
    #[cfg_attr(feature = "serde", serde(serialize_with = "checkpoint::trees"))]
    trees: Arc<[Tree]>,
    init: Vector,
    rate: f64,
    importance: Vector,
    /// Weighted in-bag loss after each stage.
    pub train_score: Vector,
    /// Per-stage held-out loss and decrease, when subsample < 1.
    pub oob: Option<(Vector, Vector)>,
}

fn update(x: Features<'_>, scores: &mut Matrix, trees: &[Tree], rate: f64) {
    scores
        .axis_iter_mut(Axis(0))
        .into_par_iter()
        .with_min_len(256)
        .enumerate()
        .for_each(|(i, mut row)| {
            let width = row.len();
            for stage in trees.chunks_exact(width) {
                for (v, t) in row.iter_mut().zip(stage) {
                    *v += rate * t.leaf_at(x, i).1[0];
                }
            }
        });
}

/// Incremental inference keeps one running score matrix, shared trees and
/// the query rows. Snapshots are independent, even after the iterator advances.
pub struct BoostingStages<X = Matrix> {
    x: X,
    raw: Matrix,
    trees: Arc<[Tree]>,
    offset: usize,
    rate: f64,
}
impl<X> Iterator for BoostingStages<X>
where
    for<'a> &'a X: Into<Features<'a>>,
{
    type Item = Matrix;
    fn next(&mut self) -> Option<Matrix> {
        let end = self.offset + self.raw.ncols();
        let stage = self.trees.get(self.offset..end)?;
        update((&self.x).into(), &mut self.raw, stage, self.rate);
        self.offset = end;
        Some(self.raw.clone())
    }
}

fn starting_scores(n: usize, init: &Vector) -> Matrix {
    let mut raw = Matrix::zeros((n, init.len()));
    raw += init;
    raw
}

impl BoostedTrees {
    pub fn trees(&self) -> &[Tree] {
        &self.trees
    }
    pub fn n_trees_per_iteration(&self) -> usize {
        self.init.len()
    }
    pub fn feature_importances(&self) -> &Vector {
        &self.importance
    }
    /// One column per tree, ordered first by stage and then by class.
    pub fn apply<'a>(&self, x: impl Into<Features<'a>>) -> Result<Array2<usize>> {
        apply_trees(&self.trees, x.into())
    }
    fn start(&self, x: Features<'_>) -> Result<Matrix> {
        check_features(x, self.importance.len())?;
        Ok(starting_scores(x.shape().0, &self.init))
    }
    fn scores(&self, x: Features<'_>) -> Result<Matrix> {
        let mut raw = self.start(x)?;
        update(x, &mut raw, &self.trees, self.rate);
        Ok(raw)
    }
    /// Regression predictions, binary log odds, or multiclass logits.
    /// The iterator owns the dense or CSR query and shares the fitted trees.
    /// It can outlive the model.
    ///
    /// ```
    /// use sklearn_rust::{array, csr::CsrMatrix, ensemble::GradientBoostingRegressor};
    /// let x = CsrMatrix::new((3, 1), vec![0, 0, 0, 1], vec![0], vec![2.])?;
    /// let fit = GradientBoostingRegressor::new()
    ///     .with_n_estimators(2).with_learning_rate(0.5)
    ///     .fit(&x, &array![0., 0., 3.])?;
    /// let mut stages = fit.staged_raw_predict(x)?;
    /// drop(fit);
    /// assert_eq!(stages.next().unwrap(), array![[0.5], [0.5], [2.]]);
    /// assert_eq!(stages.next().unwrap(), array![[0.25], [0.25], [2.5]]);
    /// # Ok::<(), sklearn_rust::Error>(())
    /// ```
    pub fn staged_raw_predict<X>(&self, x: X) -> Result<BoostingStages<X>>
    where
        for<'a> &'a X: Into<Features<'a>>,
    {
        Ok(BoostingStages {
            raw: self.start((&x).into())?,
            x,
            trees: self.trees.clone(),
            offset: 0,
            rate: self.rate,
        })
    }
}

impl FittedGradientBoostingClassifier {
    pub fn classes(&self) -> &[usize] {
        &self.classes
    }
    pub fn decision_function<'a>(&self, x: impl Into<Features<'a>>) -> Result<Matrix> {
        self.scores(x.into())
    }
    pub fn predict_log_proba<'a>(&self, x: impl Into<Features<'a>>) -> Result<Matrix> {
        Ok(log_probabilities(self.scores(x.into())?))
    }
    pub fn predict_proba<'a>(&self, x: impl Into<Features<'a>>) -> Result<Matrix> {
        Ok(self.predict_log_proba(x)?.mapv_into(f64::exp))
    }
    pub fn predict<'a>(&self, x: impl Into<Features<'a>>) -> Result<Labels> {
        Ok(self.scores(x.into())?.map_axis(Axis(1), |r| {
            self.classes[if r.len() == 1 {
                usize::from(r[0] >= 0.)
            } else {
                argmax(r)
            }]
        }))
    }
    pub fn staged_predict_proba<X>(&self, x: X) -> Result<impl Iterator<Item = Matrix> + use<X>>
    where
        for<'a> &'a X: Into<Features<'a>>,
    {
        Ok(self
            .staged_raw_predict(x)?
            .map(|raw| log_probabilities(raw).mapv_into(f64::exp)))
    }
}

impl FittedGradientBoostingRegressor {
    pub fn predict<'a>(&self, x: impl Into<Features<'a>>) -> Result<Vector> {
        Ok(self.scores(x.into())?.remove_axis(Axis(1)))
    }
    pub fn staged_predict<X>(&self, x: X) -> Result<impl Iterator<Item = Vector> + use<X>>
    where
        for<'a> &'a X: Into<Features<'a>>,
    {
        Ok(self
            .staged_raw_predict(x)?
            .map(|raw| raw.remove_axis(Axis(1))))
    }
}

fn initial(y: Target<'_>, w: &Vector) -> Result<Vector> {
    let mass = w.sum();
    match y {
        Target::Numbers(values) => {
            let base = values[w.iter().position(|v| *v > 0.).unwrap()];
            let offset = values
                .iter()
                .zip(w)
                .filter(|&(_, v)| *v > 0.)
                .map(|(&y, &weight)| (y - base) * (weight / mass))
                .sum::<f64>();
            Ok(Vector::from_vec(vec![base + offset]))
        }
        Target::Classes(codes, k, _) => {
            let mut priors = Vector::zeros(k);
            for (&label, &weight) in codes.iter().zip(w) {
                priors[label] += weight;
            }
            if priors.iter().filter(|&&v| v > 0.).count() < 2 {
                return Err("expected at least two classes with positive weight");
            }
            priors.mapv_inplace(|v| (v / mass).clamp(f64::EPSILON, 1. - f64::EPSILON).ln());
            if k == 2 {
                return Ok(Vector::from_vec(vec![priors[1] - priors[0]]));
            }
            priors -= priors.sum() / k as f64;
            Ok(priors)
        }
    }
}

fn residuals(
    y: Target<'_>,
    raw: &Matrix,
    grad: &mut Matrix,
    loss: &mut Vector,
    objective: BoostingRegressionLoss,
) -> Result<()> {
    match y {
        Target::Numbers(values) => {
            for i in 0..values.len() {
                let e = values[i] - raw[[i, 0]];
                // At equality use the underprediction subgradient.
                let g = match objective {
                    BoostingRegressionLoss::SquaredError => e,
                    BoostingRegressionLoss::AbsoluteError => {
                        if e < 0. {
                            -1.
                        } else {
                            1.
                        }
                    }
                    BoostingRegressionLoss::Quantile(q) => {
                        if e < 0. {
                            q - 1.
                        } else {
                            q
                        }
                    }
                };
                grad[[i, 0]] = g;
                loss[i] = e * g;
            }
        }
        Target::Classes(codes, k, _) => {
            // The binary deviance convention multiplies log loss by two.
            let factor = if k == 2 { 2. } else { 1. };
            grad.assign(raw);
            for (i, mut r) in grad.rows_mut().into_iter().enumerate() {
                loss[i] = factor * likelihood(r.as_slice_mut().unwrap(), codes[i]);
                r *= -1.;
            }
        }
    }
    if loss.iter().any(|v| !v.is_finite()) {
        return Err("boosting loss overflow");
    }
    Ok(())
}

fn mean_loss(loss: &Vector, weights: &Vector) -> f64 {
    let sum = weights.dot(loss);
    let mean = sum / weights.sum();
    if sum.is_normal() && mean.is_finite() {
        return mean;
    }
    // A perfect fit is common. Distinguish it from products rounded to zero.
    if sum == 0. && !weights.iter().zip(loss).any(|(&w, &v)| w > 0. && v > 0.) {
        return 0.;
    }
    exact_mean_loss(loss, weights)
}

#[cold]
fn exact_mean_loss(loss: &Vector, weights: &Vector) -> f64 {
    use crate::binary_units::{integer, rounded_ratio};
    use num_bigint::BigInt;

    // The weighted sum can overflow or lose subnormal products before
    // division. Accumulate products in units of 2^-2148 and mass in 2^-1074.
    const UNIT: i32 = -1074;
    let mut sum = BigInt::default();
    let mut mass = BigInt::default();
    for (&w, &v) in weights.iter().zip(loss) {
        if w > 0. {
            let weight = integer(w, UNIT);
            sum += &weight * integer(v, UNIT);
            mass += weight;
        }
    }
    // The stage has positive mass and residuals checked every row's loss.
    rounded_ratio(sum, mass, UNIT).expect("a weighted mean of finite losses is finite")
}

fn newton_leaves(tree: &mut Tree, x: Features<'_>, gradient: &Vector, w: &Vector, k: usize) {
    let mut sums = vec![(0., 0.); tree.nodes.len()];
    for (i, &weight) in w.iter().enumerate() {
        if weight == 0. {
            continue;
        }
        let g = gradient[i];
        let (num, den) = &mut sums[tree.leaf_at(x, i).0];
        *num += weight * g;
        // g = indicator - p, hence |g|(1-|g|) = p(1-p) for either label.
        *den += weight * g.abs() * (1. - g.abs());
    }
    let factor = if k == 2 {
        1.
    } else {
        (k - 1) as f64 / k as f64
    };
    for (node, (num, den)) in tree.nodes.iter_mut().zip(sums) {
        if let Node::Leaf(v) = node {
            v[0] = if den > 1e-150 { factor * num / den } else { 0. };
        }
    }
}

// Final leaves always use an inverse CDF, including for implicit unit weights.
// Only in-bag residuals participate in the line search.
fn quantile_leaves(
    tree: &mut Tree,
    x: Features<'_>,
    y: &Vector,
    raw: &Matrix,
    w: &Vector,
    q: f64,
) -> Result<()> {
    use crate::preprocessing::quantiles;
    let mut groups = vec![Vec::new(); tree.nodes.len()];
    for (i, &weight) in w.iter().enumerate() {
        if weight > 0. {
            groups[tree.leaf_at(x, i).0].push((y[i] - raw[[i, 0]], weight));
        }
    }
    for (node, mut pairs) in tree.nodes.iter_mut().zip(groups) {
        if let Node::Leaf(value) = node {
            quantiles::sort_cdf(&mut pairs);
            value[0] = quantiles::weighted(&pairs, q, false);
            if !value[0].is_finite() {
                return Err("invalid boosting leaf quantile");
            }
        }
    }
    Ok(())
}

fn train(
    x: Features<'_>,
    y: Target<'_>,
    weights: Option<&Vector>,
    options: BoostingOptions,
    objective: BoostingRegressionLoss,
) -> Result<BoostedTrees> {
    let unit;
    let w = match weights {
        Some(w) => w,
        None => {
            unit = Vector::ones(x.shape().0);
            &unit
        }
    };
    split::validate(
        x,
        y,
        w,
        options.tree,
        crate::sample_weight::Rules::FINITE_MASS,
    )?;
    let BoostingOptions {
        n_estimators,
        learning_rate: rate,
        subsample,
        ..
    } = options;
    if n_estimators == 0 || !rate.is_finite() || rate <= 0. || !(subsample > 0. && subsample <= 1.)
    {
        return Err("require positive n_estimators and learning_rate, and 0 < subsample <= 1");
    }
    let (n, p) = x.shape();
    let quantile = objective.quantile()?;
    let mut init = match (y, quantile) {
        (Target::Numbers(values), Some(q)) if !options.init_zero => Vector::from_vec(vec![
            crate::dummy::Statistic::Quantile(q).estimate(values, weights)?,
        ]),
        (Target::Numbers(_), Some(_)) => Vector::zeros(1),
        _ => initial(y, w)?,
    };
    // Multiclass fits retain one tree per raw score at every stage.
    // A tree occupies more bytes than an entry in any stage loss history.
    super::check_tree_count(n_estimators, init.len())?;
    if options.init_zero {
        init.fill(0.);
    }
    let mut raw = starting_scores(n, &init);
    let mut grad = Matrix::zeros(raw.dim());
    let mut loss = Vector::zeros(n);
    residuals(y, &raw, &mut grad, &mut loss, objective)?;
    let mut scores = Vector::zeros(n_estimators);
    let mut oob =
        (subsample < 1.).then(|| (Vector::zeros(n_estimators), Vector::zeros(n_estimators)));
    let mut rng = StdRng::seed_from_u64(options.tree.random_state);
    let mut trees = Vec::new();
    let mut importance = Vector::zeros(p);
    let mut inbag = w.clone();
    let mut held = Vector::zeros(n);
    let mut previous = 0.;
    // Reuse the CSR column index across stages and classes. Newton steps
    // and raw score updates still traverse the original rows.
    let training = split::Training::new(x);
    for stage in 0..n_estimators {
        if oob.is_some() {
            inbag.fill(0.);
            held.assign(w);
            let count = ((subsample * n as f64) as usize).max(1);
            for i in index::sample(&mut rng, n, count) {
                inbag[i] = w[i];
                held[i] = 0.;
            }
            if inbag.sum() == 0. || held.sum() == 0. {
                return Err("subsampling requires positive weight inside and outside every sample");
            }
            if stage == 0 {
                previous = mean_loss(&loss, &held);
            }
        }
        let start = trees.len();
        for g in grad.columns() {
            let gradient = g.to_owned();
            let config = TreeOptions {
                random_state: rng.random(),
                ..options.tree
            };
            let mut tree = if let Some(q) = quantile {
                let span = if objective == BoostingRegressionLoss::AbsoluteError {
                    2.
                } else {
                    1.
                };
                let target = split::PinballGradient {
                    values: &gradient,
                    high: q * span,
                    span,
                };
                split::grow(&training, target, &inbag, config, false)?
            } else {
                split::grow(&training, Target::Numbers(&gradient), &inbag, config, false)?
            };
            if let Target::Classes(_, k, _) = y {
                newton_leaves(&mut tree, x, &gradient, &inbag, k);
            } else if let (Target::Numbers(values), Some(q)) = (y, quantile) {
                quantile_leaves(&mut tree, x, values, &raw, &inbag, q)?;
            }
            importance.scaled_add(tree.impurity_decrease(), tree.feature_importances());
            trees.push(tree);
        }
        update(x, &mut raw, &trees[start..], rate);
        residuals(y, &raw, &mut grad, &mut loss, objective)?;
        scores[stage] = mean_loss(&loss, &inbag);
        if let Some((history, improvement)) = &mut oob {
            history[stage] = mean_loss(&loss, &held);
            improvement[stage] = previous - history[stage];
            previous = history[stage];
        }
    }
    let total = importance.sum();
    if total > 0. {
        importance /= total;
    }
    Ok(BoostedTrees {
        trees: trees.into(),
        init,
        rate,
        importance,
        train_score: scores,
        oob,
    })
}

macro_rules! builders {
    ($name:ident,$target:ty,$fit:ty) => {
        impl $name {
            pub fn new() -> Self {
                Self::default()
            }
            pub fn with_n_estimators(mut self, n: usize) -> Self {
                self.options.n_estimators = n;
                self
            }
            pub fn with_learning_rate(mut self, v: f64) -> Self {
                self.options.learning_rate = v;
                self
            }
            pub fn with_subsample(mut self, v: f64) -> Self {
                self.options.subsample = v;
                self
            }
            pub fn with_max_depth(mut self, v: Option<usize>) -> Self {
                self.options.tree.max_depth = v;
                self
            }
            /// Grow each residual tree best-first up to this many leaves.
            pub fn with_max_leaf_nodes(mut self, limit: Option<usize>) -> Self {
                self.options.tree.max_leaf_nodes = limit;
                self
            }
            pub fn with_max_features(mut self, v: MaxFeatures) -> Self {
                self.options.tree.max_features = v;
                self
            }
            pub fn with_min_samples_split(mut self, v: usize) -> Self {
                self.options.tree.min_samples_split = v;
                self
            }
            pub fn with_min_samples_leaf(mut self, v: usize) -> Self {
                self.options.tree.min_samples_leaf = v;
                self
            }
            /// Require this fraction of each stage's in-bag weight in every leaf.
            pub fn with_min_weight_fraction_leaf(mut self, fraction: f64) -> Self {
                self.options.tree.min_weight_fraction_leaf = fraction;
                self
            }
            /// Prune each residual tree before any classification leaf updates.
            pub fn with_ccp_alpha(mut self, alpha: f64) -> Self {
                self.options.tree.ccp_alpha = alpha;
                self
            }
            pub fn with_random_state(mut self, v: u64) -> Self {
                self.options.tree.random_state = v;
                self
            }
            /// Fit on dense or finite CSR features. Implicit entries are observed zeros.
            pub fn fit<'a>(&self, x: impl Into<Features<'a>>, y: &$target) -> Result<$fit> {
                self.fit_with_sample_weight(x, y, &Vector::ones(y.len()))
            }
        }
    };
}
builders!(
    GradientBoostingClassifier,
    Labels,
    FittedGradientBoostingClassifier
);
builders!(
    GradientBoostingRegressor,
    Vector,
    FittedGradientBoostingRegressor
);

impl GradientBoostingClassifier {
    pub fn fit_with_sample_weight<'a>(
        &self,
        x: impl Into<Features<'a>>,
        y: &Labels,
        w: &Vector,
    ) -> Result<FittedGradientBoostingClassifier> {
        let (classes, codes) = encode(y);
        let target = Target::Classes(
            &codes,
            classes.len(),
            super::ClassificationCriterion::LogLoss,
        );
        let model = train(
            x.into(),
            target,
            Some(w),
            self.options,
            BoostingRegressionLoss::SquaredError,
        )?;
        Ok(FittedGradientBoostingClassifier { model, classes })
    }
}
impl GradientBoostingRegressor {
    pub fn fit_with_sample_weight<'a>(
        &self,
        x: impl Into<Features<'a>>,
        y: &Vector,
        w: &Vector,
    ) -> Result<FittedGradientBoostingRegressor> {
        self.fit_with_loss(x, y, Some(w), BoostingRegressionLoss::SquaredError)
    }

    /// Fit on dense or finite CSR rows. Without explicit weights the initial
    /// quantile interpolates; weighted baselines and all leaf updates take
    /// the first residual reaching the requested cumulative mass.
    pub fn fit_with_loss<'a>(
        &self,
        x: impl Into<Features<'a>>,
        y: &Vector,
        weights: Option<&Vector>,
        loss: BoostingRegressionLoss,
    ) -> Result<FittedGradientBoostingRegressor> {
        train(x.into(), Target::Numbers(y), weights, self.options, loss)
            .map(FittedGradientBoostingRegressor)
    }
}
