//! Stagewise CART on negative gradients. Use the same pre-stage scores for
//! every class, then apply the Newton step inside each fitted leaf.
use super::{
    MaxFeatures, Node, Tree, TreeOptions, apply_trees, check_features, encode,
    split::{self, Target},
};
use crate::{
    Array2, Axis, Labels, Matrix, Result, Vector, argmax,
    logit::{likelihood, log_probabilities},
};
use rand::{Rng, SeedableRng, rngs::StdRng, seq::index};
use rayon::prelude::*;
use std::{ops::Deref, sync::Arc};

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

/// Least-squares gradient boosting.
#[derive(Clone, Copy, Debug, Default)]
pub struct GradientBoostingRegressor {
    pub options: BoostingOptions,
}

pub struct FittedGradientBoostingClassifier {
    model: BoostedTrees,
    classes: Vec<usize>,
}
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

pub struct BoostedTrees {
    trees: Arc<[Tree]>,
    init: Vector,
    rate: f64,
    importance: Vector,
    /// Weighted in-bag loss after each stage.
    pub train_score: Vector,
    /// Per-stage held-out loss and decrease, when subsample < 1.
    pub oob: Option<(Vector, Vector)>,
}

fn update(x: &Matrix, scores: &mut Matrix, trees: &[Tree], rate: f64) {
    scores
        .axis_iter_mut(Axis(0))
        .into_par_iter()
        .with_min_len(256)
        .enumerate()
        .for_each(|(i, mut row)| {
            let width = row.len();
            for stage in trees.chunks_exact(width) {
                for (v, t) in row.iter_mut().zip(stage) {
                    *v += rate * t.leaf(x.row(i)).1[0];
                }
            }
        });
}

/// Incremental inference keeps one running score matrix, shared trees and
/// the query rows. Snapshots are independent, even after the iterator advances.
pub struct BoostingStages {
    x: Matrix,
    raw: Matrix,
    trees: Arc<[Tree]>,
    offset: usize,
    rate: f64,
}
impl Iterator for BoostingStages {
    type Item = Matrix;
    fn next(&mut self) -> Option<Matrix> {
        let end = self.offset + self.raw.ncols();
        let stage = self.trees.get(self.offset..end)?;
        update(&self.x, &mut self.raw, stage, self.rate);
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
    pub fn apply(&self, x: &Matrix) -> Result<Array2<usize>> {
        apply_trees(&self.trees, x.into())
    }
    fn start(&self, x: &Matrix) -> Result<Matrix> {
        check_features(x.into(), self.importance.len())?;
        Ok(starting_scores(x.nrows(), &self.init))
    }
    fn scores(&self, x: &Matrix) -> Result<Matrix> {
        let mut raw = self.start(x)?;
        update(x, &mut raw, &self.trees, self.rate);
        Ok(raw)
    }
    /// Regression predictions, binary log odds, or multiclass logits.
    pub fn staged_raw_predict(&self, x: Matrix) -> Result<BoostingStages> {
        Ok(BoostingStages {
            raw: self.start(&x)?,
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
                usize::from(r[0] >= 0.)
            } else {
                argmax(r)
            }]
        }))
    }
    pub fn staged_predict_proba(&self, x: Matrix) -> Result<impl Iterator<Item = Matrix> + use<>> {
        Ok(self
            .staged_raw_predict(x)?
            .map(|raw| log_probabilities(raw).mapv_into(f64::exp)))
    }
}

impl FittedGradientBoostingRegressor {
    pub fn predict(&self, x: &Matrix) -> Result<Vector> {
        Ok(self.scores(x)?.remove_axis(Axis(1)))
    }
    pub fn staged_predict(&self, x: Matrix) -> Result<impl Iterator<Item = Vector> + use<>> {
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

fn residuals(y: Target<'_>, raw: &Matrix, grad: &mut Matrix, loss: &mut Vector) -> Result<()> {
    match y {
        Target::Numbers(values) => {
            for i in 0..values.len() {
                let e = values[i] - raw[[i, 0]];
                grad[[i, 0]] = e;
                loss[i] = e * e;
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

fn newton_leaves(tree: &mut Tree, x: &Matrix, gradient: &Vector, w: &Vector, k: usize) {
    let mut sums = vec![(0., 0.); tree.nodes.len()];
    for (i, &weight) in w.iter().enumerate() {
        if weight == 0. {
            continue;
        }
        let g = gradient[i];
        let (num, den) = &mut sums[tree.leaf(x.row(i)).0];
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

fn train(x: &Matrix, y: Target<'_>, w: &Vector, options: BoostingOptions) -> Result<BoostedTrees> {
    split::validate(
        x.into(),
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
    let n = x.nrows();
    let mut init = initial(y, w)?;
    if options.init_zero {
        init.fill(0.);
    }
    let mut raw = starting_scores(n, &init);
    let mut grad = Matrix::zeros(raw.dim());
    let mut loss = Vector::zeros(n);
    residuals(y, &raw, &mut grad, &mut loss)?;
    let mut scores = Vector::zeros(n_estimators);
    let mut oob =
        (subsample < 1.).then(|| (Vector::zeros(n_estimators), Vector::zeros(n_estimators)));
    let mut rng = StdRng::seed_from_u64(options.tree.random_state);
    let mut trees = Vec::new();
    let mut importance = Vector::zeros(x.ncols());
    let mut inbag = w.clone();
    let mut held = Vector::zeros(n);
    let mut previous = 0.;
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
                previous = held.dot(&loss) / held.sum();
            }
        }
        let start = trees.len();
        for g in grad.columns() {
            let gradient = g.to_owned();
            let config = TreeOptions {
                random_state: rng.random(),
                ..options.tree
            };
            let mut tree = split::grow(
                &split::Training::Dense(x),
                Target::Numbers(&gradient),
                &inbag,
                config,
                false,
            )?;
            if let Target::Classes(_, k, _) = y {
                newton_leaves(&mut tree, x, &gradient, &inbag, k);
            }
            importance.scaled_add(tree.impurity_decrease(), tree.feature_importances());
            trees.push(tree);
        }
        update(x, &mut raw, &trees[start..], rate);
        residuals(y, &raw, &mut grad, &mut loss)?;
        scores[stage] = inbag.dot(&loss) / inbag.sum();
        if let Some((history, improvement)) = &mut oob {
            history[stage] = held.dot(&loss) / held.sum();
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
            pub fn with_random_state(mut self, v: u64) -> Self {
                self.options.tree.random_state = v;
                self
            }
            pub fn fit(&self, x: &Matrix, y: &$target) -> Result<$fit> {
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
    pub fn fit_with_sample_weight(
        &self,
        x: &Matrix,
        y: &Labels,
        w: &Vector,
    ) -> Result<FittedGradientBoostingClassifier> {
        let (classes, codes) = encode(y);
        let target = Target::Classes(
            &codes,
            classes.len(),
            super::ClassificationCriterion::LogLoss,
        );
        let model = train(x, target, w, self.options)?;
        Ok(FittedGradientBoostingClassifier { model, classes })
    }
}
impl GradientBoostingRegressor {
    pub fn fit_with_sample_weight(
        &self,
        x: &Matrix,
        y: &Vector,
        w: &Vector,
    ) -> Result<FittedGradientBoostingRegressor> {
        train(x, Target::Numbers(y), w, self.options).map(FittedGradientBoostingRegressor)
    }
}
