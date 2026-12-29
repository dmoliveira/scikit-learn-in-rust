//! CART and randomized trees with weighted leaves and NaN routing.
//! Features are compared at `f32` precision, targets and statistics use `f64`.
//! Dense rows may contain NaNs. In finite CSR rows an absent entry is zero.
//!
//! ```
//! use sklearn_rust::{array, csr::CsrMatrix, tree::DecisionTreeClassifier};
//! let rows = CsrMatrix::new((4, 2), vec![0, 1, 1, 1, 2], vec![1, 1], vec![-3., 2.])?;
//! let model = DecisionTreeClassifier::new().fit(&rows, &array![4, 4, 4, 9])?;
//! assert_eq!(model.predict(&rows)?, array![4, 4, 4, 9]);
//! assert_eq!(model.predict(&array![[0., 0.], [0., 2.]])?, array![4, 9]);
//! # Ok::<(), sklearn_rust::Error>(())
//! ```
use crate::csr::Features;
use crate::{Axis, Labels, Matrix, Result, Vector, argmax};
use ndarray::ArrayView1;
use rayon::prelude::*;
use std::ops::Deref;

pub(crate) mod boosting;
#[cfg(feature = "serde")]
pub(crate) mod checkpoint;
pub(crate) mod forest;
mod multiple;
pub use multiple::{MultiTreeClassifier, MultiTreeRegressor};
pub(crate) mod split;
use split::Target;

#[cfg(feature = "full")]
pub use ferrolearn_tree as backend;

#[derive(Clone, Copy, Debug, Default)]
pub enum ClassificationCriterion {
    #[default]
    Gini,
    Entropy,
    LogLoss,
}

#[derive(Clone, Copy, Debug, Default)]
pub enum MaxFeatures {
    #[default]
    All,
    Sqrt,
    Log2,
    Count(usize),
}

impl MaxFeatures {
    pub fn resolve(self, p: usize) -> usize {
        match self {
            Self::All => p,
            Self::Count(n) => n.min(p),
            Self::Sqrt => (p as f64).sqrt() as usize,
            Self::Log2 => p.max(2).ilog2() as usize,
        }
    }
}

/// Shared settings for individual trees and the trees inside ensembles.
///
/// ```
/// use sklearn_rust::{array, tree::DecisionTreeRegressor};
/// let x = array![[0.], [1.], [2.], [3.]];
/// let y = array![0., 8., 8., 8.];
/// let w = array![1., 3., 2., 2.];
/// // Each leaf needs at least 2 of the 8 weight units. The first row
/// // cannot stand alone, so it shares the weighted mean (0 + 3*8)/4.
/// let fit = DecisionTreeRegressor::new()
///     .with_min_weight_fraction_leaf(0.25)
///     .fit_with_sample_weight(&x, &y, &w)?;
/// assert_eq!(fit.predict(&x)?, array![6., 6., 8., 8.]);
/// # Ok::<(), sklearn_rust::Error>(())
/// ```
#[derive(Clone, Copy, Debug)]
pub struct TreeOptions {
    pub max_depth: Option<usize>,
    /// Grow the highest-gain leaf first, stopping at this many leaves.
    /// `Some(n)` requires `n >= 2`. `None` keeps depth-first growth.
    pub max_leaf_nodes: Option<usize>,
    pub min_samples_split: usize,
    pub min_samples_leaf: usize,
    /// Minimum fraction of the tree's total training weight in each leaf,
    /// inclusive. Must be in `[0, 0.5]`. Independent of `min_samples_leaf`.
    pub min_weight_fraction_leaf: f64,
    pub min_impurity_decrease: f64,
    /// Cost per leaf in units of impurity divided by total tree weight.
    /// A finite positive value prunes after growing both children. Zero
    /// (the default) keeps the entire tree, including zero-gain splits.
    pub ccp_alpha: f64,
    pub max_features: MaxFeatures,
    pub random_state: u64,
}

impl Default for TreeOptions {
    fn default() -> Self {
        Self {
            max_depth: None,
            max_leaf_nodes: None,
            min_samples_split: 2,
            min_samples_leaf: 1,
            min_weight_fraction_leaf: 0.,
            min_impurity_decrease: 0.,
            ccp_alpha: 0.,
            max_features: MaxFeatures::All,
            random_state: 0,
        }
    }
}

/// Stored in depth-first order. The left child immediately follows its parent.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(deny_unknown_fields))]
pub enum Node {
    Split {
        feature: usize,
        #[cfg_attr(feature = "serde", serde(with = "crate::float_bits"))]
        threshold: f64,
        missing_left: bool,
        right: usize,
    },
    /// The regression mean or class probabilities in sorted class order.
    Leaf(Vector),
}

#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct Tree {
    nodes: Vec<Node>,
    importance: Vector,
    impurity_decrease: f64,
    depth: usize,
}

fn check_tree_count(stages: usize, trees_per_stage: usize) -> Result<()> {
    let limit = isize::MAX as usize / size_of::<Tree>();
    if stages
        .checked_mul(trees_per_stage)
        .is_none_or(|count| count > limit)
    {
        return Err("n_estimators requires too many trees");
    }
    Ok(())
}

pub(crate) fn check_features(x: Features<'_>, p: usize) -> Result<()> {
    let valid = match x {
        Features::Dense(a) => !a.is_empty() && a.iter().all(|&v| !(v as f32).is_infinite()),
        Features::Sparse(a) => a.entries().all(|(_, v)| (v as f32).is_finite()),
    };
    if x.shape().1 != p || !valid {
        return Err(
            "expected a nonempty matrix of matching width with float32-range values or NaNs",
        );
    }
    Ok(())
}

// Search uses +∞ as a sortable missing-value sentinel; raw infinities are rejected.
fn goes_left(v: f64, threshold: f64, missing_left: bool) -> bool {
    if v.is_finite() {
        v <= threshold
    } else {
        missing_left
    }
}

// Raw features have already passed the float32 range check. NaN is
// the only missing value here (unsorted data never uses the +∞ sentinel).
fn raw_left(v: f64, threshold: f64, missing_left: bool) -> bool {
    let v = v as f32 as f64;
    (v <= threshold) | (v.is_nan() & missing_left)
}

impl Tree {
    fn responses(&self, x: Features<'_>, width: usize) -> Result<Matrix> {
        check_features(x, self.n_features())?;
        let mut out = Matrix::zeros((x.shape().0, width));
        out.axis_iter_mut(Axis(0))
            .into_par_iter()
            .with_min_len(256)
            .enumerate()
            .for_each(|(i, mut row)| row.assign(self.leaf_at(x, i).1));
        Ok(out)
    }

    pub fn nodes(&self) -> &[Node] {
        &self.nodes
    }
    pub fn n_features(&self) -> usize {
        self.importance.len()
    }
    pub fn feature_importances(&self) -> &Vector {
        &self.importance
    }
    /// Total weighted reduction in impurity divided by training weight.
    pub fn impurity_decrease(&self) -> f64 {
        self.impurity_decrease
    }
    pub fn depth(&self) -> usize {
        self.depth
    }
    pub fn n_leaves(&self) -> usize {
        self.nodes.len().div_ceil(2)
    }

    fn leaf(&self, row: ArrayView1<f64>) -> (usize, &Vector) {
        self.leaf_from(row, 0)
    }

    fn leaf_from(&self, row: ArrayView1<f64>, id: usize) -> (usize, &Vector) {
        self.descend(id, |j| row[j])
    }

    pub(crate) fn leaf_at(&self, x: Features<'_>, i: usize) -> (usize, &Vector) {
        match x {
            Features::Dense(a) => self.leaf(a.row(i)),
            Features::Sparse(a) => self.descend(0, |j| a.value(i, j)),
        }
    }

    pub(crate) fn descend(&self, mut id: usize, value: impl Fn(usize) -> f64) -> (usize, &Vector) {
        loop {
            match &self.nodes[id] {
                Node::Leaf(values) => return (id, values),
                &Node::Split {
                    feature,
                    threshold,
                    missing_left,
                    right,
                } => {
                    let left = raw_left(value(feature), threshold, missing_left);
                    id = if left { id + 1 } else { right };
                }
            }
        }
    }

    fn map<T: Send>(
        &self,
        x: Features<'_>,
        f: impl Fn(usize, &Vector) -> T + Sync,
    ) -> Result<Vec<T>> {
        check_features(x, self.n_features())?;
        Ok((0..x.shape().0)
            .into_par_iter()
            .with_min_len(256)
            .map(|i| {
                let (id, values) = self.leaf_at(x, i);
                f(id, values)
            })
            .collect())
    }
    /// Node index of the leaf containing each query row.
    pub fn apply<'a>(&self, x: impl Into<Features<'a>>) -> Result<Labels> {
        self.map(x.into(), |id, _| id).map(Labels::from_vec)
    }
}

fn apply_trees(trees: &[Tree], x: Features<'_>) -> Result<crate::Array2<usize>> {
    check_features(x, trees[0].n_features())?;
    let mut result = crate::Array2::zeros((x.shape().0, trees.len()));
    result
        .axis_iter_mut(Axis(0))
        .into_par_iter()
        .enumerate()
        .for_each(|(i, mut row)| {
            for (v, t) in row.iter_mut().zip(trees) {
                *v = t.leaf_at(x, i).0;
            }
        });
    Ok(result)
}

/// Weighted classification tree with Gini or Shannon impurity.
#[derive(Clone, Copy, Debug, Default)]
pub struct DecisionTreeClassifier {
    pub options: TreeOptions,
    pub criterion: ClassificationCriterion,
}
/// Weighted least-squares regression tree.
#[derive(Clone, Copy, Debug, Default)]
pub struct DecisionTreeRegressor {
    pub options: TreeOptions,
}
/// Draw one random cut per candidate feature. The default subset size is √p.
#[derive(Clone, Copy, Debug)]
pub struct ExtraTreeClassifier {
    pub options: TreeOptions,
    pub criterion: ClassificationCriterion,
}
impl Default for ExtraTreeClassifier {
    fn default() -> Self {
        Self {
            options: TreeOptions {
                max_features: MaxFeatures::Sqrt,
                ..Default::default()
            },
            criterion: ClassificationCriterion::Gini,
        }
    }
}
/// Least-squares tree with randomized thresholds.
#[derive(Clone, Copy, Debug, Default)]
pub struct ExtraTreeRegressor {
    pub options: TreeOptions,
}

#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct FittedDecisionTreeClassifier {
    tree: Tree,
    classes: Vec<usize>,
}
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct FittedDecisionTreeRegressor(Tree);

impl Deref for FittedDecisionTreeClassifier {
    type Target = Tree;
    fn deref(&self) -> &Tree {
        &self.tree
    }
}
impl Deref for FittedDecisionTreeRegressor {
    type Target = Tree;
    fn deref(&self) -> &Tree {
        &self.0
    }
}

impl FittedDecisionTreeClassifier {
    pub fn classes(&self) -> &[usize] {
        &self.classes
    }
    pub fn predict<'a>(&self, x: impl Into<Features<'a>>) -> Result<Labels> {
        self.map(x.into(), |_, p| self.classes[argmax(p.view())])
            .map(Labels::from_vec)
    }
    pub fn predict_proba<'a>(&self, x: impl Into<Features<'a>>) -> Result<Matrix> {
        self.responses(x.into(), self.classes.len())
    }
    pub fn predict_log_proba<'a>(&self, x: impl Into<Features<'a>>) -> Result<Matrix> {
        Ok(self.predict_proba(x)?.mapv_into(f64::ln))
    }
}
impl FittedDecisionTreeRegressor {
    pub fn predict<'a>(&self, x: impl Into<Features<'a>>) -> Result<Vector> {
        self.map(x.into(), |_, mean| mean[0]).map(Vector::from_vec)
    }
}

pub(crate) fn encode(y: &Labels) -> (Vec<usize>, Labels) {
    let mut classes = y.to_vec();
    classes.sort_unstable();
    classes.dedup();
    let codes = y.mapv(|v| classes.binary_search(&v).unwrap());
    (classes, codes)
}

macro_rules! options {
    ($name:ident,$target:ty,$model:ty) => {
        impl $name {
            pub fn new() -> Self {
                Self::default()
            }
            pub fn with_max_depth(mut self, v: Option<usize>) -> Self {
                self.options.max_depth = v;
                self
            }
            /// Limit leaves by best-first growth, before optional pruning.
            pub fn with_max_leaf_nodes(mut self, limit: Option<usize>) -> Self {
                self.options.max_leaf_nodes = limit;
                self
            }
            pub fn with_min_samples_split(mut self, v: usize) -> Self {
                self.options.min_samples_split = v;
                self
            }
            pub fn with_min_samples_leaf(mut self, v: usize) -> Self {
                self.options.min_samples_leaf = v;
                self
            }
            /// Require this fraction of the root weight in each child.
            pub fn with_min_weight_fraction_leaf(mut self, fraction: f64) -> Self {
                self.options.min_weight_fraction_leaf = fraction;
                self
            }
            /// Set the cost per leaf for minimal cost-complexity pruning.
            /// A tie favors the smaller subtree. Zero disables pruning.
            pub fn with_ccp_alpha(mut self, alpha: f64) -> Self {
                self.options.ccp_alpha = alpha;
                self
            }
            pub fn with_min_impurity_decrease(mut self, v: f64) -> Self {
                self.options.min_impurity_decrease = v;
                self
            }
            pub fn with_random_state(mut self, v: u64) -> Self {
                self.options.random_state = v;
                self
            }
            pub fn with_max_features(mut self, v: MaxFeatures) -> Self {
                self.options.max_features = v;
                self
            }
            pub fn fit<'a>(&self, x: impl Into<Features<'a>>, y: &$target) -> Result<$model> {
                self.fit_with_sample_weight(x, y, &Vector::ones(y.len()))
            }
        }
    };
}

macro_rules! classifier {
    ($name:ident,$random:expr) => {
        options!($name, Labels, FittedDecisionTreeClassifier);
        impl $name {
            pub fn with_criterion(mut self, v: ClassificationCriterion) -> Self {
                self.criterion = v;
                self
            }
            /// One shared partition with a sorted class vocabulary per target column.
            pub fn fit_multiple<'a>(
                &self,
                x: impl Into<Features<'a>>,
                y: &crate::Array2<usize>,
                weights: Option<&Vector>,
            ) -> Result<MultiTreeClassifier> {
                let labels = split::ClassTargets::encode(y)?;
                let target = split::Multiple::Classes(&labels, self.criterion);
                let w = multiple::row_weights(y.nrows(), weights);
                let tree = split::build(x.into(), target, &w, self.options, $random)?;
                Ok(MultiTreeClassifier {
                    tree,
                    classes: labels.classes,
                })
            }
            pub fn fit_with_sample_weight<'a>(
                &self,
                x: impl Into<Features<'a>>,
                y: &Labels,
                w: &Vector,
            ) -> Result<FittedDecisionTreeClassifier> {
                let (classes, codes) = encode(y);
                let target = Target::Classes(&codes, classes.len(), self.criterion);
                let tree = split::build(x.into(), target, w, self.options, $random)?;
                Ok(FittedDecisionTreeClassifier { tree, classes })
            }
        }
    };
}

macro_rules! regressor {
    ($name:ident,$random:expr) => {
        options!($name, Vector, FittedDecisionTreeRegressor);
        impl $name {
            /// Choose splits by mean squared error averaged over the targets.
            pub fn fit_multiple<'a>(
                &self,
                x: impl Into<Features<'a>>,
                y: &Matrix,
                weights: Option<&Vector>,
            ) -> Result<MultiTreeRegressor> {
                let w = multiple::row_weights(y.nrows(), weights);
                let tree = split::build(
                    x.into(),
                    split::Multiple::Numbers(y),
                    &w,
                    self.options,
                    $random,
                )?;
                Ok(MultiTreeRegressor {
                    tree,
                    outputs: y.ncols(),
                })
            }
            pub fn fit_with_sample_weight<'a>(
                &self,
                x: impl Into<Features<'a>>,
                y: &Vector,
                w: &Vector,
            ) -> Result<FittedDecisionTreeRegressor> {
                split::build(x.into(), Target::Numbers(y), w, self.options, $random)
                    .map(FittedDecisionTreeRegressor)
            }
        }
    };
}

classifier!(DecisionTreeClassifier, false);
classifier!(ExtraTreeClassifier, true);
regressor!(DecisionTreeRegressor, false);
regressor!(ExtraTreeRegressor, true);
