//! Unsupervised sparse leaf indicators from random axis-aligned partitions.
use super::random_partition::{Hit, LeafLimits, Table, Tree, check_missing};
use crate::{
    Array2, Result, Vector, check,
    csr::{CsrMatrix, Features},
    sample_weight::{self, Rules},
    tree::forest::population_sum,
};
use rand::{SeedableRng, rngs::StdRng};
use std::collections::HashSet;

/// Split constraints for [`RandomTreesEmbedding::fit_with_options`].
#[derive(Clone, Copy, Debug)]
pub struct EmbeddingOptions {
    /// Draw candidate features with replacement, as in the Python binding.
    /// By default each node shuffles the features without replacement.
    pub with_replacement: bool,
    /// Minimum number of positive-weight rows to try splitting a node.
    pub min_samples_split: usize,
    /// Each child must contain at least this many positive-weight rows.
    pub min_samples_leaf: usize,
    /// Minimum share of the total training weight in each child, in `[0, 0.5]`.
    pub min_weight_fraction_leaf: f64,
}

impl Default for EmbeddingOptions {
    fn default() -> Self {
        Self {
            with_replacement: false,
            min_samples_split: LeafLimits::UNRESTRICTED.min_split,
            min_samples_leaf: LeafLimits::UNRESTRICTED.min_leaf,
            min_weight_fraction_leaf: 0.,
        }
    }
}

/// Random partitions of training rows, stopped at `max_depth`.
/// Candidate features are drawn uniformly. A cut must satisfy the leaf
/// limits for both children. The sampling procedure differs from
/// scikit-learn's random-target ExtraTrees, so seeded trees can differ.
#[derive(Clone, Copy, Debug)]
pub struct RandomTreesEmbedding {
    pub n_estimators: usize,
    pub max_depth: usize,
    pub random_state: u64,
}
impl Default for RandomTreesEmbedding {
    fn default() -> Self {
        Self {
            n_estimators: 10,
            max_depth: 5,
            random_state: 0,
        }
    }
}
#[derive(Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct FittedRandomTreesEmbedding {
    trees: Vec<Tree>,
    #[cfg_attr(feature = "serde", serde(skip))]
    offsets: Vec<usize>,
    width: usize,
    samples: usize,
    allow_nan: bool,
}

// Only needed during fitting. In particular the replacement sampler
// doesn't need an allocation as wide as the feature space.
struct SparseTraining<'a> {
    rows: &'a CsrMatrix,
    nonzero: HashSet<usize>,
}

impl Table for SparseTraining<'_> {
    fn dimensions(&self) -> (usize, usize) {
        self.rows.shape()
    }
    fn at(&self, i: usize, j: usize) -> f64 {
        self.rows.value(i, j)
    }
    fn validate(&self, width: usize) -> Result<()> {
        self.rows.validate(width)
    }
    fn empty_column(&self, j: usize) -> bool {
        !self.nonzero.contains(&j)
    }
}

fn check_input(x: Features<'_>, width: usize, allow_nan: bool) -> Result<()> {
    match x {
        Features::Dense(a) if allow_nan => check_missing(a, width),
        Features::Dense(a) => check(a, width),
        Features::Sparse(a) => a.validate(width),
    }
}

fn leaf(tree: &Tree, x: Features<'_>, i: usize) -> Hit {
    match x {
        Features::Dense(a) => tree.apply(a, i),
        Features::Sparse(a) => tree.apply(a, i),
    }
}

impl RandomTreesEmbedding {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn with_n_estimators(mut self, n: usize) -> Self {
        self.n_estimators = n;
        self
    }
    pub fn with_max_depth(mut self, n: usize) -> Self {
        self.max_depth = n;
        self
    }
    pub fn with_random_state(mut self, seed: u64) -> Self {
        self.random_state = seed;
        self
    }
    /// Shuffle all features at each node on finite dense or CSR rows.
    /// An absent feature is an observed zero.
    ///
    /// ```
    /// use sklearn_rust::{array, csr::CsrMatrix, ensemble::RandomTreesEmbedding};
    /// let x = CsrMatrix::new((3, 2), vec![0, 0, 1, 1], vec![1], vec![2.])?;
    /// let fit = RandomTreesEmbedding::new().with_n_estimators(2).fit(&x)?;
    /// assert_eq!(fit.transform(&x)?.nnz(), 6);
    /// assert_eq!(fit.apply(&array![[0., 0.], [0., 2.]])?, array![[0, 0], [1, 1]]);
    /// # Ok::<(), sklearn_rust::Error>(())
    /// ```
    pub fn fit<'a>(&self, x: impl Into<Features<'a>>) -> Result<FittedRandomTreesEmbedding> {
        self.fit_with_options(x, EmbeddingOptions::default(), None)
    }

    /// Draw candidate **features** with replacement, using all training rows.
    /// Try at most twice the input width per split. This keeps the original
    /// Python binding's seeded partitions and sends missing values right.
    /// Dense rows can contain NaNs. CSR entries must be finite.
    pub fn fit_with_replacement<'a>(
        &self,
        x: impl Into<Features<'a>>,
        min_samples_split: usize,
    ) -> Result<FittedRandomTreesEmbedding> {
        let options = EmbeddingOptions {
            with_replacement: true,
            min_samples_split,
            ..Default::default()
        };
        self.fit_with_options(x, options, None)
    }

    /// Set count and weight limits for either feature sampling policy.
    /// Weights must be finite, nonnegative and have positive finite total.
    /// Zero-weight rows can be transformed but do not affect split selection.
    /// Only replacement draws accept dense NaNs. CSR rows must be finite.
    ///
    /// ```
    /// use sklearn_rust::{array, ensemble::{EmbeddingOptions, RandomTreesEmbedding}};
    /// let x = array![[0.], [0.], [0.], [1.]];
    /// let model = RandomTreesEmbedding::new().with_n_estimators(1);
    /// let limits = EmbeddingOptions { min_weight_fraction_leaf: 0.5, ..Default::default() };
    /// assert_eq!(model.fit_with_options(&x, limits, None)?.n_features_out(), 1);
    /// let weights = array![1., 1., 1., 3.];
    /// let fit = model.fit_with_options(&x, limits, Some(&weights))?;
    /// assert_eq!(fit.apply(&x)?, array![[0], [0], [0], [1]]);
    /// # Ok::<(), sklearn_rust::Error>(())
    /// ```
    pub fn fit_with_options<'a>(
        &self,
        x: impl Into<Features<'a>>,
        options: EmbeddingOptions,
        sample_weight: Option<&Vector>,
    ) -> Result<FittedRandomTreesEmbedding> {
        let x = x.into();
        let (n, width) = x.shape();
        check_input(x, width, options.with_replacement)?;
        if self.n_estimators == 0 {
            return Err("n_estimators must be positive");
        }
        if options.min_samples_split < 2 || options.min_samples_leaf == 0 {
            return Err("require min_samples_split >= 2 and min_samples_leaf >= 1");
        }
        if !(0. ..=0.5).contains(&options.min_weight_fraction_leaf) {
            return Err("min_weight_fraction_leaf must be in [0, 0.5]");
        }
        sample_weight::check(sample_weight, n, Rules::FINITE_MASS)?;
        let min_weight = if options.min_weight_fraction_leaf == 0. {
            0.
        } else {
            let mass = sample_weight.map_or(n as f64, |w| population_sum(w.view()));
            if !mass.is_finite() {
                return Err("sample weight overflow");
            }
            mass * options.min_weight_fraction_leaf
        };
        let limits = LeafLimits {
            min_split: options.min_samples_split,
            min_leaf: options.min_samples_leaf,
            min_weight,
            weights: sample_weight.filter(|w| min_weight > 0. || w.iter().any(|&v| v == 0.)),
        };
        match x {
            Features::Dense(a) => self.fit_trees(a, options.with_replacement, limits),
            Features::Sparse(rows) => {
                let nonzero = rows
                    .entries()
                    .filter_map(|(j, v)| (v != 0.).then_some(j))
                    .collect();
                self.fit_trees(
                    &SparseTraining { rows, nonzero },
                    options.with_replacement,
                    limits,
                )
            }
        }
    }

    fn fit_trees(
        &self,
        x: &impl Table,
        replacement: bool,
        limits: LeafLimits<'_>,
    ) -> Result<FittedRandomTreesEmbedding> {
        let (samples, width) = x.dimensions();
        let mut features = Vec::new();
        if replacement {
            width.checked_mul(2).ok_or("too many feature draws")?;
        } else {
            features
                .try_reserve_exact(width)
                .map_err(|_| "too many features")?;
        }
        let mut rng = StdRng::seed_from_u64(self.random_state);
        let mut trees = Vec::new();
        trees
            .try_reserve_exact(self.n_estimators)
            .map_err(|_| "too many trees")?;
        for _ in 0..self.n_estimators {
            trees.push(if replacement {
                Tree::with_replacement(x, self.max_depth, limits, &mut rng)
            } else {
                Tree::fit(
                    x,
                    (0..samples).collect(),
                    self.max_depth,
                    &mut rng,
                    &mut features,
                    None,
                    limits,
                )
            });
        }
        FittedRandomTreesEmbedding::from_trees(trees, width, samples, replacement)
    }
}

impl FittedRandomTreesEmbedding {
    fn from_trees(trees: Vec<Tree>, width: usize, samples: usize, allow_nan: bool) -> Result<Self> {
        let mut offsets = vec![0usize];
        for tree in &trees {
            offsets.push(
                offsets
                    .last()
                    .unwrap()
                    .checked_add(tree.leaves)
                    .ok_or("too many leaves")?,
            );
        }
        Ok(Self {
            trees,
            offsets,
            width,
            samples,
            allow_nan,
        })
    }

    /// Number of input rows, including any zero-weight rows.
    pub fn n_samples(&self) -> usize {
        self.samples
    }
    pub fn n_features_out(&self) -> usize {
        *self.offsets.last().unwrap()
    }
    /// `(tree, node)` for each output column. Split nodes take node IDs
    /// but have no column. The tree IDs and node IDs are zero-based.
    pub fn columns(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        self.trees
            .iter()
            .enumerate()
            .flat_map(|(i, tree)| tree.leaf_nodes().map(move |node| (i, node)))
    }

    /// Local leaf IDs are stable and contiguous within each tree.
    pub fn apply<'a>(&self, x: impl Into<Features<'a>>) -> Result<Array2<usize>> {
        let x = x.into();
        check_input(x, self.width, self.allow_nan)?;
        Ok(Array2::from_shape_fn(
            (x.shape().0, self.trees.len()),
            |(i, j)| leaf(&self.trees[j], x, i).rank,
        ))
    }
    /// Preorder node IDs, including gaps for splits, as in [`Self::columns`].
    pub fn apply_nodes<'a>(&self, x: impl Into<Features<'a>>) -> Result<Array2<usize>> {
        let x = x.into();
        check_input(x, self.width, self.allow_nan)?;
        Ok(Array2::from_shape_fn(
            (x.shape().0, self.trees.len()),
            |(i, j)| leaf(&self.trees[j], x, i).node,
        ))
    }
    /// One stored unit entry per tree and row, in canonical CSR order.
    pub fn transform<'a>(&self, x: impl Into<Features<'a>>) -> Result<CsrMatrix> {
        let x = x.into();
        check_input(x, self.width, self.allow_nan)?;
        let n = x.shape().0;
        let nnz = n
            .checked_mul(self.trees.len())
            .ok_or("embedding too large")?;
        let mut indices = Vec::with_capacity(nnz);
        let mut offsets = Vec::with_capacity(n + 1);
        offsets.push(0);
        for i in 0..n {
            indices.extend(
                self.trees
                    .iter()
                    .zip(&self.offsets)
                    .map(|(tree, &offset)| offset + leaf(tree, x, i).rank),
            );
            offsets.push(indices.len());
        }
        CsrMatrix::new((n, self.n_features_out()), offsets, indices, vec![1.; nnz])
    }
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for FittedRandomTreesEmbedding {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        use serde::de::Error;
        #[derive(serde::Deserialize)]
        #[serde(rename = "FittedRandomTreesEmbedding", deny_unknown_fields)]
        struct State {
            trees: Vec<Tree>,
            width: usize,
            samples: usize,
            allow_nan: bool,
        }
        let State {
            trees,
            width,
            samples,
            allow_nan,
        } = State::deserialize(d)?;
        if trees.is_empty() || width == 0 || samples == 0 {
            return Err(D::Error::custom("empty tree embedding"));
        }
        for tree in &trees {
            tree.validate(width, samples, usize::MAX, None)
                .map_err(D::Error::custom)?;
        }
        // Derive the indicator offsets from validated leaf counts.
        Self::from_trees(trees, width, samples, allow_nan).map_err(D::Error::custom)
    }
}
