//! Unsupervised sparse leaf indicators from random axis-aligned partitions.
use super::random_partition::{Hit, Table, Tree, check_missing};
use crate::{
    Array2, Result, check,
    csr::{CsrMatrix, Features},
};
use rand::{SeedableRng, rngs::StdRng};
use std::collections::HashSet;

/// Random partitions of all training rows, stopped at `max_depth`.
/// Unlike scikit-learn's random-target ExtraTrees, split features are selected
/// uniformly among nonconstant features; exact seeded parity is not expected.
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
        self.train(x.into(), None)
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
        if min_samples_split < 2 {
            return Err("min_samples_split must be at least two");
        }
        self.train(x.into(), Some(min_samples_split))
    }

    fn train(&self, x: Features<'_>, min: Option<usize>) -> Result<FittedRandomTreesEmbedding> {
        check_input(x, x.shape().1, min.is_some())?;
        if self.n_estimators == 0 {
            return Err("n_estimators must be positive");
        }
        match x {
            Features::Dense(a) => self.fit_trees(a, min),
            Features::Sparse(rows) => {
                let nonzero = rows
                    .entries()
                    .filter_map(|(j, v)| (v != 0.).then_some(j))
                    .collect();
                self.fit_trees(&SparseTraining { rows, nonzero }, min)
            }
        }
    }

    fn fit_trees(&self, x: &impl Table, min: Option<usize>) -> Result<FittedRandomTreesEmbedding> {
        let (samples, width) = x.dimensions();
        let mut features = Vec::new();
        if min.is_some() {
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
            trees.push(match min {
                Some(min) => Tree::with_replacement(x, self.max_depth, min, &mut rng),
                None => Tree::fit(
                    x,
                    (0..samples).collect(),
                    self.max_depth,
                    &mut rng,
                    &mut features,
                    None,
                ),
            });
        }
        FittedRandomTreesEmbedding::from_trees(trees, width, samples, min.is_some())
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
