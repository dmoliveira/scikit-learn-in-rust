//! Unsupervised sparse leaf indicators from random axis-aligned partitions.
use super::random_partition::{Tree, check_missing};
use crate::{Array2, Matrix, Result, check, csr::CsrMatrix};
use rand::{SeedableRng, rngs::StdRng};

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
pub struct FittedRandomTreesEmbedding {
    trees: Vec<Tree>,
    offsets: Vec<usize>,
    width: usize,
    allow_nan: bool,
}

fn check_input(x: &Matrix, width: usize, allow_nan: bool) -> Result<()> {
    if allow_nan {
        check_missing(x, width)
    } else {
        check(x, width)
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
    pub fn fit(&self, x: &Matrix) -> Result<FittedRandomTreesEmbedding> {
        let mut features = Vec::new();
        self.fit_trees(x, false, |rng| {
            Tree::fit(
                x,
                (0..x.nrows()).collect(),
                self.max_depth,
                rng,
                &mut features,
            )
        })
    }

    /// Draw candidate **features** with replacement, using all training rows.
    /// Try at most twice the input width per split. This keeps the original
    /// Python binding's seeded partitions and sends missing values right.
    pub fn fit_with_replacement(
        &self,
        x: &Matrix,
        min_samples_split: usize,
    ) -> Result<FittedRandomTreesEmbedding> {
        if min_samples_split < 2 {
            return Err("min_samples_split must be at least two");
        }
        self.fit_trees(x, true, |rng| {
            Tree::with_replacement(x, self.max_depth, min_samples_split, rng)
        })
    }

    fn fit_trees(
        &self,
        x: &Matrix,
        allow_nan: bool,
        mut build: impl FnMut(&mut StdRng) -> Tree,
    ) -> Result<FittedRandomTreesEmbedding> {
        check_input(x, x.ncols(), allow_nan)?;
        if self.n_estimators == 0 {
            return Err("n_estimators must be positive");
        }
        let mut rng = StdRng::seed_from_u64(self.random_state);
        let mut trees = Vec::new();
        trees
            .try_reserve_exact(self.n_estimators)
            .map_err(|_| "too many trees")?;
        let mut offsets = vec![0usize];
        for _ in 0..self.n_estimators {
            let tree = build(&mut rng);
            offsets.push(
                offsets
                    .last()
                    .unwrap()
                    .checked_add(tree.leaves)
                    .ok_or("too many leaves")?,
            );
            trees.push(tree);
        }
        Ok(FittedRandomTreesEmbedding {
            trees,
            offsets,
            width: x.ncols(),
            allow_nan,
        })
    }
}
impl FittedRandomTreesEmbedding {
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
    pub fn apply(&self, x: &Matrix) -> Result<Array2<usize>> {
        check_input(x, self.width, self.allow_nan)?;
        Ok(Array2::from_shape_fn(
            (x.nrows(), self.trees.len()),
            |(i, j)| self.trees[j].apply(x, i).rank,
        ))
    }
    /// Preorder node IDs, including gaps for splits, as in [`Self::columns`].
    pub fn apply_nodes(&self, x: &Matrix) -> Result<Array2<usize>> {
        check_input(x, self.width, self.allow_nan)?;
        Ok(Array2::from_shape_fn(
            (x.nrows(), self.trees.len()),
            |(i, j)| self.trees[j].apply(x, i).node,
        ))
    }
    /// One stored unit entry per tree and row, in canonical CSR order.
    pub fn transform(&self, x: &Matrix) -> Result<CsrMatrix> {
        check_input(x, self.width, self.allow_nan)?;
        let nnz = x
            .nrows()
            .checked_mul(self.trees.len())
            .ok_or("embedding too large")?;
        let mut indices = Vec::with_capacity(nnz);
        let mut offsets = Vec::with_capacity(x.nrows() + 1);
        offsets.push(0);
        for i in 0..x.nrows() {
            indices.extend(
                self.trees
                    .iter()
                    .zip(&self.offsets)
                    .map(|(tree, &offset)| offset + tree.apply(x, i).rank),
            );
            offsets.push(indices.len());
        }
        CsrMatrix::new(
            (x.nrows(), self.n_features_out()),
            offsets,
            indices,
            vec![1.; nnz],
        )
    }
}
