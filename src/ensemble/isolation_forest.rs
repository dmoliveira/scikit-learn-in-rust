//! Isolation by random axis-aligned partitions.
use super::random_partition::{LeafLimits, Table, Tree};
use crate::{Array1, Matrix, Result, Vector, csr::CsrMatrix, mt19937::Mt19937};
use rand::{SeedableRng, rngs::StdRng, seq::SliceRandom};
use statrs::consts::EULER_MASCHERONI;

#[cfg(feature = "serde")]
mod checkpoint;

/// Random isolation trees. `max_samples = None` uses min(256, n).
/// Scores are negative anomaly scores; smaller values are more anomalous.
/// A split sends all missing readings together, with direction drawn at fit.
/// If none were missing, a new NaN follows the larger child (right on a tie).
#[derive(Clone, Copy, Debug)]
pub struct IsolationForest {
    pub n_estimators: usize,
    pub max_samples: Option<usize>,
    /// None uses the conventional -0.5 offset; otherwise in (0, 0.5].
    pub contamination: Option<f64>,
    pub random_state: u64,
}

impl Default for IsolationForest {
    fn default() -> Self {
        Self {
            n_estimators: 100,
            max_samples: None,
            contamination: None,
            random_state: 0,
        }
    }
}

/// The expected unsuccessful search path length, using the logarithmic
/// harmonic-number approximation used by scikit-learn.
fn average_path(n: usize) -> f64 {
    match n {
        0 | 1 => 0.,
        2 => 1.,
        _ => 2. * (((n - 1) as f64).ln() + EULER_MASCHERONI) - 2. * (n - 1) as f64 / n as f64,
    }
}

fn depth_limit(samples: usize) -> usize {
    // ceil(log2(samples)) for a nonempty sample, without rounding up to
    // a power of two that might not fit in usize.
    (usize::BITS - (samples - 1).leading_zeros()) as usize
}

#[derive(Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct FittedIsolationForest {
    trees: Vec<Tree>,
    #[cfg_attr(feature = "serde", serde(skip_serializing_if = "Option::is_none"))]
    feature_subsets: Option<Vec<Vec<usize>>>,
    width: usize,
    bootstrap: bool,
    pub max_samples: usize,
    pub offset: f64,
}

impl IsolationForest {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn with_n_estimators(mut self, n: usize) -> Self {
        self.n_estimators = n;
        self
    }
    pub fn with_max_samples(mut self, n: Option<usize>) -> Self {
        self.max_samples = n;
        self
    }
    pub fn with_contamination(mut self, c: Option<f64>) -> Self {
        self.contamination = c;
        self
    }
    pub fn with_random_state(mut self, seed: u64) -> Self {
        self.random_state = seed;
        self
    }

    pub fn fit(&self, x: &Matrix) -> Result<FittedIsolationForest> {
        self.fit_with_options(x, false, None)
    }

    /// Fit without expanding CSR rows. An absent entry is zero; only a
    /// stored NaN is missing. Shuffling uses one index per input column.
    pub fn fit_sparse<const ALLOW_NAN: bool>(
        &self,
        x: &CsrMatrix<ALLOW_NAN>,
    ) -> Result<FittedIsolationForest> {
        self.fit_sparse_with_options(x, false, None)
    }

    /// Sample rows and candidate features with replacement. Preserve the
    /// original Python draw order (ferrolearn-tree 0.5). When a feature
    /// span overflows, interpolate its finite endpoints directly.
    /// Requests for more than the training size are capped at that size.
    pub fn fit_with_replacement(&self, x: &Matrix) -> Result<FittedIsolationForest> {
        self.fit_with_options(x, true, None)
    }

    /// The draws of [`Self::fit_with_replacement`] on compressed rows.
    pub fn fit_sparse_with_replacement<const ALLOW_NAN: bool>(
        &self,
        x: &CsrMatrix<ALLOW_NAN>,
    ) -> Result<FittedIsolationForest> {
        self.fit_sparse_with_options(x, true, None)
    }

    /// Choose a fixed number of distinct columns per tree. `None` or the
    /// full width keeps the original draws. A subset requires a 32-bit seed.
    /// `bootstrap` selects the row and split draws of [`Self::fit_with_replacement`].
    pub fn fit_with_options(
        &self,
        x: &Matrix,
        bootstrap: bool,
        max_features: Option<usize>,
    ) -> Result<FittedIsolationForest> {
        self.fit_trees(x, bootstrap, max_features)
    }

    /// [`Self::fit_with_options`] on CSR rows, without extracting submatrices.
    pub fn fit_sparse_with_options<const ALLOW_NAN: bool>(
        &self,
        x: &CsrMatrix<ALLOW_NAN>,
        bootstrap: bool,
        max_features: Option<usize>,
    ) -> Result<FittedIsolationForest> {
        self.fit_trees(x, bootstrap, max_features)
    }

    fn fit_trees(
        &self,
        x: &impl Table,
        bootstrap: bool,
        max_features: Option<usize>,
    ) -> Result<FittedIsolationForest> {
        let (rows, width) = x.dimensions();
        x.validate(width)?;
        let count = max_features.unwrap_or(width);
        if !(1..=width).contains(&count) {
            return Err("max_features must be in 1..=n_features");
        }
        if self.n_estimators == 0 {
            return Err("n_estimators must be positive");
        }
        if self
            .contamination
            .is_some_and(|c| !c.is_finite() || c <= 0. || c > 0.5)
        {
            return Err("contamination must be in (0, 0.5]");
        }
        let n = match self.max_samples {
            None => rows.min(256),
            Some(n) if bootstrap => n.min(rows),
            Some(n) => n,
        };
        if n == 0 || n > rows {
            return Err("max_samples must be in 1..=n_samples");
        }
        let depth = depth_limit(n);
        let mut rng = StdRng::seed_from_u64(self.random_state);
        // Bagging draws columns from an independent seed per tree. Keep
        // original column IDs in the splits so prediction needs no mapping.
        let mut columns = if count < width {
            let seed = self
                .random_state
                .try_into()
                .map_err(|_| "expected 32-bit seed")?;
            Some((Mt19937::new(seed), Vec::new()))
        } else {
            None
        };
        let mut features = Vec::new();
        if bootstrap {
            count.checked_mul(2).ok_or("too many feature draws")?;
        } else {
            features
                .try_reserve_exact(count)
                .map_err(|_| "too many features")?;
        }
        let mut trees = Vec::new();
        trees
            .try_reserve_exact(self.n_estimators)
            .map_err(|_| "too many trees")?;
        for _ in 0..self.n_estimators {
            let subset = columns.as_mut().map(|(seeds, draws)| {
                let seed = seeds.interval(i32::MAX as usize - 1) as u32;
                // A truncated permutation can retain space for every column.
                let mut ids = Mt19937::new(seed).subset(width, count);
                ids.shrink_to_fit();
                draws.push(ids);
                draws.last().unwrap().as_slice()
            });
            trees.push(if bootstrap {
                Tree::bootstrap(x, n, depth, &mut rng, subset)
            } else {
                let mut sample: Vec<_> = (0..rows).collect();
                sample.shuffle(&mut rng);
                sample.truncate(n);
                Tree::fit(
                    x,
                    sample,
                    depth,
                    &mut rng,
                    &mut features,
                    subset,
                    LeafLimits::UNRESTRICTED,
                )
            });
        }
        let mut fit = FittedIsolationForest {
            trees,
            feature_subsets: columns.map(|(_, draws)| draws),
            width,
            bootstrap,
            max_samples: n,
            offset: -0.5,
        };
        if let Some(c) = self.contamination {
            let mut scores = fit.scores(x).to_vec();
            scores.sort_by(f64::total_cmp);
            // The former Python backend took a percentile, then converted
            // back to a fraction before interpolating. Keep its rounding.
            let q = if bootstrap { (100. * c) / 100. } else { c };
            let pos = q * (scores.len() - 1) as f64;
            let lo = pos.floor() as usize;
            let hi = pos.ceil() as usize;
            fit.offset = scores[lo] + (scores[hi] - scores[lo]) * (pos - lo as f64);
        }
        Ok(fit)
    }
}

impl FittedIsolationForest {
    /// Sampled column IDs in draw order, or `None` if every tree saw all columns.
    pub fn feature_subsets(&self) -> Option<&[Vec<usize>]> {
        self.feature_subsets.as_deref()
    }

    pub fn n_estimators(&self) -> usize {
        self.trees.len()
    }

    /// Negative of 2^(-mean(path length)/c(max_samples)).
    pub fn score_samples(&self, x: &Matrix) -> Result<Vector> {
        x.validate(self.width)?;
        Ok(self.scores(x))
    }

    /// Follow the fitted paths directly in CSR, also after a dense fit.
    pub fn score_samples_sparse<const ALLOW_NAN: bool>(
        &self,
        x: &CsrMatrix<ALLOW_NAN>,
    ) -> Result<Vector> {
        x.validate(self.width)?;
        Ok(self.scores(x))
    }

    fn scores(&self, x: &impl Table) -> Vector {
        let normalizer = average_path(self.max_samples);
        let score = |path: f64| {
            if normalizer == 0. {
                -0.5
            } else if self.bootstrap {
                // Rounding the mean first can decide a tie at the offset.
                -2_f64.powf(-(path / self.trees.len() as f64) / normalizer)
            } else {
                -2_f64.powf(-path / (self.trees.len() as f64 * normalizer))
            }
        };
        let n = x.dimensions().0;
        if n < 128 {
            return Array1::from_iter((0..n).map(|i| {
                let path = self
                    .trees
                    .iter()
                    .map(|t| {
                        let hit = t.apply(x, i);
                        hit.depth as f64 + average_path(hit.count)
                    })
                    .sum();
                score(path)
            }));
        }
        // Rows reaching the same leaf share one path correction. Reordering
        // rows within a block does not change the tree order for any row.
        const BLOCK: usize = 1024;
        let mut paths = Vector::zeros(n);
        let (mut rows, mut scratch) = ([0; BLOCK], [0; BLOCK]);
        for start in (0..n).step_by(BLOCK) {
            let len = BLOCK.min(n - start);
            let ids = &mut rows[..len];
            for tree in &self.trees {
                // The leaves finish at different depths, so neither scratch
                // slice necessarily holds a permutation after a traversal.
                for (i, row) in ids.iter_mut().enumerate() {
                    *row = start + i;
                }
                tree.isolation_leaves(
                    x,
                    0,
                    0,
                    ids,
                    &mut scratch[..len],
                    &mut |depth, count, leaf| {
                        let path = depth as f64 + average_path(count);
                        for &i in leaf {
                            paths[i] += path;
                        }
                    },
                );
            }
        }
        paths.mapv_inplace(score);
        paths
    }
    pub fn decision_function(&self, x: &Matrix) -> Result<Vector> {
        Ok(self.score_samples(x)? - self.offset)
    }
    pub fn decision_function_sparse<const ALLOW_NAN: bool>(
        &self,
        x: &CsrMatrix<ALLOW_NAN>,
    ) -> Result<Vector> {
        Ok(self.score_samples_sparse(x)? - self.offset)
    }
    /// Returns -1 for negative decisions and 1 otherwise, including ties.
    pub fn predict(&self, x: &Matrix) -> Result<Array1<i32>> {
        Ok(self.decision_function(x)?.mapv(label))
    }
    pub fn predict_sparse<const ALLOW_NAN: bool>(
        &self,
        x: &CsrMatrix<ALLOW_NAN>,
    ) -> Result<Array1<i32>> {
        Ok(self.decision_function_sparse(x)?.mapv(label))
    }
}

fn label(decision: f64) -> i32 {
    if decision < 0. { -1 } else { 1 }
}
