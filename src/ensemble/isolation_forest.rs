//! Isolation by random axis-aligned partitions.
use super::random_partition::{Table, Tree};
use crate::{Array1, Matrix, Result, Vector, csr::CsrMatrix};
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
        self.fit_trees(x, false)
    }

    /// Fit without expanding CSR rows. An absent entry is zero; only a
    /// stored NaN is missing. Shuffling uses one index per input column.
    pub fn fit_sparse<const ALLOW_NAN: bool>(
        &self,
        x: &CsrMatrix<ALLOW_NAN>,
    ) -> Result<FittedIsolationForest> {
        self.fit_trees(x, false)
    }

    /// Sample rows and candidate features with replacement. This preserves
    /// the Python binding's seeded finite-data results (ferrolearn-tree 0.5).
    /// Requests for more than the training size are capped at that size.
    pub fn fit_with_replacement(&self, x: &Matrix) -> Result<FittedIsolationForest> {
        self.fit_trees(x, true)
    }

    /// The draws of [`Self::fit_with_replacement`] on compressed rows.
    pub fn fit_sparse_with_replacement<const ALLOW_NAN: bool>(
        &self,
        x: &CsrMatrix<ALLOW_NAN>,
    ) -> Result<FittedIsolationForest> {
        self.fit_trees(x, true)
    }

    fn fit_trees(&self, x: &impl Table, bootstrap: bool) -> Result<FittedIsolationForest> {
        let (rows, width) = x.dimensions();
        x.validate(width)?;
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
        let mut features = Vec::new();
        if bootstrap {
            width.checked_mul(2).ok_or("too many feature draws")?;
        } else {
            features
                .try_reserve_exact(width)
                .map_err(|_| "too many features")?;
        }
        let mut trees = Vec::new();
        trees
            .try_reserve_exact(self.n_estimators)
            .map_err(|_| "too many trees")?;
        for _ in 0..self.n_estimators {
            trees.push(if bootstrap {
                Tree::bootstrap(x, n, depth, &mut rng)
            } else {
                let mut sample: Vec<_> = (0..rows).collect();
                sample.shuffle(&mut rng);
                sample.truncate(n);
                Tree::fit(x, sample, depth, &mut rng, &mut features)
            });
        }
        let mut fit = FittedIsolationForest {
            trees,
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
        Array1::from_iter((0..x.dimensions().0).map(|i| {
            let path: f64 = self
                .trees
                .iter()
                .map(|t| {
                    let hit = t.apply(x, i);
                    hit.depth as f64 + average_path(hit.count)
                })
                .sum();
            if normalizer == 0. {
                -0.5
            } else if self.bootstrap {
                // Rounding the mean first can decide a tie at the offset.
                -2_f64.powf(-(path / self.trees.len() as f64) / normalizer)
            } else {
                -2_f64.powf(-path / (self.trees.len() as f64 * normalizer))
            }
        }))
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
