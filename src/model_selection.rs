//! Reproducible resampling, cross-validation and sequential parameter search.
//!
//! Search fits a fresh estimator on each training partition and refits the
//! winner on all rows. See `docs/model_selection.md` for usage and limitations.

use std::{collections::BTreeMap, ops::Range};

use crate::{
    Array1, Array2, Axis, Labels, Result, compose::MixedData, mt19937::Mt19937, reduction::roundoff,
};

mod circular_blocks;
mod classification;
mod confirmation;
mod endpoint_groups;
pub mod panel;
mod randomized;
mod spatial_buffer;
mod stratified_groups;
pub mod support;
#[path = "model_selection/threshold.rs"]
mod thresholds;
pub use circular_blocks::StratifiedCircularBlocks;
pub(crate) use classification::cross_fit;
pub use confirmation::{
    ScoredCandidate, SelectionBlock, SelectionMode, SelectionReport, selection_optimism,
};
pub use endpoint_groups::endpoint_groups;
pub use randomized::{RandomizedSearchCV, RandomizedSearchResult, sample_parameter_indices};
pub use spatial_buffer::{BufferedSplit, SpatialBuffer};
pub use stratified_groups::{
    FoldCoverage, GroupCoverageError, StratifiedGroupFolds, stratified_group_k_fold,
    stratified_group_k_fold_with_coverage,
};
pub use thresholds::{
    FittedThresholdClassifier, FixedThresholdClassifier, ThresholdAveraging,
    ThresholdIntervalError, ThresholdIntervalReport, TunedThresholdClassifierCV,
    TunedThresholdResult,
};

// Keep the optional splitters available without importing other estimator
// families (dummy, calibration, multiclass, multioutput and composition).
#[cfg(feature = "full")]
pub use ferrolearn_model_sel::{
    self as backend, CrossValidator, GroupKFold, GroupShuffleSplit, KFold, LeaveOneGroupOut,
    LeaveOneOut, LeavePGroupsOut, LeavePOut, PredefinedSplit, RepeatedKFold,
    RepeatedStratifiedKFold, ShuffleSplit, StratifiedGroupKFold, StratifiedKFold,
    StratifiedShuffleSplit, TimeSeriesSplit, train_test_split,
};

/// Training and validation row indices, in the order supplied by the splitter.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Split {
    pub train: Vec<usize>,
    pub test: Vec<usize>,
}

/// Iterate over unshuffled K-fold splits in input order.
///
/// The first `rows % count` validation blocks get one extra row. The
/// iterator itself uses constant space. Each yielded [`Split`] owns
/// `rows` indices; consume it before requesting the next to bound memory.
/// Cloning the iterator replays the remaining folds without copying rows.
///
/// ```
/// use sklearn_rust::model_selection::k_fold;
/// let mut folds = k_fold(7, 3).unwrap();
/// assert_eq!(folds.next().unwrap().test, [0, 1, 2]);
/// let middle = folds.next().unwrap();
/// assert_eq!(middle.test, [3, 4]);
/// assert_eq!(middle.train, [0, 1, 2, 5, 6]);
/// ```
pub fn k_fold(
    rows: usize,
    count: usize,
) -> Result<impl ExactSizeIterator<Item = Split> + DoubleEndedIterator + Clone> {
    crate::check_folds(rows, count)?;
    if rows > isize::MAX as usize / size_of::<usize>() {
        return Err("fold index storage would overflow");
    }
    Ok(BlockSplits {
        rows,
        count,
        remaining: 0..count,
    })
}

// Skip fold numbers before constructing arrays. A mapped range's default
// nth() would still allocate and discard every preceding split.
#[derive(Clone)]
struct BlockSplits {
    rows: usize,
    count: usize,
    remaining: Range<usize>,
}

impl BlockSplits {
    fn split(&self, fold: usize) -> Split {
        let test = crate::validation_range(self.rows, self.count, fold);
        Split {
            train: (0..test.start).chain(test.end..self.rows).collect(),
            test: test.collect(),
        }
    }
}

impl Iterator for BlockSplits {
    type Item = Split;

    fn next(&mut self) -> Option<Split> {
        self.nth(0)
    }

    fn nth(&mut self, n: usize) -> Option<Split> {
        self.remaining.nth(n).map(|f| self.split(f))
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.remaining.size_hint()
    }
}

impl ExactSizeIterator for BlockSplits {}

impl DoubleEndedIterator for BlockSplits {
    fn next_back(&mut self) -> Option<Split> {
        self.nth_back(0)
    }

    fn nth_back(&mut self, n: usize) -> Option<Split> {
        self.remaining.nth_back(n).map(|f| self.split(f))
    }
}

fn from_test_folds(n: usize, folds: Vec<Vec<usize>>) -> Vec<Split> {
    folds
        .into_iter()
        .map(|test| {
            let mut held_out = vec![false; n];
            for &i in &test {
                held_out[i] = true;
            }
            Split {
                train: (0..n).filter(|&i| !held_out[i]).collect(),
                test,
            }
        })
        .collect()
}

/// Seeded stratification, distributing each class across folds.
pub fn stratified_k_fold(y: &Labels, count: usize, seed: u32) -> Result<Vec<Split>> {
    let mut rng = Mt19937::new(seed);
    let ids = crate::stratified_ids(y, count, Some(&mut rng), true)?;
    let mut folds = vec![Vec::new(); count];
    for (i, &fold) in ids.iter().enumerate() {
        folds[fold].push(i);
    }
    Ok(from_test_folds(y.len(), folds))
}

/// Seeded group folds. Whole groups are greedily assigned to the smallest fold;
/// equal-sized groups are shuffled before assignment.
pub fn group_k_fold(groups: &[usize], count: usize, seed: u32) -> Result<Vec<Split>> {
    let mut by_group: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (i, &group) in groups.iter().enumerate() {
        by_group.entry(group).or_default().push(i);
    }
    if count < 2 || count > by_group.len() {
        return Err("require 2 <= folds <= number of groups");
    }
    let mut grouped: Vec<_> = by_group.into_values().collect();
    Mt19937::new(seed).shuffle(&mut grouped);
    grouped.sort_by_key(|g| std::cmp::Reverse(g.len()));
    let mut folds = vec![Vec::new(); count];
    for group in grouped {
        let fold = (0..count).min_by_key(|&i| (folds[i].len(), i)).unwrap();
        folds[fold].extend(group);
    }
    for fold in &mut folds {
        fold.sort_unstable();
    }
    Ok(from_test_folds(groups.len(), folds))
}

fn valid_times(times: &[f64]) -> bool {
    times.iter().all(|t| t.is_finite()) && times.windows(2).all(|w| w[0] < w[1])
}

/// Expanding-window time splits with equally sized test windows.
///
/// Timestamps must be finite and strictly increasing, so even equal-time rows
/// cannot straddle a boundary. `gap` rows immediately before each test are
/// excluded from training. The first training window receives the remainder.
/// For fixed-width training windows, see [`walk_forward`].
pub fn time_series_split(times: &[f64], count: usize, gap: usize) -> Result<Vec<Split>> {
    if count < 2 || count >= times.len() || !valid_times(times) {
        return Err("require strictly increasing finite times and 2 <= folds < samples");
    }
    let size = times.len() / (count + 1);
    let first = times.len() - count * size;
    if gap >= first {
        return Err("gap leaves an empty training window");
    }
    Ok((0..count)
        .map(|fold| {
            let start = first + fold * size;
            Split {
                train: (0..start - gap).collect(),
                test: (start..start + size).collect(),
            }
        })
        .collect())
}

/// A pair of half-open row ranges. Convert to [`Split`] to materialize
/// the two index vectors for an estimator that needs explicit folds.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WindowSplit {
    pub train: Range<usize>,
    pub test: Range<usize>,
}

impl From<WindowSplit> for Split {
    fn from(window: WindowSplit) -> Self {
        Self {
            train: window.train.collect(),
            test: window.test.collect(),
        }
    }
}

/// Iterate over complete, fixed-width training and test windows in O(1) space.
///
/// The first training range starts at row zero. Both ranges advance by
/// `stride` rows, skipping `gap` rows between training and testing. Widths
/// and stride are positive row counts, independent of elapsed time. All
/// timestamps must be finite and strictly increasing. A partial final
/// window is dropped; at least one complete window is required.
///
/// If `stride < test_size`, overlapping test rows appear once per forecast
/// origin. Averaging the window MSEs then gives each forecast equal weight.
/// If `stride > test_size`, some rows between tests are left unscored.
pub fn walk_forward(
    times: &[f64],
    train_size: usize,
    gap: usize,
    test_size: usize,
    stride: usize,
) -> Result<impl ExactSizeIterator<Item = WindowSplit> + DoubleEndedIterator + Clone + use<>> {
    if train_size == 0 || test_size == 0 || stride == 0 {
        return Err("training width, test width and stride must be positive");
    }
    let width = train_size
        .checked_add(gap)
        .and_then(|n| n.checked_add(test_size))
        .ok_or("window width overflow")?;
    if width > times.len() {
        return Err("no complete training and test window");
    }
    if !valid_times(times) {
        return Err("require strictly increasing finite times");
    }
    // Bound the last start before multiplying. Even a stride of usize::MAX
    // is valid: only the first window fits and no second start is computed.
    let count = 1 + (times.len() - width) / stride;
    Ok((0..count).map(move |i| {
        let start = i * stride;
        let end = start + train_size;
        WindowSplit {
            train: start..end,
            test: end + gap..start + width,
        }
    }))
}

/// Types with row-wise selection for search. Implementations must preserve order.
pub trait SelectRows: Sized {
    fn nrows(&self) -> usize;
    fn select_rows(&self, indices: &[usize]) -> Result<Self>;
}

impl<T: Clone> SelectRows for Array1<T> {
    fn nrows(&self) -> usize {
        self.len()
    }
    fn select_rows(&self, indices: &[usize]) -> Result<Self> {
        if indices.iter().any(|&i| i >= self.len()) {
            return Err("row index out of range");
        }
        Ok(self.select(Axis(0), indices))
    }
}

impl<T: Clone> SelectRows for Array2<T> {
    fn nrows(&self) -> usize {
        self.nrows()
    }
    fn select_rows(&self, indices: &[usize]) -> Result<Self> {
        if indices.iter().any(|&i| i >= self.nrows()) {
            return Err("row index out of range");
        }
        Ok(self.select(Axis(0), indices))
    }
}

impl<T: Clone> SelectRows for MixedData<T> {
    fn nrows(&self) -> usize {
        self.numerical.nrows()
    }
    fn select_rows(&self, indices: &[usize]) -> Result<Self> {
        if self.numerical.nrows() != self.categorical.nrows() {
            return Err("expected aligned rows");
        }
        if indices.iter().any(|&i| i >= self.numerical.nrows()) {
            return Err("row index out of range");
        }
        Ok(Self {
            numerical: self.numerical.select(Axis(0), indices),
            categorical: self.categorical.select(Axis(0), indices),
        })
    }
}

/// Score optimization direction; scores are never silently negated.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Direction {
    Minimize,
    Maximize,
}

/// Fold scores and their unweighted arithmetic mean, in candidate order.
#[derive(Debug)]
pub struct CandidateResult {
    pub fold_scores: Vec<f64>,
    pub mean_score: f64,
}

impl CandidateResult {
    fn new(folds: usize) -> Self {
        Self {
            fold_scores: Vec::with_capacity(folds),
            mean_score: 0.,
        }
    }

    fn record(&mut self, value: f64) -> Result<()> {
        if !value.is_finite() {
            return Err("scorer must return a finite value");
        }
        self.fold_scores.push(value);
        Ok(())
    }
}

// Dividing each score first can lose a small fold twice: once to rounding
// the division, then to cancellation. Keep low parts through the final divide.
fn fold_mean(scores: &[f64]) -> f64 {
    weighted_fold_mean(scores, None)
}

fn weighted_fold_mean(scores: &[f64], sizes: Option<&[usize]>) -> f64 {
    // Validation appearances are backed by the owned test-index vectors.
    let count = sizes.map_or(scores.len(), |w| w.iter().sum());
    let n = count as f64;
    let reduce = |scale: f64| {
        let (mut sum, mut tail) = (0., 0.);
        for (i, &score) in scores.iter().enumerate() {
            let value = score * scale;
            let term = if let Some(w) = sizes {
                let size = w[i] as f64;
                let product = value * size;
                tail += value.mul_add(size, -product);
                product
            } else {
                value
            };
            let next = sum + term;
            tail += roundoff(sum, term, next);
            sum = next;
        }
        let total = sum + tail;
        let low = roundoff(sum, tail, total);
        let mean = total / n;
        (mean + ((-mean).mul_add(n, total) + low) / n) / scale
    };
    let mean = reduce(1.);
    if mean.is_finite() {
        return mean;
    }
    // A finite mean need not have a representable sum. Only on overflow,
    // retry in power-of-two units with enough headroom for every partial sum.
    reduce(0.5 / count.next_power_of_two() as f64)
}

fn best_candidate(candidates: &mut [CandidateResult], direction: Direction) -> Result<usize> {
    let mut best = 0;
    for i in 0..candidates.len() {
        let mean = fold_mean(&candidates[i].fold_scores);
        if !mean.is_finite() {
            return Err("mean score must be finite");
        }
        candidates[i].mean_score = mean;
        if match direction {
            Direction::Minimize => mean < candidates[best].mean_score,
            Direction::Maximize => mean > candidates[best].mean_score,
        } {
            best = i;
        }
    }
    Ok(best)
}

/// The first candidate wins exact ties. `best_estimator` is refitted on all rows.
pub struct GridSearchResult<F> {
    pub candidates: Vec<CandidateResult>,
    pub best_index: usize,
    pub best_estimator: F,
}

fn validate_splits(n: usize, splits: &[Split]) -> Result<()> {
    if splits.len() < 2 {
        return Err("require at least two splits");
    }
    validate_partitions(n, splits)
}

// A single explicit holdout is also useful to the estimator-specific paths.
// Rows may be omitted (a time gap) or appear in multiple different folds.
pub(crate) fn validate_partitions(n: usize, splits: &[Split]) -> Result<()> {
    if splits.is_empty() {
        return Err("expected at least one validation split");
    }
    let mut seen = vec![false; n];
    for split in splits {
        if split.train.is_empty() || split.test.is_empty() {
            return Err("training and test sets must be nonempty");
        }
        for &i in split.train.iter().chain(&split.test) {
            if i >= n || std::mem::replace(&mut seen[i], true) {
                return Err("split indices must be in range and unique");
            }
        }
        for &i in split.train.iter().chain(&split.test) {
            seen[i] = false;
        }
    }
    Ok(())
}

/// Ordered configurations and cross-validation splits for a grid search.
pub struct GridSearchCV<P> {
    pub candidates: Vec<P>,
    pub direction: Direction,
    pub splits: Vec<Split>,
}

impl<P> GridSearchCV<P> {
    pub fn new(candidates: Vec<P>, direction: Direction, splits: Vec<Split>) -> Self {
        Self {
            candidates,
            direction,
            splits,
        }
    }

    /// Evaluate configurations in order, then refit the best on all rows.
    /// Errors propagate immediately. `fit` must create a fresh model each time.
    pub fn fit<X, Y, F, O>(
        &self,
        x: &X,
        y: &Y,
        fit: impl Fn(&P, &X, &Y) -> Result<F>,
        predict: impl Fn(&F, &X) -> Result<O>,
        score: impl Fn(&Y, &O) -> Result<f64>,
    ) -> Result<GridSearchResult<F>>
    where
        X: SelectRows,
        Y: SelectRows,
    {
        if x.nrows() != y.nrows() || self.candidates.is_empty() {
            return Err("expected aligned rows and nonempty candidates");
        }
        validate_splits(x.nrows(), &self.splits)?;
        let mut results = Vec::with_capacity(self.candidates.len());
        for candidate in &self.candidates {
            let mut result = CandidateResult::new(self.splits.len());
            for split in &self.splits {
                let train_x = x.select_rows(&split.train)?;
                let train_y = y.select_rows(&split.train)?;
                let model = fit(candidate, &train_x, &train_y)?;
                let test_x = x.select_rows(&split.test)?;
                let test_y = y.select_rows(&split.test)?;
                let prediction = predict(&model, &test_x)?;
                result.record(score(&test_y, &prediction)?)?;
            }
            results.push(result);
        }
        let best_index = best_candidate(&mut results, self.direction)?;
        let best_estimator = fit(&self.candidates[best_index], x, y)?;
        Ok(GridSearchResult {
            candidates: results,
            best_index,
            best_estimator,
        })
    }
}
