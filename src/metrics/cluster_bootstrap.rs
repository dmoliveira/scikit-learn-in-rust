use super::binary_ranking::{auc_positive, concordance};
use crate::{Labels, Result, Vector, mt19937::Mt19937};

mod mixes;
pub use mixes::AucMixTable;

#[cfg(all(test, any(target_os = "linux", target_os = "macos")))]
mod profile;

pub(super) fn validate_counts(counts: &[usize], groups: usize) -> Result<()> {
    if counts.len() != groups
        || counts.iter().try_fold(0usize, |a, &b| a.checked_add(b)) != Some(groups)
    {
        return Err("expected one multiplicity per group, summing to the number of groups");
    }
    Ok(())
}

/// Zero-based marginal quantile index for a nonempty set of draws.
pub(super) fn empirical_index(n: usize, p: f64) -> Result<usize> {
    if !(0.0..=1.0).contains(&p) {
        return Err("expected a quantile probability in [0, 1]");
    }
    // Find the first step reaching p. Multiplication can move a jump
    // one rank to the right, e.g. 0.14 * 100 = 14.000000000000002.
    let (mut lo, mut hi) = (1, n);
    while lo < hi {
        let mid = usize::midpoint(lo, hi);
        if mid as f64 / (n as f64) < p {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    Ok(lo - 1)
}

pub(super) fn sampled<T>(
    groups: usize,
    draws: usize,
    seed: u32,
    mut evaluate: impl FnMut(&[usize]) -> T,
) -> impl ExactSizeIterator<Item = T> {
    let mut rng = Mt19937::new(seed);
    let mut counts = vec![0; groups];
    (0..draws).map(move |_| {
        counts.fill(0);
        for _ in 0..groups {
            counts[rng.interval(groups - 1)] += 1;
        }
        evaluate(&counts)
    })
}

/// Evaluate several fixed-prediction metrics on the same whole-group draws.
///
/// Pass the distinct ascending keys returned by a plan's `groups()` method.
/// Check that the keys match across plans. For `G` keys each attempt samples
/// `G` indices with replacement, in the same order as the plans' `sample`
/// methods. `evaluate` borrows one reusable slice of multiplicities in key
/// order. It can return a summary, or `counts.to_vec()` to keep the draw.
/// The iterator is lazy and never retries an undefined metric. Empty keys,
/// repeated or unordered keys, and zero attempts are errors.
///
/// ```
/// use sklearn_rust::{array, metrics::{
///     PairedAucBootstrap, PairedAveragePrecisionBootstrap, group_bootstrap_draws,
/// }};
/// let groups = [8, 8, 3, 9, 3, 8];
/// let y = array![0, 1, 0, 1, 0, 1];
/// let a = array![1., 1., 1., 4., 2., 0.];
/// let b = array![1., 4., 4., 0., 0., 4.];
/// let auc = PairedAucBootstrap::new(&y, &a, &b, &groups)?;
/// let ap = PairedAveragePrecisionBootstrap::new(&y, &a, &b, &groups)?;
/// assert_eq!(auc.groups(), ap.groups());
/// let draws = group_bootstrap_draws(auc.groups(), 50, 42, |counts| {
///     Ok::<_, sklearn_rust::Error>((auc.difference(counts)?, ap.difference(counts)?))
/// })?;
/// let mut wins = 0;
/// for draw in draws {
///     if let (Some(u), Some(v)) = draw? {
///         wins += usize::from(u > 0. && v > 0.);
///     }
/// }
/// assert_eq!(wins, 16);
/// # Ok::<_, sklearn_rust::Error>(())
/// ```
pub fn group_bootstrap_draws<T>(
    keys: &[usize],
    draws: usize,
    seed: u32,
    evaluate: impl FnMut(&[usize]) -> T,
) -> Result<impl ExactSizeIterator<Item = T>> {
    if keys.is_empty() || !keys.is_sorted_by(|a, b| a < b) {
        return Err("expected nonempty strictly increasing group keys");
    }
    if draws == 0 {
        return Err("expected at least one bootstrap draw");
    }
    Ok(sampled(keys.len(), draws, seed, evaluate))
}

/// Sensitivity of first minus second AUC to sampling whole groups. This
/// conditions on fixed predictions and omits fitting and selection uncertainty.
/// The win fraction is descriptive; it is not a significance test.
#[derive(Debug, PartialEq)]
pub struct AucBootstrapReport {
    pub observed: f64,
    pub attempted: usize,
    pub valid: usize,
    pub undefined: usize,
    pub wins: usize,
    pub ties: usize,
    pub losses: usize,
    differences: Vec<f64>,
}

impl AucBootstrapReport {
    /// Linear interpolation at `(valid - 1) * probability` in sorted order.
    /// No valid draws gives `None`, a point mass gives that one value.
    pub fn quantile(&self, probability: f64) -> Result<Option<f64>> {
        if !(0.0..=1.0).contains(&probability) {
            return Err("expected a quantile probability in [0, 1]");
        }
        let d = &self.differences;
        if d.is_empty() {
            return Ok(None);
        }
        let index = probability * (d.len() - 1) as f64;
        let left = d[index.floor() as usize];
        let right = d[index.ceil() as usize];
        Ok(Some(left + index.fract() * (right - left)))
    }

    /// Distinguish a constant observed distribution from no support at all.
    pub fn is_degenerate(&self) -> Option<bool> {
        Some(self.differences.first()? == self.differences.last()?)
    }
}

/// The fixed-prediction change for one set of positive-negative pairs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AucPairPartition {
    /// Number of positive-negative pairs in this partition.
    pub pairs: u128,
    /// First minus second in twice-concordance credits; a tie earns one.
    pub double_credit_change: i128,
    /// Change divided by twice this partition's pair count, or `None` if empty.
    pub conditional_change: Option<f64>,
    /// Change divided by twice the pair count across all partitions.
    pub pooled_contribution: f64,
}

impl AucPairPartition {
    fn new(pairs: u128, change: i128, total: u128) -> Self {
        Self {
            pairs,
            double_credit_change: change,
            conditional_change: (pairs != 0).then(|| change as f64 / (2 * pairs) as f64),
            pooled_contribution: change as f64 / (2 * total) as f64,
        }
    }
}

/// Partition a pooled first-minus-second AUC change without refitting models.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PairedAucDecomposition {
    pub within: AucPairPartition,
    pub between: AucPairPartition,
    pub total: AucPairPartition,
}

/// One ordered positive-group/negative-group cell from a prepared draw table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AucGroupPair {
    pub positive_group: usize,
    pub negative_group: usize,
    pub pairs: u128,
    /// First minus second in twice-concordance credits.
    pub double_credit_change: i128,
}

struct PartitionCounts {
    total_credit: u128,
    within_credit: u128,
    total_pairs: u128,
    within_pairs: u128,
}

#[derive(Debug)]
struct Order {
    rows: Vec<(usize, usize)>,
    ends: Vec<usize>,
}

impl Order {
    fn new(scores: &Vector, codes: &[(usize, usize)]) -> Self {
        let mut ids: Vec<_> = (0..scores.len()).collect();
        ids.sort_unstable_by(|&i, &j| scores[i].total_cmp(&scores[j]));
        let mut ends = Vec::new();
        let mut rows = Vec::with_capacity(ids.len());
        // Both signs of zero are adjacent and compare equal here.
        for tie in ids.chunk_by(|&i, &j| scores[i] == scores[j]) {
            rows.extend(tie.iter().map(|&i| codes[i]));
            ends.push(rows.len());
        }
        Self { rows, ends }
    }

    fn count(&self, multiplicities: &[usize]) -> (u128, usize) {
        let mut start = 0;
        concordance(self.ends.iter().map(|&end| {
            let mut pair = [0; 2];
            for &(group, label) in &self.rows[start..end] {
                pair[label] += multiplicities[group];
            }
            start = end;
            pair
        }))
    }

    // Process complete tie blocks before adding their negatives to the
    // per-group lower counts. The only scratch is indexed by observed groups.
    fn partition_counts(&self, sizes: &[usize]) -> PartitionCounts {
        let mut below = vec![0usize; sizes.len()];
        let mut tied = vec![0usize; sizes.len()];
        let (mut start, mut negatives) = (0, 0usize);
        let (mut total_credit, mut within_credit) = (0u128, 0u128);
        for &end in &self.ends {
            let block = &self.rows[start..end];
            start = end;
            let mut equal_negatives = 0usize;
            for &(group, label) in block {
                if label == 0 {
                    tied[group] += 1;
                    equal_negatives += 1;
                }
            }
            let mut positives = 0usize;
            for &(group, label) in block {
                if label == 1 {
                    within_credit += 2 * below[group] as u128 + tied[group] as u128;
                    positives += 1;
                }
            }
            total_credit += positives as u128 * (2 * negatives as u128 + equal_negatives as u128);
            for &(group, label) in block {
                if label == 0 {
                    below[group] += 1;
                    tied[group] = 0;
                }
            }
            negatives += equal_negatives;
        }
        let total_pairs = negatives as u128 * (self.rows.len() - negatives) as u128;
        let within_pairs = sizes
            .iter()
            .zip(below)
            .map(|(&size, neg)| neg as u128 * (size - neg) as u128)
            .sum();
        PartitionCounts {
            total_credit,
            within_credit,
            total_pairs,
            within_pairs,
        }
    }

    // Indexed by positive group, then negative group. A tied pair adds
    // one, and a strict win adds two. The second ordering subtracts.
    fn add_pair_counts(&self, groups: usize, sign: i128, table: &mut [i128]) -> Vec<usize> {
        let mut below = vec![0; groups];
        let mut tied = vec![0; groups];
        let mut start = 0;
        for &end in &self.ends {
            let block = &self.rows[start..end];
            start = end;
            for &(group, label) in block {
                if label == 0 {
                    tied[group] += 1;
                }
            }
            for &(group, label) in block {
                if label == 1 {
                    let row = &mut table[group * groups..(group + 1) * groups];
                    for ((cell, &lower), &equal) in row.iter_mut().zip(&below).zip(&tied) {
                        *cell += sign * (2 * lower as i128 + equal as i128);
                    }
                }
            }
            for &(group, label) in block {
                if label == 0 {
                    below[group] += 1;
                    tied[group] = 0;
                }
            }
        }
        below
    }
}

/// Cache both ascending score orders and their tie blocks once. The higher
/// of exactly two labels is positive. Each group draw repeats every member
/// row, so larger groups contribute more rows. Both scores use the same draw.
///
/// ```
/// use sklearn_rust::{array, metrics::PairedAucBootstrap};
/// let groups = [10,10,20,20,30,30];
/// let plan = PairedAucBootstrap::new(&array![1,0,1,0,1,0],
///     &array![1.,1.,2.,1.,3.,0.], &array![4.,1.,0.,2.,0.,2.], &groups)?;
/// assert_eq!(plan.difference(&[3,0,0])?, Some(-0.5));
/// let report = plan.sample(2_000, 42)?;
/// assert_eq!(report.observed, 5. / 9.);
/// assert_eq!(report.valid, 2_000);
/// # Ok::<(), sklearn_rust::Error>(())
/// ```
#[derive(Debug)]
pub struct PairedAucBootstrap {
    keys: Vec<usize>,
    sizes: Vec<usize>,
    first: Order,
    second: Order,
}

const MAX_TABLE_GROUPS: usize = 128;
const MAX_TABLE_WORK: usize = 16_000_000;

/// An owned group-pair table for repeated draws of a [`PairedAucBootstrap`].
///
/// Its integer counts give exactly the same differences as the sorted scan.
/// It retains no per-observation predictions, so the original plan can be
/// dropped once this table is prepared.
#[derive(Debug)]
pub struct AucDrawTable {
    keys: Vec<usize>,
    classes: Vec<(usize, usize)>,
    pairs: Vec<i128>,
}

impl PairedAucBootstrap {
    pub fn new(y: &Labels, first: &Vector, second: &Vector, groups: &[usize]) -> Result<Self> {
        let hi = auc_positive(y, first)?;
        auc_positive(y, second)?;
        if y.len() != groups.len() {
            return Err("expected one group per observation");
        }
        let mut keys = groups.to_vec();
        keys.sort_unstable();
        keys.dedup();
        let mut sizes = vec![0usize; keys.len()];
        let codes: Vec<_> = groups
            .iter()
            .zip(y)
            .map(|(id, &label)| {
                let g = keys.binary_search(id).unwrap();
                sizes[g] += 1;
                (g, usize::from(label == hi))
            })
            .collect();
        // Even drawing the largest group every time must fit the counters.
        keys.len()
            .checked_mul(*sizes.iter().max().unwrap())
            .ok_or("resampled row count overflow")?;
        Ok(Self {
            keys,
            sizes,
            first: Order::new(first, &codes),
            second: Order::new(second, &codes),
        })
    }

    /// Explicit multiplicities use this ascending order of distinct keys.
    pub fn groups(&self) -> &[usize] {
        &self.keys
    }

    /// Partition first minus second AUC into within- and between-group pairs.
    ///
    /// The cached tie blocks are swept once per ranking using O(groups)
    /// scratch and O(rows + groups) work. No group-pair table is prepared.
    /// Integer credits are subtracted before conversion to `f64`. This
    /// describes the supplied fixed predictions, not future fits or selection.
    ///
    /// ```
    /// use sklearn_rust::{array, metrics::PairedAucBootstrap};
    /// let plan = PairedAucBootstrap::new(
    ///     &array![0, 0, 1, 1], &array![0., 0., 1., 1.],
    ///     &array![1., 1., 0., 0.], &[3, 3, 9, 9])?;
    /// let report = plan.decompose();
    /// assert_eq!(report.within.conditional_change, None);
    /// assert_eq!(report.within.pooled_contribution, 0.);
    /// assert_eq!(report.between.conditional_change, Some(1.));
    /// # Ok::<_, sklearn_rust::Error>(())
    /// ```
    pub fn decompose(&self) -> PairedAucDecomposition {
        let first = self.first.partition_counts(&self.sizes);
        let second = self.second.partition_counts(&self.sizes);
        debug_assert_eq!(first.total_pairs, second.total_pairs);
        debug_assert_eq!(first.within_pairs, second.within_pairs);
        // Both credits are at most 2 * positives * negatives, below i128::MAX
        // when the row count fits a 64-bit usize. Subtract before converting.
        let total = first.total_credit as i128 - second.total_credit as i128;
        let within = first.within_credit as i128 - second.within_credit as i128;
        let between = total - within;
        PairedAucDecomposition {
            within: AucPairPartition::new(first.within_pairs, within, first.total_pairs),
            between: AucPairPartition::new(
                first.total_pairs - first.within_pairs,
                between,
                first.total_pairs,
            ),
            total: AucPairPartition::new(first.total_pairs, total, first.total_pairs),
        }
    }

    /// Prepare the group-pair table for many draws with few groups. Preparing
    /// costs O(rows × groups) and retains O(groups²) counts. Reject more than
    /// 128 groups or more than 16 million row-group combinations per ranking.
    /// Use [`Self::difference`], [`Self::resample`] or [`Self::sample`] for
    /// short runs or inputs outside these bounds.
    ///
    /// ```
    /// use sklearn_rust::{array, metrics::PairedAucBootstrap};
    /// let plan = PairedAucBootstrap::new(&array![1,0,1,0],
    ///     &array![1.,0.,1.,0.], &array![0.,1.,0.,1.], &[10,10,20,20])?;
    /// let table = plan.prepare_draws()?;
    /// assert_eq!(table.sample(32, 42)?, plan.sample(32, 42)?);
    /// assert_eq!(table.difference(&[0,2])?, Some(1.));
    /// # Ok::<_, sklearn_rust::Error>(())
    /// ```
    pub fn prepare_draws(&self) -> Result<AucDrawTable> {
        self.prepare_table(None)
    }

    fn prepare_table(&self, first_credit: Option<&mut Vec<i128>>) -> Result<AucDrawTable> {
        let groups = self.keys.len();
        if groups > MAX_TABLE_GROUPS || self.first.rows.len() > MAX_TABLE_WORK / groups {
            return Err(
                "AUC draw table exceeds its group or preparation work limit; use the sorted scan",
            );
        }
        let mut pairs = vec![0; groups * groups];
        let negative = self.first.add_pair_counts(groups, 1, &mut pairs);
        if let Some(first) = first_credit {
            first.clone_from(&pairs);
        }
        self.second.add_pair_counts(groups, -1, &mut pairs);
        let classes = self
            .sizes
            .iter()
            .zip(negative)
            .map(|(&n, neg)| (neg, n - neg))
            .collect();
        Ok(AucDrawTable {
            keys: self.keys.clone(),
            classes,
            pairs,
        })
    }

    /// Exactly G draws from G groups. A single-class draw is undefined.
    pub fn difference(&self, counts: &[usize]) -> Result<Option<f64>> {
        validate_counts(counts, self.keys.len())?;
        let n: usize = self.sizes.iter().zip(counts).map(|(s, c)| s * c).sum();
        let (a, neg) = self.first.count(counts);
        if neg == 0 || neg == n {
            return Ok(None);
        }
        let (b, _) = self.second.count(counts);
        // Take the integer difference before conversion, so rounding two
        // near-equal AUCs cannot turn a win or loss into a tie.
        Ok(Some(normalize_gap(a as i128 - b as i128, neg, n - neg)))
    }

    /// Stream explicit multiplicity vectors. Repeated draws count separately.
    pub fn resample<I, T>(&self, draws: I) -> Result<AucBootstrapReport>
    where
        I: IntoIterator<Item = T>,
        T: AsRef<[usize]>,
    {
        summarize(
            self.keys.len(),
            draws.into_iter().map(|d| self.difference(d.as_ref())),
            |counts| self.difference(counts),
        )
    }

    /// MT19937 with masked rejection sampling of uniform group indices.
    /// Uses one G-element count vector and retains one scalar per valid
    /// draw for quantiles. Never replaces a single-class draw.
    pub fn sample(&self, draws: usize, seed: u32) -> Result<AucBootstrapReport> {
        sample_report(self.keys.len(), draws, seed, |counts| {
            self.difference(counts)
        })
    }
}

impl AucDrawTable {
    /// Multiplicities use the same ascending group keys as the sorted scan.
    pub fn groups(&self) -> &[usize] {
        &self.keys
    }

    /// Iterate every ordered cell, including empty cells, without allocation.
    ///
    /// Positive-group keys vary slowest and negative-group keys fastest;
    /// both use the ascending order returned by [`Self::groups`]. Values
    /// describe the original observations, before any resampling draw.
    pub fn group_pairs(
        &self,
    ) -> impl ExactSizeIterator<Item = AucGroupPair> + DoubleEndedIterator + '_ {
        let groups = self.keys.len();
        self.pairs.iter().enumerate().map(move |(index, &change)| {
            let positive = index / groups;
            let negative = index % groups;
            AucGroupPair {
                positive_group: self.keys[positive],
                negative_group: self.keys[negative],
                pairs: self.classes[positive].1 as u128 * self.classes[negative].0 as u128,
                double_credit_change: change,
            }
        })
    }

    /// Evaluate one multiplicity vector in O(groups²) time, without scanning rows.
    /// Single-class draws return `None` as on the sorted path.
    pub fn difference(&self, counts: &[usize]) -> Result<Option<f64>> {
        let groups = self.keys.len();
        validate_counts(counts, groups)?;
        let (neg, pos) = self
            .classes
            .iter()
            .zip(counts)
            .fold((0, 0), |(neg, pos), (&(n, p), &c)| {
                (neg + n * c, pos + p * c)
            });
        if neg == 0 || pos == 0 {
            return Ok(None);
        }
        // Each absolute cell is at most twice its number of positive-negative
        // pairs. The sum of the absolute weighted cells is <= 2*pos*neg,
        // which is below i128::MAX since pos + neg fits usize (at most 64 bits).
        let mut numerator = 0i128;
        for (row, &count) in self.pairs.chunks_exact(groups).zip(counts) {
            if count != 0 {
                let subtotal: i128 = row
                    .iter()
                    .zip(counts)
                    .map(|(&gap, &c)| gap * c as i128)
                    .sum();
                numerator += subtotal * count as i128;
            }
        }
        Ok(Some(normalize_gap(numerator, neg, pos)))
    }

    /// Stream explicit draws; validation and quantiles match the sorted scan.
    pub fn resample<I, T>(&self, draws: I) -> Result<AucBootstrapReport>
    where
        I: IntoIterator<Item = T>,
        T: AsRef<[usize]>,
    {
        summarize(
            self.keys.len(),
            draws.into_iter().map(|d| self.difference(d.as_ref())),
            |counts| self.difference(counts),
        )
    }

    /// Use the same seeded draws and reporting rules as the sorted scan.
    pub fn sample(&self, draws: usize, seed: u32) -> Result<AucBootstrapReport> {
        sample_report(self.keys.len(), draws, seed, |counts| {
            self.difference(counts)
        })
    }
}

fn normalize_gap(gap: i128, neg: usize, pos: usize) -> f64 {
    let denom = 2 * neg as u128 * pos as u128;
    gap as f64 / denom as f64
}

fn sample_report(
    groups: usize,
    draws: usize,
    seed: u32,
    difference: impl Fn(&[usize]) -> Result<Option<f64>>,
) -> Result<AucBootstrapReport> {
    if draws > isize::MAX as usize / size_of::<f64>() {
        return Err("too many bootstrap draws");
    }
    summarize(
        groups,
        sampled(groups, draws, seed, &difference),
        &difference,
    )
}

fn summarize(
    groups: usize,
    draws: impl Iterator<Item = Result<Option<f64>>>,
    difference: impl FnOnce(&[usize]) -> Result<Option<f64>>,
) -> Result<AucBootstrapReport> {
    let mut differences = Vec::new();
    let (mut wins, mut losses, mut undefined) = (0, 0, 0);
    for result in draws {
        if let Some(d) = result? {
            wins += usize::from(d > 0.);
            losses += usize::from(d < 0.);
            differences.push(d);
        } else {
            undefined += 1;
        }
    }
    let valid = differences.len();
    let attempted = valid + undefined;
    if attempted == 0 {
        return Err("expected at least one bootstrap draw");
    }
    differences.sort_unstable_by(f64::total_cmp);
    let observed = difference(&vec![1; groups])?.unwrap();
    Ok(AucBootstrapReport {
        observed,
        attempted,
        valid,
        undefined,
        wins,
        ties: valid - wins - losses,
        losses,
        differences,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn signed_pair_counts_near_the_resampled_row_limit() -> Result<()> {
        // The largest group drawn twice nearly reaches usize::MAX rows,
        // even though such a row allocation is not possible in a test.
        let positive = usize::MAX / 4;
        let negative = positive + 1;
        let gap = 2 * positive as i128 * negative as i128;
        let table = AucDrawTable {
            keys: vec![0, 1],
            classes: vec![(negative, positive); 2],
            pairs: vec![gap, gap, -gap, -gap],
        };
        assert_eq!(table.difference(&[2, 0])?, Some(1.));
        assert_eq!(table.difference(&[0, 2])?, Some(-1.));
        assert_eq!(table.difference(&[1, 1])?.unwrap().to_bits(), 0);
        let cells: Vec<_> = table.group_pairs().collect();
        assert_eq!(cells.len(), 4);
        assert_eq!(cells[0].pairs, positive as u128 * negative as u128);
        assert_eq!((cells[0].positive_group, cells[0].negative_group), (0, 0));
        assert_eq!((cells[2].positive_group, cells[2].negative_group), (1, 0));
        assert_eq!(
            (cells[0].double_credit_change, cells[2].double_credit_change),
            (gap, -gap)
        );
        assert!(table.difference(&[usize::MAX, 1]).is_err());
        Ok(())
    }

    #[test]
    fn partition_ratios_preserve_extreme_integer_counts() {
        let rows = (usize::MAX as u128).min(u64::MAX as u128);
        let positives = rows / 2;
        let negatives = rows - positives;
        let pairs = positives * negatives;
        let gap = 2 * pairs;
        assert!(gap <= i128::MAX as u128);
        let positive = AucPairPartition::new(pairs, gap as i128, pairs);
        let negative = AucPairPartition::new(pairs, -(gap as i128), pairs);
        assert_eq!(
            (positive.conditional_change, positive.pooled_contribution),
            (Some(1.), 1.)
        );
        assert_eq!(
            (negative.conditional_change, negative.pooled_contribution),
            (Some(-1.), -1.)
        );
        let tiny = AucPairPartition::new(pairs, 1, pairs);
        assert!(tiny.conditional_change.unwrap() > 0.);
        let empty = AucPairPartition::new(0, 0, pairs);
        assert_eq!(
            (empty.conditional_change, empty.pooled_contribution),
            (None, 0.)
        );
    }
}
