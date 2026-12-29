//! Compare fixed binary forecasts on the same resampled groups.
use super::binary_calibration::squared_error;
use super::binary_log_loss::loss;
use super::cluster_bootstrap::{empirical_index, sampled};
use crate::binary_units::{integer, mean};
use crate::{Labels, Result, Vector};
use num_bigint::BigInt;
use std::collections::HashMap;

/// Incumbent loss minus candidate loss. Positive values favor the candidate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BinaryLossChange {
    pub brier: f64,
    pub log_loss: f64,
}

/// Whole-group resampling at fixed predictions. This excludes uncertainty
/// from model training and selection. Both losses retain single-class draws.
#[derive(Debug, PartialEq)]
pub struct BinaryLossBootstrapReport {
    pub groups: usize,
    pub observed: BinaryLossChange,
    /// Brier changes by row and log loss changes by column. Each axis is
    /// ordered candidate worse, tied, better, by sign of the returned change.
    pub joint: [[usize; 3]; 3],
    draws: Vec<BinaryLossChange>,
}

impl BinaryLossBootstrapReport {
    /// Both changes for each draw in input order.
    pub fn draws(&self) -> &[BinaryLossChange] {
        &self.draws
    }

    /// Marginal inverse empirical CDFs without interpolation. Select the
    /// first rank whose cumulative fraction reaches `p` (minimum at zero).
    /// The two values can come from different draws.
    pub fn quantile(&self, p: f64) -> Result<BinaryLossChange> {
        let index = empirical_index(self.draws.len(), p)?;
        let mut values = self.draws.clone();
        let brier = values
            .select_nth_unstable_by(index, |a, b| a.brier.total_cmp(&b.brier))
            .1
            .brier;
        let log_loss = values
            .select_nth_unstable_by(index, |a, b| a.log_loss.total_cmp(&b.log_loss))
            .1
            .log_loss;
        Ok(BinaryLossChange { brier, log_loss })
    }
}

// Sum the rounded per-row losses in units of the smallest f64 so cancellation
// and reordering rows cannot change which model wins a draw.
const UNIT: i32 = -1074;

#[derive(Debug, Default)]
struct Totals {
    rows: usize,
    brier: BigInt,
    log_loss: BigInt,
}

impl Totals {
    fn add(&mut self, group: &Self, count: usize) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        self.rows = group
            .rows
            .checked_mul(count)
            .and_then(|n| self.rows.checked_add(n))
            .ok_or("resampled row count overflow")?;
        if count == 1 {
            self.brier += &group.brier;
            self.log_loss += &group.log_loss;
        } else {
            self.brier += &group.brier * count;
            self.log_loss += &group.log_loss * count;
        }
        Ok(())
    }

    fn change(&self) -> Result<BinaryLossChange> {
        if self.rows == 0 {
            return Err("expected at least one sampled row");
        }
        Ok(BinaryLossChange {
            brier: mean(&self.brier, UNIT, self.rows),
            log_loss: mean(&self.log_loss, UNIT, self.rows),
        })
    }
}

/// Compare class-1 probabilities by resampling whole groups with replacement.
/// Every sampled row has equal weight, including repeats of the same group.
/// Preparation makes one pass over the rows, then sorts the distinct keys.
/// Storage and work per draw are linear in the number of groups. Reports
/// additionally store one pair of changes per draw.
///
/// ```
/// use sklearn_rust::{array, metrics::PairedBinaryLossBootstrap};
/// let plan = PairedBinaryLossBootstrap::new(
///     &array![0, 1, 0], &array![0.3, 0.6, 0.2], &array![0.1, 0.8, 0.3], &[9, 4, 9],
/// )?;
/// assert_eq!(plan.groups(), &[4, 9]);
/// let report = plan.resample([[2, 0], [1, 1], [0, 2]])?;
/// assert!(report.draws()[0].brier > 0.0);
/// assert_eq!(report.draws()[1], plan.observed());
/// # Ok::<(), sklearn_rust::Error>(())
/// ```
#[derive(Debug)]
pub struct PairedBinaryLossBootstrap {
    keys: Vec<usize>,
    groups: Vec<Totals>,
    observed: BinaryLossChange,
}

impl PairedBinaryLossBootstrap {
    /// Supply a group key and two finite probabilities in [0, 1] for each
    /// binary label. Only log loss clips the observed class probability,
    /// as in [`binary_log_loss`](fn@crate::metrics::binary_log_loss).
    pub fn new(
        y: &Labels,
        incumbent: &Vector,
        candidate: &Vector,
        groups: &[usize],
    ) -> Result<Self> {
        if y.is_empty()
            || y.len() != incumbent.len()
            || y.len() != candidate.len()
            || y.len() != groups.len()
        {
            return Err("expected nonempty labels, probabilities and groups of equal length");
        }
        let mut grouped = HashMap::<usize, Totals>::new();
        for (i, &key) in groups.iter().enumerate() {
            let group = grouped.entry(key).or_default();
            let (label, a, b) = (y[i], incumbent[i], candidate[i]);
            group.rows += 1;
            group.brier +=
                integer(squared_error(label, a)?, UNIT) - integer(squared_error(label, b)?, UNIT);
            group.log_loss += integer(loss(label, a)?, UNIT) - integer(loss(label, b)?, UNIT);
        }
        let mut pairs: Vec<_> = grouped.into_iter().collect();
        pairs.sort_unstable_by_key(|(key, _)| *key);
        let (keys, groups): (Vec<_>, Vec<_>) = pairs.into_iter().unzip();
        let mut all = Totals::default();
        for group in &groups {
            all.add(group, 1)?;
        }
        Ok(Self {
            keys,
            groups,
            observed: all.change()?,
        })
    }

    /// Ascending key order, as in [`PairedAucBootstrap`](crate::metrics::PairedAucBootstrap).
    pub fn groups(&self) -> &[usize] {
        &self.keys
    }

    /// Changes on the original rows, with every group taken once.
    pub fn observed(&self) -> BinaryLossChange {
        self.observed
    }

    /// One multiplicity per key in [`Self::groups`] order. Any nonempty
    /// draw is allowed if the repeated row count fits in `usize`.
    pub fn difference(&self, counts: &[usize]) -> Result<BinaryLossChange> {
        if counts.len() != self.groups.len() {
            return Err("expected one multiplicity per group");
        }
        let mut total = Totals::default();
        for (group, &count) in self.groups.iter().zip(counts) {
            total.add(group, count)?;
        }
        total.change()
    }

    /// Evaluate a nonempty sequence of explicit draws. An invalid draw
    /// fails the entire report.
    pub fn resample<I, T>(&self, draws: I) -> Result<BinaryLossBootstrapReport>
    where
        I: IntoIterator<Item = T>,
        T: AsRef<[usize]>,
    {
        self.summarize(
            draws
                .into_iter()
                .map(|counts| self.difference(counts.as_ref())),
        )
    }

    /// Draw as many groups as there are distinct keys per replicate, using
    /// the same seeded sampler as [`PairedAucBootstrap`](crate::metrics::PairedAucBootstrap).
    pub fn sample(&self, draws: usize, seed: u32) -> Result<BinaryLossBootstrapReport> {
        self.summarize(sampled(self.keys.len(), draws, seed, |counts| {
            self.difference(counts)
        }))
    }

    fn summarize(
        &self,
        source: impl Iterator<Item = Result<BinaryLossChange>>,
    ) -> Result<BinaryLossBootstrapReport> {
        let mut draws = Vec::new();
        draws
            .try_reserve(source.size_hint().0)
            .map_err(|_| "too many bootstrap draws")?;
        let mut joint = [[0; 3]; 3];
        let index = |x: f64| usize::from(x >= 0.) + usize::from(x > 0.);
        for change in source {
            let pair = change?;
            joint[index(pair.brier)][index(pair.log_loss)] += 1;
            draws.push(pair);
        }
        if draws.is_empty() {
            return Err("expected at least one bootstrap draw");
        }
        Ok(BinaryLossBootstrapReport {
            groups: self.groups.len(),
            observed: self.observed,
            joint,
            draws,
        })
    }
}
