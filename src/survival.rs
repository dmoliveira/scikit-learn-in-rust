//! Discrete-time outcomes with right censoring. Split **devices** before
//! constructing a training risk set. Keep identifiers, stopping times and
//! failure indicators out of the predictors. At prediction time evaluate
//! every interval for each query, without consulting its future duration.
//!
//! Dropping incomplete intervals can bias the fractions, especially with
//! coarse cuts. These are complete-interval binary labels, not Kaplan–Meier
//! estimates or a model of exposure within a partially observed interval.
//!
//! ```
//! use sklearn_rust::survival::{RiskSet, survival_curve};
//! let risk = RiskSet::new(&[2., 3., 9., 4., 5., 9.],
//!     &[true, true, true, false, false, false], &[2., 5., 9.])?;
//! assert_eq!(risk.rows().count(), 12);
//! let rates: Option<Vec<_>> = risk.intervals().iter().map(|c| c.hazard()).collect();
//! let curve = survival_curve(&rates.ok_or("empty interval")?)?;
//! assert!((curve[2].survival - 5. / 16.).abs() < 1e-14);
//! # Ok::<(), sklearn_rust::Error>(())
//! ```
use crate::Result;

mod concordance;
pub use concordance::{
    Concordance, RiskDirection, StratumConcordance, WithinStratumConcordance, harrell_concordance,
    within_stratum_concordance,
};

/// One binary training outcome in `(previous cut, cut]`, starting at zero.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RiskRow {
    pub row: usize,
    pub interval: usize,
    pub failed: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct IntervalCounts {
    pub end: f64,
    /// Complete negatives plus failures in this interval.
    pub usable: usize,
    pub failures: usize,
    /// Censored strictly between the two ends.
    pub omitted_partial: usize,
    /// Known cumulative failure status, including failures before this interval.
    pub endpoint_support: usize,
}

impl IntervalCounts {
    /// Empty intervals have no observed conditional failure rate.
    pub fn hazard(&self) -> Option<f64> {
        if self.usable == 0 {
            return None;
        }
        Some(self.failures as f64 / self.usable as f64)
    }
}

/// One prefix length and final label per observation. Storage is linear in
/// the number of observations plus cuts, independent of feature width.
#[derive(Debug, Clone)]
pub struct RiskSet {
    spans: Vec<(usize, bool)>,
    intervals: Vec<IntervalCounts>,
    omitted: usize,
}

impl RiskSet {
    /// All subjects start working at time zero. A failure at a cut belongs
    /// to the interval ending there; censoring exactly there supplies a zero.
    /// A later failure contributes zeros through the last cut. A subject
    /// censored at zero contributes nothing; failure at zero is invalid.
    pub fn new(durations: &[f64], failed: &[bool], cuts: &[f64]) -> Result<Self> {
        if durations.is_empty() || durations.len() != failed.len() {
            return Err("expected one failure indicator per nonempty observation");
        }
        if cuts.is_empty()
            || cuts.iter().any(|t| !t.is_finite() || *t <= 0.)
            || cuts.windows(2).any(|w| w[0] >= w[1])
        {
            return Err("expected strictly increasing finite positive cuts");
        }
        let mut intervals: Vec<_> = cuts
            .iter()
            .map(|&end| IntervalCounts {
                end,
                ..Default::default()
            })
            .collect();
        let mut spans = Vec::with_capacity(durations.len());
        let mut omitted = 0;
        for (&time, &event) in durations.iter().zip(failed) {
            if !time.is_finite() || time < 0. || (event && time == 0.) {
                return Err("expected nonnegative finite durations and positive failure times");
            }
            let before = cuts.partition_point(|&end| end < time);
            let observed = event && before < cuts.len();
            let at_cut = cuts.get(before) == Some(&time);
            let length = before + usize::from(observed || at_cut);
            if observed {
                intervals[before].failures += 1;
            } else if !at_cut && before < cuts.len() && time > 0. {
                intervals[before].omitted_partial += 1;
            }
            spans.push((length, observed));
            if length == 0 {
                omitted += 1;
            } else {
                // Histogram of last usable intervals, then a reverse sum.
                intervals[length - 1].usable += 1;
            }
        }
        let mut remaining = 0;
        for interval in intervals.iter_mut().rev() {
            remaining += interval.usable;
            interval.usable = remaining;
        }
        let mut earlier = 0;
        for interval in &mut intervals {
            interval.endpoint_support = earlier + interval.usable;
            earlier += interval.failures;
        }
        Ok(Self {
            spans,
            intervals,
            omitted,
        })
    }

    pub fn intervals(&self) -> &[IntervalCounts] {
        &self.intervals
    }

    /// Subjects with no usable interval, including censoring at the origin.
    pub fn omitted_observations(&self) -> usize {
        self.omitted
    }

    /// Iterate over conditional training labels in input order and then
    /// increasing interval order. See [`Self::endpoint_rows`] for scoring.
    pub fn rows(&self) -> impl Iterator<Item = RiskRow> + '_ {
        self.spans
            .iter()
            .enumerate()
            .flat_map(|(row, &(length, event))| {
                (0..length).map(move |interval| RiskRow {
                    row,
                    interval,
                    failed: event && interval + 1 == length,
                })
            })
    }

    /// Known cumulative outcomes at a zero-based cut, in input order.
    ///
    /// Each pair contains a source row and whether it failed **by** the cut.
    /// Earlier failures remain positive. Censoring at the cut counts as a
    /// negative; earlier censoring omits the row. An invalid index is an
    /// error, while a valid cut with no known outcomes yields no pairs.
    ///
    /// Use held-out outcomes only after prediction. Scores on known outcomes
    /// may be biased by censoring. A traversal scans each subject once and
    /// needs no additional storage proportional to the number of subjects.
    ///
    /// ```
    /// use sklearn_rust::survival::RiskSet;
    /// let set = RiskSet::new(&[1., 2., 2.5, 3., 4.],
    ///     &[true, false, false, true, false], &[1., 3.])?;
    /// let known: Vec<_> = set.endpoint_rows(1)?.collect();
    /// assert_eq!(known, [(0, true), (3, true), (4, false)]);
    /// assert_eq!(known.len(), set.intervals()[1].endpoint_support);
    /// # Ok::<_, sklearn_rust::Error>(())
    /// ```
    pub fn endpoint_rows(&self, index: usize) -> Result<impl Iterator<Item = (usize, bool)> + '_> {
        if index >= self.intervals.len() {
            return Err("endpoint index out of bounds");
        }
        Ok(self
            .spans
            .iter()
            .enumerate()
            .filter_map(move |(row, &(length, event))| {
                (event || index < length).then_some((row, event && length <= index + 1))
            }))
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SurvivalPoint {
    pub survival: f64,
    pub cumulative_failure: f64,
}

/// Convert one query's conditional failure probabilities in horizon order.
/// Evaluate both tails from log survival to preserve rare failures. Once a
/// hazard reaches one, survival stays zero. Later inputs are still checked.
pub fn survival_curve(hazards: &[f64]) -> Result<Vec<SurvivalPoint>> {
    if hazards.is_empty() {
        return Err("expected at least one hazard");
    }
    let mut log_survival = 0.;
    hazards
        .iter()
        .map(|&h| {
            if !(0.0..=1.0).contains(&h) {
                return Err("expected finite conditional probabilities in [0, 1]");
            }
            log_survival += (-h).ln_1p();
            Ok(SurvivalPoint {
                survival: log_survival.exp(),
                cumulative_failure: -log_survival.exp_m1(),
            })
        })
        .collect()
}
