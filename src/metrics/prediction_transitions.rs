use crate::Result;
use std::collections::BTreeMap;

/// Mutually exclusive outcomes when replacing the reference with the candidate.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TransitionCounts {
    pub kept_correct: usize,
    /// Both predictions gave the same wrong label.
    pub same_error: usize,
    /// Only the candidate was correct.
    pub fixed: usize,
    /// Only the reference was correct.
    pub broken: usize,
    /// Both predictions were wrong, with different labels.
    pub new_error_label: usize,
}

impl TransitionCounts {
    /// Number of observations represented by these counts.
    pub fn support(&self) -> usize {
        self.kept_correct + self.same_error + self.fixed + self.broken + self.new_error_label
    }

    fn change(&self) -> f64 {
        (self.fixed as i128 - self.broken as i128) as f64 / self.support() as f64
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct PredictionTransitions {
    pub overall: TransitionCounts,
    /// Only labels observed in the truth slice have entries.
    pub by_true_label: BTreeMap<usize, TransitionCounts>,
    /// Candidate accuracy minus reference accuracy.
    pub accuracy_change: f64,
    /// Mean change in recall over observed true labels, with equal class weights.
    pub balanced_accuracy_change: f64,
}

/// Count corrections, regressions and changes between two wrong labels.
///
/// The caller must align the three nonempty slices by observation and use
/// the same label encoding throughout. Rows may appear in any order. One
/// pass over the rows uses storage proportional to the observed true classes.
/// These are descriptive changes; they assume no independence between rows
/// and do not establish statistical significance.
///
/// ```
/// use sklearn_rust::metrics::prediction_transitions;
/// let report = prediction_transitions(&[0, 0, 0, 1], &[1, 1, 0, 1], &[0, 0, 0, 0])?;
/// assert_eq!(report.by_true_label[&0].fixed, 2);
/// assert_eq!(report.by_true_label[&1].broken, 1);
/// assert_eq!(report.accuracy_change, 0.25);
/// assert!((report.balanced_accuracy_change + 1. / 6.).abs() < 1e-15);
/// # Ok::<_, sklearn_rust::Error>(())
/// ```
pub fn prediction_transitions(
    truth: &[usize],
    reference: &[usize],
    candidate: &[usize],
) -> Result<PredictionTransitions> {
    if truth.is_empty() || truth.len() != reference.len() || truth.len() != candidate.len() {
        return Err("expected nonempty aligned truth, reference and candidate labels");
    }
    let mut by_true_label = BTreeMap::<usize, TransitionCounts>::new();
    for ((&y, &a), &b) in truth.iter().zip(reference).zip(candidate) {
        let counts = by_true_label.entry(y).or_default();
        match (a == y, b == y) {
            (true, true) => counts.kept_correct += 1,
            (false, true) => counts.fixed += 1,
            (true, false) => counts.broken += 1,
            (false, false) if a == b => counts.same_error += 1,
            (false, false) => counts.new_error_label += 1,
        }
    }
    let mut overall = TransitionCounts::default();
    let mut sum = 0.;
    let mut correction = 0.;
    for counts in by_true_label.values() {
        overall.kept_correct += counts.kept_correct;
        overall.same_error += counts.same_error;
        overall.fixed += counts.fixed;
        overall.broken += counts.broken;
        overall.new_error_label += counts.new_error_label;
        // Compensate for cancellation between classes with opposite changes.
        let term = counts.change() - correction;
        let next = sum + term;
        correction = (next - sum) - term;
        sum = next;
    }
    Ok(PredictionTransitions {
        overall,
        accuracy_change: overall.change(),
        balanced_accuracy_change: sum / by_true_label.len() as f64,
        by_true_label,
    })
}
