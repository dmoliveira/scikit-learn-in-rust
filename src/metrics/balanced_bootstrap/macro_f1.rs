use super::{add_fraction, quantile, ratio, sampled, summarize, validate_counts};
use crate::{Labels, Result};
use num_bigint::{BigInt, Sign};
use std::collections::{BTreeMap, BTreeSet};

/// Sensitivity of the macro F1 difference between fixed predictions to
/// sampling whole groups. It excludes uncertainty from fitting and tuning.
#[derive(Debug, PartialEq)]
pub struct MacroF1BootstrapReport {
    /// First minus second on the original sample.
    pub observed: f64,
    pub attempted: usize,
    pub valid: usize,
    pub undefined: usize,
    pub wins: usize,
    pub ties: usize,
    pub losses: usize,
    draws: Vec<Option<f64>>,
    differences: Vec<f64>,
}

impl MacroF1BootstrapReport {
    /// Changes in draw order, retaining `None` for draws missing a true class.
    pub fn draws(&self) -> &[Option<f64>] {
        &self.draws
    }

    /// Interpolate at `(valid - 1) * probability` among the sorted valid
    /// differences. Returns `None` when there are no valid draws.
    pub fn quantile(&self, probability: f64) -> Result<Option<f64>> {
        quantile(&self.differences, probability)
    }

    /// Whether the valid differences agree at the returned `f64` precision.
    pub fn is_degenerate(&self) -> Option<bool> {
        Some(self.differences.first()? == self.differences.last()?)
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct Counts {
    actual: usize,
    predicted: [usize; 2],
    correct: [usize; 2],
}

impl Counts {
    fn add(&mut self, other: &Self, multiplicity: usize) {
        // The constructor and multiplicity validation bound the entire draw,
        // and each of these separate counts is at most the number of rows.
        self.actual += other.actual * multiplicity;
        for side in 0..2 {
            self.predicted[side] += other.predicted[side] * multiplicity;
            self.correct[side] += other.correct[side] * multiplicity;
        }
    }
}

/// Compare two fixed multiclass predictions by paired whole-group draws.
///
/// The true class set is fixed at construction. Predictions must use those
/// labels. A draw missing any original true class is undefined, even if that
/// class is predicted on some rows. A supported class with no predictions
/// contributes zero F1. Scores are computed from pooled counts, not averaged
/// group F1s. Wins, ties and losses use the exact rational sign, which can
/// be nonzero even if a very small reported difference rounds to zero.
///
/// ```
/// use sklearn_rust::{array, metrics::PairedMacroF1Bootstrap};
/// let y = array![0, 0, 0, 0, 1, 1, 2, 2];
/// let a = array![0, 0, 0, 2, 1, 2, 2, 1];
/// let b = array![0, 0, 0, 1, 1, 0, 2, 0];
/// let plan = PairedMacroF1Bootstrap::new(&y, &b, &a, &[11, 11, 22, 33, 22, 33, 44, 44])?;
/// assert!((plan.difference(&[1, 1, 1, 1])?.unwrap() - 8. / 315.).abs() < 1e-12);
/// assert_eq!(plan.difference(&[4, 0, 0, 0])?, None);
/// # Ok::<(), sklearn_rust::Error>(())
/// ```
#[derive(Debug)]
pub struct PairedMacroF1Bootstrap {
    keys: Vec<usize>,
    classes: Vec<usize>,
    cells: Vec<Vec<(usize, Counts)>>,
}

impl PairedMacroF1Bootstrap {
    /// Build from aligned true labels, two predictions and one group key per row.
    pub fn new(y: &Labels, first: &Labels, second: &Labels, groups: &[usize]) -> Result<Self> {
        if y.is_empty() || [first.len(), second.len(), groups.len()] != [y.len(); 3] {
            return Err("expected one label, two predictions and one group per row");
        }
        let classes: Vec<_> = y
            .iter()
            .copied()
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        let mut by_group = BTreeMap::<usize, BTreeMap<usize, Counts>>::new();
        for (((&actual, &a), &b), &group) in y.iter().zip(first).zip(second).zip(groups) {
            let actual = classes.binary_search(&actual).unwrap();
            let cells = by_group.entry(group).or_default();
            cells.entry(actual).or_default().actual += 1;
            for (side, label) in [a, b].into_iter().enumerate() {
                let class = classes
                    .binary_search(&label)
                    .map_err(|_| "prediction not in true class set")?;
                let cell = cells.entry(class).or_default();
                cell.predicted[side] += 1;
                cell.correct[side] += usize::from(class == actual);
            }
        }
        let largest = by_group
            .values()
            .map(|group| group.values().map(|c| c.actual).sum::<usize>())
            .max()
            .unwrap();
        by_group
            .len()
            .checked_mul(largest)
            .ok_or("resampled row count overflow")?;
        let (keys, cells) = by_group
            .into_iter()
            .map(|(key, group)| (key, group.into_iter().collect()))
            .unzip();
        Ok(Self {
            keys,
            classes,
            cells,
        })
    }

    /// Sorted group keys, used to align multiplicities with other plans.
    pub fn groups(&self) -> &[usize] {
        &self.keys
    }

    /// Sorted true classes retained for every score.
    pub fn classes(&self) -> &[usize] {
        &self.classes
    }

    /// First minus second for explicit multiplicities summing to the group
    /// count, or `None` if any original true class is absent.
    pub fn difference(&self, counts: &[usize]) -> Result<Option<f64>> {
        let mut totals = vec![Counts::default(); self.classes.len()];
        Ok(self.evaluate(counts, &mut totals)?.map(|(value, _)| value))
    }

    fn evaluate(&self, counts: &[usize], totals: &mut [Counts]) -> Result<Option<(f64, Sign)>> {
        validate_counts(counts, self.keys.len())?;
        totals.fill(Counts::default());
        for (group, &count) in self.cells.iter().zip(counts) {
            if count != 0 {
                for (class, cell) in group {
                    totals[*class].add(cell, count);
                }
            }
        }
        if totals.iter().any(|total| total.actual == 0) {
            return Ok(None);
        }
        let (mut numerator, mut denominator) = (BigInt::from(0), BigInt::from(1));
        for total in totals {
            for (side, sign) in [1, -1].into_iter().enumerate() {
                let term = 2 * sign * total.correct[side] as i128;
                let divisor = total.actual as u128 + total.predicted[side] as u128;
                add_fraction(&mut numerator, &mut denominator, term, divisor);
            }
        }
        let value = ratio(&numerator, &denominator, self.classes.len())
            .map_err(|_| "macro F1 ratio is too large")?;
        Ok(Some((value, numerator.sign())))
    }

    /// Keep explicit draws in order, including those with missing classes.
    pub fn resample<I, T>(&self, draws: I) -> Result<MacroF1BootstrapReport>
    where
        I: IntoIterator<Item = T>,
        T: AsRef<[usize]>,
    {
        let mut totals = vec![Counts::default(); self.classes.len()];
        self.report(
            draws
                .into_iter()
                .map(|d| self.evaluate(d.as_ref(), &mut totals)),
        )
    }

    /// Use the same seeded whole-group draw order as balanced accuracy and
    /// [`crate::metrics::group_bootstrap_draws`] on the same keys.
    pub fn sample(&self, draws: usize, seed: u32) -> Result<MacroF1BootstrapReport> {
        if draws > isize::MAX as usize / size_of::<Option<f64>>() {
            return Err("too many bootstrap draws");
        }
        let mut totals = vec![Counts::default(); self.classes.len()];
        self.report(sampled(self.keys.len(), draws, seed, |counts| {
            self.evaluate(counts, &mut totals)
        }))
    }

    fn report(
        &self,
        draws: impl Iterator<Item = Result<Option<(f64, Sign)>>>,
    ) -> Result<MacroF1BootstrapReport> {
        let mut ordered = Vec::new();
        let summary = summarize(draws.map(|result| {
            let draw = result?;
            ordered.push(draw.map(|(value, _)| value));
            Ok(draw)
        }))?;
        let observed = self.difference(&vec![1; self.keys.len()])?.unwrap();
        Ok(MacroF1BootstrapReport {
            observed,
            attempted: summary.attempted,
            valid: summary.differences.len(),
            undefined: summary.undefined,
            wins: summary.wins,
            ties: summary.ties,
            losses: summary.losses,
            draws: ordered,
            differences: summary.differences,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f1_denominator_can_exceed_the_row_counter() -> Result<()> {
        let n = usize::MAX;
        let plan = PairedMacroF1Bootstrap {
            keys: vec![7],
            classes: vec![11, 17],
            cells: vec![vec![
                (
                    0,
                    Counts {
                        actual: n - 1,
                        predicted: [n, n - 1],
                        correct: [n - 1, n - 1],
                    },
                ),
                (
                    1,
                    Counts {
                        actual: 1,
                        predicted: [0, 1],
                        correct: [0, 1],
                    },
                ),
            ]],
        };
        let value = plan.difference(&[1])?.unwrap();
        let expected = (n - 1) as f64 / (n as f64 + (n - 1) as f64) - 1.;
        assert!((value - expected).abs() <= f64::EPSILON);
        assert_eq!(plan.sample(4, 7)?.losses, 4);
        Ok(())
    }
}
