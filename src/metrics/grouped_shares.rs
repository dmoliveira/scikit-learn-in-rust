use crate::{Matrix, Result, Vector};
use std::collections::BTreeMap;

/// Per-class averages in the supplied column order.
#[derive(Clone, Debug, PartialEq)]
pub struct PredictionShares {
    pub mean_probability: Vector,
    pub top_class_frequency: Vector,
}

impl PredictionShares {
    fn zeros(classes: usize) -> Self {
        Self {
            mean_probability: Vector::zeros(classes),
            top_class_frequency: Vector::zeros(classes),
        }
    }

    fn divide(&mut self, count: usize) {
        self.mean_probability /= count as f64;
        self.top_class_frequency /= count as f64;
    }
}

/// Prediction mix under equal row weights and equal group weights.
#[derive(Clone, Debug, PartialEq)]
pub struct GroupedPredictionShares {
    pub by_row: PredictionShares,
    pub by_group: PredictionShares,
    pub rows: usize,
    pub groups: usize,
    /// Groups with at least two rows.
    pub repeated_groups: usize,
    /// Groups with at least two distinct winning classes.
    pub mixed_groups: usize,
}

impl GroupedPredictionShares {
    /// Fraction of repeated groups with disagreement, undefined for all singletons.
    pub fn mixed_fraction(&self) -> Option<f64> {
        if self.repeated_groups == 0 {
            None
        } else {
            Some(self.mixed_groups as f64 / self.repeated_groups as f64)
        }
    }
}

/// Compare row averages with an unweighted average of within-group averages.
/// Each row votes for its first maximum, even when classes tie. Supply at
/// least two class columns, entries in `[0, 1]` and row sums within `1e-8`
/// of one. Accepted rows are used as supplied.
///
/// This label-free diagnostic measures sensitivity to group size. It cannot
/// establish accuracy, bias or calibration, or rule out train/test overlap.
/// One pass over the matrix stores two totals per group and class.
///
/// ```
/// use sklearn_rust::{array, metrics::grouped_prediction_shares};
/// let p = array![[0.8, 0.2], [0.4, 0.6], [0.1, 0.9]];
/// let mix = grouped_prediction_shares(&p, &[7, 7, 42])?;
/// assert_eq!(mix.by_row.top_class_frequency[0], 1. / 3.);
/// assert_eq!(mix.by_group.top_class_frequency[0], 0.25);
/// assert_eq!(mix.mixed_fraction(), Some(1.));
/// # Ok::<_, sklearn_rust::Error>(())
/// ```
pub fn grouped_prediction_shares(
    probabilities: &Matrix,
    groups: &[usize],
) -> Result<GroupedPredictionShares> {
    let (rows, classes) = probabilities.dim();
    if rows == 0 || rows != groups.len() || classes < 2 {
        return Err("expected one probability row per group ID and at least two classes");
    }
    let mut totals = BTreeMap::new();
    for (&id, row) in groups.iter().zip(probabilities.rows()) {
        let (count, sums) = totals
            .entry(id)
            .or_insert_with(|| (0usize, PredictionShares::zeros(classes)));
        let mut winner = 0;
        let mut mass = 0.;
        for (j, &p) in row.iter().enumerate() {
            if !(0.0..=1.).contains(&p) {
                return Err("expected finite probabilities in [0, 1]");
            }
            if p > row[winner] {
                winner = j;
            }
            mass += p;
            sums.mean_probability[j] += p;
        }
        if (mass - 1.).abs() > 1e-8 {
            return Err("expected probabilities to sum to one within 1e-8");
        }
        sums.top_class_frequency[winner] += 1.;
        *count += 1;
    }

    let groups = totals.len();
    let mut by_row = PredictionShares::zeros(classes);
    let mut by_group = PredictionShares::zeros(classes);
    let mut repeated_groups = 0;
    let mut mixed_groups = 0;
    for (count, mut sums) in totals.into_values() {
        if count > 1 {
            repeated_groups += 1;
            if sums.top_class_frequency.iter().all(|&n| n < count as f64) {
                mixed_groups += 1;
            }
        }
        by_row.mean_probability += &sums.mean_probability;
        by_row.top_class_frequency += &sums.top_class_frequency;
        sums.divide(count);
        by_group.mean_probability += &sums.mean_probability;
        by_group.top_class_frequency += &sums.top_class_frequency;
    }
    by_row.divide(rows);
    by_group.divide(groups);
    Ok(GroupedPredictionShares {
        by_row,
        by_group,
        rows,
        groups,
        repeated_groups,
        mixed_groups,
    })
}
