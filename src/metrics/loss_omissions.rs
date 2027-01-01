use crate::{
    Result, Vector,
    binary_units::{common_unit, integer, rounded_ratio},
};
use num_bigint::{BigInt, Sign};
use std::collections::BTreeMap;

/// Row-weighted means and gains for the retained pairs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MeanLossComparison {
    pub rows: usize,
    pub reference_mean: f64,
    pub candidate_mean: f64,
    /// Reference minus candidate, positive for lower candidate loss.
    pub gain: f64,
    /// Gain divided by reference loss. Undefined for zero reference loss
    /// or a ratio outside the finite `f64` range.
    pub relative_gain: Option<f64>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LossOmission {
    pub excluded_group: usize,
    pub retained: MeanLossComparison,
}

#[derive(Clone, Debug, PartialEq)]
pub struct LeaveOneGroupOutLoss {
    pub full: MeanLossComparison,
    /// One entry per distinct group, in ascending ID order.
    pub omissions: Vec<LossOmission>,
}

#[derive(Default)]
struct Totals {
    rows: usize,
    reference: BigInt,
    candidate: BigInt,
}

impl Totals {
    fn compare(&self, unit: i32) -> Result<MeanLossComparison> {
        let mean =
            |sum| rounded_ratio(sum, BigInt::from(self.rows), unit).ok_or("mean loss overflow");
        let difference = &self.reference - &self.candidate;
        // A ratio just beyond MAX can still round to MAX. Compare exact
        // totals first, skipping the large product for ordinary ratios.
        let outside_range = difference.bits() >= self.reference.bits() + 1023
            && difference.magnitude() > (&self.reference * integer(f64::MAX, 0)).magnitude();
        Ok(MeanLossComparison {
            rows: self.rows,
            reference_mean: mean(self.reference.clone())?,
            candidate_mean: mean(self.candidate.clone())?,
            gain: mean(difference.clone())?,
            relative_gain: if self.reference.sign() == Sign::NoSign || outside_range {
                None
            } else {
                rounded_ratio(difference, self.reference.clone(), 0)
            },
        })
    }
}

/// Compare aligned finite nonnegative losses before and after removing
/// each whole group. Each retained row has equal weight. At least two
/// distinct group IDs are required. Means and gains round independently
/// from exact totals, so a small gain can survive equal rounded means.
///
/// This measures sensitivity of fixed forecasts to group composition.
/// It supplies neither a confidence interval nor an estimate of performance
/// on a new group. No model is refitted.
///
/// ```
/// use sklearn_rust::{array, metrics::leave_one_group_out_loss};
/// let reference = array![10., 10., 2., 2.];
/// let candidate = array![6., 6., 3., 3.];
/// let report = leave_one_group_out_loss(&reference, &candidate, &[7, 7, 8, 9])?;
/// assert_eq!(report.full.relative_gain, Some(0.25));
/// assert_eq!(report.omissions[0].retained.relative_gain, Some(-0.5));
/// # Ok::<_, sklearn_rust::Error>(())
/// ```
pub fn leave_one_group_out_loss(
    reference: &Vector,
    candidate: &Vector,
    groups: &[usize],
) -> Result<LeaveOneGroupOutLoss> {
    if reference.len() != groups.len() || candidate.len() != groups.len() {
        return Err("expected one group ID per aligned loss pair");
    }
    let unit =
        common_unit(reference.iter().chain(candidate).copied()).ok_or("expected finite losses")?;
    let mut grouped = BTreeMap::<usize, Totals>::new();
    for ((&a, &b), &id) in reference.iter().zip(candidate).zip(groups) {
        if a < 0. || b < 0. {
            return Err("expected nonnegative losses");
        }
        let group = grouped.entry(id).or_default();
        group.rows += 1;
        group.reference += integer(a, unit);
        group.candidate += integer(b, unit);
    }
    if grouped.len() < 2 {
        return Err("expected at least two distinct groups");
    }
    let mut total = Totals::default();
    for group in grouped.values() {
        total.rows += group.rows;
        total.reference += &group.reference;
        total.candidate += &group.candidate;
    }
    // Subtract in common binary units before rounding, even when the
    // omitted group accounts for essentially all of the observed loss.
    let mut omissions = Vec::with_capacity(grouped.len());
    for (excluded_group, group) in grouped {
        let retained = Totals {
            rows: total.rows - group.rows,
            reference: &total.reference - group.reference,
            candidate: &total.candidate - group.candidate,
        };
        omissions.push(LossOmission {
            excluded_group,
            retained: retained.compare(unit)?,
        });
    }
    Ok(LeaveOneGroupOutLoss {
        full: total.compare(unit)?,
        omissions,
    })
}
