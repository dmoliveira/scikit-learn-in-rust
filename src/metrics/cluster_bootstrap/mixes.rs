use super::{AucDrawTable, PairedAucBootstrap};
use crate::{
    Result,
    binary_units::{common_unit, integer, rounded_ratio},
    metrics::AucComparison,
};
use num_bigint::BigInt;

/// Both rankings' ordered group-pair credits, stored as the first ranking
/// and its signed difference from the second. No observation rows are retained.
#[derive(Debug)]
pub struct AucMixTable {
    draws: AucDrawTable,
    first: Vec<i128>,
}

impl PairedAucBootstrap {
    /// Prepare repeated comparisons of fixed scores under caller-supplied
    /// population mixes. Uses the same limits as [`Self::prepare_draws`]
    /// (128 groups and 16 million row-group combinations per ranking).
    /// Preparation costs O(rows × groups) and retains one extra `i128` per
    /// ordered group pair compared with the difference-only draw table.
    ///
    /// ```
    /// use sklearn_rust::{array, metrics::PairedAucBootstrap};
    /// let plan = PairedAucBootstrap::new(&array![1, 0, 1, 0],
    ///     &array![9., 3., 4., 5.], &array![3., 4., 8., 2.], &[7, 7, 42, 42])?;
    /// let table = plan.prepare_mixes()?;
    /// assert_eq!(table.groups(), &[7, 42]);
    /// assert_eq!(table.compare(&[1., 2.])?.unwrap().difference, -1. / 3.);
    /// assert_eq!(table.compare(&[2., 1.])?.unwrap().difference, 1. / 3.);
    /// # Ok::<_, sklearn_rust::Error>(())
    /// ```
    pub fn prepare_mixes(&self) -> Result<AucMixTable> {
        let mut first = Vec::new();
        let draws = self.prepare_table(Some(&mut first))?;
        Ok(AucMixTable { draws, first })
    }
}

impl AucMixTable {
    /// Distinct group IDs in ascending weight-vector order.
    pub fn groups(&self) -> &[usize] {
        self.draws.groups()
    }

    /// Evaluate both ROC AUCs and first minus second in O(groups²) time.
    /// Supply one finite nonnegative multiplier per group in [`Self::groups`]
    /// order. Each row receives its group's multiplier. To specify population
    /// shares, divide each share by its group's original row count.
    ///
    /// Each positive-negative pair receives the product of its row weights
    /// (the squared multiplier within a group). Ties earn half credit.
    /// Returns `None` if either class has no mass, including all-zero weights.
    /// Scores and their difference round independently from exact totals.
    pub fn compare(&self, weights: &[f64]) -> Result<Option<AucComparison>> {
        if weights.len() != self.groups().len() || weights.iter().any(|&w| w < 0.) {
            return Err("expected one nonnegative weight per group");
        }
        // A common binary unit cancels between credit and pair mass. Keeping
        // it implicit also covers products of MAX and subnormal weights.
        let unit = common_unit(weights.iter().copied()).ok_or("expected finite group weights")?;
        let mass: Vec<_> = weights.iter().map(|&w| integer(w, unit)).collect();
        let mut positive = BigInt::default();
        let mut negative = BigInt::default();
        for (weight, &(n, p)) in mass.iter().zip(&self.draws.classes) {
            positive += weight * p;
            negative += weight * n;
        }
        if positive.bits() == 0 || negative.bits() == 0 {
            return Ok(None);
        }
        let mut first = BigInt::default();
        let mut gap = BigInt::default();
        let width = mass.len();
        for (i, weight) in mass.iter().enumerate() {
            if weight.bits() == 0 || self.draws.classes[i].1 == 0 {
                continue;
            }
            let mut row_first = BigInt::default();
            let mut row_gap = BigInt::default();
            for (j, other) in mass.iter().enumerate() {
                let k = i * width + j;
                row_first += other * self.first[k];
                row_gap += other * self.draws.pairs[k];
            }
            first += weight * row_first;
            gap += weight * row_gap;
        }
        let denominator = (positive * negative) << 1usize;
        let score = |credit| rounded_ratio(credit, denominator.clone(), 0).ok_or("AUC overflow");
        Ok(Some(AucComparison {
            second: score(&first - &gap)?,
            first: score(first)?,
            difference: score(gap)?,
        }))
    }
}
