use super::{PairedRegressionBootstrap, empirical_index, rounded_ratio, sampled, validate_counts};
use crate::{Result, Vector, binary_units::integer};
use num_bigint::BigInt;
use std::{collections::BTreeMap, iter::repeat_n};

/// Difference in R² between two fixed forecasts under paired whole-item draws.
/// The report does not include uncertainty from fitting or model selection.
#[derive(Debug, PartialEq)]
pub struct R2BootstrapReport {
    /// Candidate minus incumbent on the original rows, if the target varies.
    pub observed: Option<f64>,
    pub attempted: usize,
    /// Draws with at least two distinct target values.
    pub defined: usize,
    draws: Vec<Option<f64>>,
}

impl R2BootstrapReport {
    /// R² changes in draw order, with `None` for constant-target draws.
    pub fn draws(&self) -> &[Option<f64>] {
        &self.draws
    }

    /// Inverse empirical CDF over defined draws, without interpolation.
    /// Returns `None` if all draws are undefined.
    pub fn quantile(&self, p: f64) -> Result<Option<f64>> {
        let mut values: Vec<_> = self.draws.iter().copied().flatten().collect();
        let index = empirical_index(values.len().max(1), p)?;
        if values.is_empty() {
            return Ok(None);
        }
        Ok(Some(
            *values.select_nth_unstable_by(index, f64::total_cmp).1,
        ))
    }
}

#[derive(Debug, Default)]
pub(super) struct TargetMoments {
    sum: BigInt,
    squared: BigInt,
}

impl PairedRegressionBootstrap {
    /// Keep two additional exact target moments per item for optional R²
    /// comparisons. The MAE, RMSE and MSE methods use their existing draws
    /// and definitions. Only the targets from the included rows determine
    /// the R² denominator.
    ///
    /// ```
    /// use sklearn_rust::{array, metrics::PairedRegressionBootstrap};
    /// let y = array![0., 2., 10., 102.];
    /// let plan = PairedRegressionBootstrap::new_with_r2(&y, &(&y + 1.), &y, &[9, 9, 11, 13])?;
    /// assert_eq!(plan.observed_r2()?, Some(4. / 7259.));
    /// assert_eq!(plan.difference_r2(&[3, 0, 0])?, Some(1.));
    /// assert_eq!(plan.difference_r2(&[0, 3, 0])?, None);
    /// # Ok::<(), sklearn_rust::Error>(())
    /// ```
    pub fn new_with_r2(
        y: &Vector,
        incumbent: &Vector,
        candidate: &Vector,
        keys: &[usize],
    ) -> Result<Self> {
        let mut by_item = BTreeMap::<_, TargetMoments>::new();
        let mut plan = Self::from_rows(y, incumbent, candidate, keys, |key, value| {
            let moments = by_item.entry(key).or_default();
            moments.sum += value;
            moments.squared += value * value;
        })?;
        plan.target_moments = Some(by_item.into_values().collect());
        Ok(plan)
    }

    /// R² improvement on the full sample. `None` means constant target.
    pub fn observed_r2(&self) -> Result<Option<f64>> {
        self.r2_change(repeat_n(1, self.keys.len()))
    }

    /// R² improvement after removing all rows of one known item. A
    /// remaining constant or singleton target is undefined.
    pub fn leave_one_out_r2(&self, key: usize) -> Result<Option<f64>> {
        let omit = self.omit_index(key)?;
        self.r2_change((0..self.keys.len()).map(|i| usize::from(i != omit)))
    }

    /// R² improvement for the same explicit multiplicities as
    /// [`Self::difference`]. A constant target is undefined even when one
    /// forecast is perfect. An out-of-range difference returns an error.
    pub fn difference_r2(&self, counts: &[usize]) -> Result<Option<f64>> {
        validate_counts(counts, self.keys.len())?;
        self.r2_change(counts.iter().copied())
    }

    fn r2_change(&self, counts: impl Iterator<Item = usize>) -> Result<Option<f64>> {
        let target_moments = self
            .target_moments
            .as_ref()
            .ok_or("R2 requires PairedRegressionBootstrap::new_with_r2")?;
        let mut n = 0;
        let mut target = TargetMoments::default();
        let mut gap = BigInt::from(0);
        for ((item, moments), count) in self.items.iter().zip(target_moments).zip(counts) {
            if count != 0 {
                n += item.rows * count;
                target.sum += &moments.sum * count;
                target.squared += &moments.squared * count;
                gap += (&item.squared[0] - &item.squared[1]) * count;
            }
        }
        // Both sides use the same squared binary units. Subtract exact
        // target moments before rounding, so a large shared offset cancels.
        let denominator = target.squared * n - &target.sum * &target.sum;
        if denominator.bits() == 0 {
            return Ok(None);
        }
        let numerator = gap * n;
        let overflow = "R2 change overflow; error gap is too large for target variance";
        if numerator.bits() >= denominator.bits() + 1023 {
            let limit = &denominator * integer(f64::MAX, 0);
            if numerator.magnitude() > limit.magnitude() {
                return Err(overflow);
            }
        }
        rounded_ratio(numerator, denominator, 0)
            .map(Some)
            .ok_or(overflow)
    }

    /// Keep R² changes from explicit draws, including undefined positions.
    pub fn resample_r2<I, T>(&self, draws: I) -> Result<R2BootstrapReport>
    where
        I: IntoIterator<Item = T>,
        T: AsRef<[usize]>,
    {
        self.r2_report(draws.into_iter().map(|d| self.difference_r2(d.as_ref())))
    }

    /// Use the same seeded draws as [`Self::sample`] and [`Self::sample_mse`].
    pub fn sample_r2(&self, draws: usize, seed: u32) -> Result<R2BootstrapReport> {
        if draws > isize::MAX as usize / size_of::<Option<f64>>() {
            return Err("too many bootstrap draws");
        }
        self.r2_report(sampled(self.keys.len(), draws, seed, |counts| {
            self.difference_r2(counts)
        }))
    }

    fn r2_report(
        &self,
        draws: impl Iterator<Item = Result<Option<f64>>>,
    ) -> Result<R2BootstrapReport> {
        let draws: Vec<_> = draws.collect::<Result<_>>()?;
        if draws.is_empty() {
            return Err("expected at least one bootstrap draw");
        }
        Ok(R2BootstrapReport {
            observed: self.observed_r2()?,
            attempted: draws.len(),
            defined: draws.iter().filter(|value| value.is_some()).count(),
            draws,
        })
    }
}
