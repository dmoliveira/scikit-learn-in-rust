//! Pool fixed forecast errors by item, then resample the items together.
use super::cluster_bootstrap::{empirical_index, sampled, validate_counts};
use crate::binary_units::{common_unit, integer, mean, rounded_ratio, scaled};
use crate::{Result, Vector};
use libm::scalbn;
use num_bigint::{BigInt, Sign};
use std::{cmp::Ordering, collections::BTreeMap};

mod crossed;
pub use crossed::{
    CrossedAxisOmission, CrossedIntersectionOmission, CrossedPairedRegressionBootstrap,
};
mod r2;
pub use r2::R2BootstrapReport;

#[cfg(test)]
mod tests;

/// Incumbent loss minus candidate loss. Positive means lower candidate loss.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RegressionChange {
    pub mae: f64,
    pub rmse: f64,
}

/// Row-pooled incumbent minus candidate losses on one side of a partition.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PartitionLosses {
    pub groups: usize,
    pub rows: usize,
    pub mae: f64,
    pub mse: f64,
    pub rmse: f64,
    /// Exact comparison of squared-error totals, even when the floating
    /// changes underflow. `Greater` means the candidate has lower MSE and RMSE.
    pub squared_order: Ordering,
}

/// Two disjoint, nonempty collections of whole groups covering the sample.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RegressionPartition {
    pub selected: PartitionLosses,
    pub complement: PartitionLosses,
}

/// Sensitivity of two fixed prediction vectors to sampling whole items.
/// This excludes training and model selection variability.
#[derive(Debug, PartialEq)]
pub struct RegressionBootstrapReport {
    pub items: usize,
    pub observed: RegressionChange,
    pub attempted: usize,
    /// Equal to `attempted`: the first invalid draw fails the entire operation.
    pub defined: usize,
    /// Rows: MAE change. Columns: RMSE change. Both axes are ordered
    /// candidate worse, tied, better, using the signs of the returned changes.
    pub joint: [[usize; 3]; 3],
    draws: Vec<RegressionChange>,
}

impl RegressionBootstrapReport {
    /// Paired changes in draw order. Both entries share the same sampled items.
    pub fn draws(&self) -> &[RegressionChange] {
        &self.draws
    }

    /// Marginal inverse empirical CDFs, without interpolation. Select rank
    /// `max(1, ceil(p * defined))` in each sorted column, comparing `p`
    /// with the empirical CDF steps `rank / defined` in `f64`. The two
    /// quantiles can come from different draws.
    pub fn quantile(&self, p: f64) -> Result<RegressionChange> {
        let index = empirical_index(self.draws.len(), p)?;
        let mut values = self.draws.clone();
        let mae = values
            .select_nth_unstable_by(index, |a, b| a.mae.total_cmp(&b.mae))
            .1
            .mae;
        let rmse = values
            .select_nth_unstable_by(index, |a, b| a.rmse.total_cmp(&b.rmse))
            .1
            .rmse;
        Ok(RegressionChange { mae, rmse })
    }
}

#[derive(Default, Debug)]
struct Totals {
    rows: usize,
    absolute_gap: BigInt,
    squared: [BigInt; 2],
}

impl Totals {
    fn without(&self, omitted: &Self) -> Self {
        Self {
            rows: self.rows - omitted.rows,
            absolute_gap: &self.absolute_gap - &omitted.absolute_gap,
            squared: std::array::from_fn(|i| &self.squared[i] - &omitted.squared[i]),
        }
    }

    fn losses(&self, groups: usize, unit: i32) -> Result<PartitionLosses> {
        let RegressionChange { mae, rmse } = self.change(unit)?;
        Ok(PartitionLosses {
            groups,
            rows: self.rows,
            mae,
            rmse,
            mse: self.mse_change(unit)?,
            squared_order: self.squared[0].cmp(&self.squared[1]),
        })
    }

    fn add(&mut self, item: &Self, count: usize) {
        self.rows += item.rows * count;
        let add = |total: &mut BigInt, value: &BigInt| {
            if count == 1 {
                *total += value;
            } else {
                *total += value * count;
            }
        };
        add(&mut self.absolute_gap, &item.absolute_gap);
        for (total, value) in self.squared.iter_mut().zip(&item.squared) {
            add(total, value);
        }
    }

    fn change(&self, unit: i32) -> Result<RegressionChange> {
        let n = self.rows as f64;
        let mae = mean(&self.absolute_gap, unit, self.rows);
        let [a, b] = &self.squared;
        let gap = a - b;
        // sqrt(A/n) - sqrt(B/n) = ((A-B)/n) / (sqrt(A/n) + sqrt(B/n)).
        // Normalize the numerator and pooled roots separately. Subtracting
        // two rounded roots could lose a small improvement (or overflow).
        let rmse = if gap.bits() == 0 {
            0.
        } else {
            let k = a.bits().max(b.bits()) as i32 / 2;
            let root = |s| (scaled(s, -2 * k) / n).sqrt();
            let d = gap.bits() as i32;
            scalbn((scaled(&gap, -d) / n) / (root(a) + root(b)), unit + d - k)
        };
        // Near MAX, rounding in either division can cause a false overflow,
        // or conceal a true one. Compare the exact totals at that boundary.
        if mae.abs().max(rmse.abs()) >= f64::MAX * (1. - 16. * f64::EPSILON) {
            return self.check_limit(unit, mae, rmse);
        }
        Ok(RegressionChange { mae, rmse })
    }

    fn mse_change(&self, error_unit: i32) -> Result<f64> {
        let unit = 2 * error_unit;
        let gap = &self.squared[0] - &self.squared[1];
        let overflow = "MSE change overflow; rescale targets and forecasts";
        if gap.bits() as i32 + unit >= 1024 {
            // Compare in a unit that represents both the squared gap and MAX.
            // A true excess can be small enough to round back to MAX.
            let comparison_unit = unit.min(error_unit);
            let limit = integer(f64::MAX, comparison_unit) * self.rows;
            let magnitude = gap.magnitude() << (unit - comparison_unit) as usize;
            if &magnitude > limit.magnitude() {
                return Err(overflow);
            }
        }
        rounded_ratio(gap, BigInt::from(self.rows), unit).ok_or(overflow)
    }

    #[cold]
    fn check_limit(&self, unit: i32, mae: f64, rmse: f64) -> Result<RegressionChange> {
        let limit = integer(f64::MAX, unit);
        let absolute = &limit * self.rows;
        let squared = &absolute * limit;
        let [a, b] = &self.squared;
        let (high, low) = (a.max(b), a.min(b));
        // sqrt(high) - sqrt(low) > sqrt(squared) iff the excess is
        // positive and its square exceeds 4 * low * squared.
        let excess = high - low - &squared;
        let root_cmp = if excess.sign() == Sign::Minus {
            Ordering::Less
        } else {
            (&excess * &excess).cmp(&(low * squared * 4_u8))
        };
        let bounded = |v: f64, cmp| match cmp {
            Ordering::Greater => Err("regression change overflow; rescale targets and forecasts"),
            Ordering::Equal => Ok(f64::MAX.copysign(v)),
            Ordering::Less => Ok(v.clamp(-f64::MAX, f64::MAX)),
        };
        Ok(RegressionChange {
            mae: bounded(mae, self.absolute_gap.magnitude().cmp(absolute.magnitude()))?,
            rmse: bounded(rmse, root_cmp)?,
        })
    }
}

/// Paired MAE and RMSE reductions for **fixed** incumbent and candidate
/// forecasts. Every item has equal draw probability. An item contributes
/// all of its rows on every appearance. Divide by the number of sampled
/// rows, and take the square roots after pooling squared errors.
///
/// The opt-in MSE methods report the squared-error gap before taking roots.
/// They subtract the two exact totals and divide once in squared target units.
///
/// ```
/// use sklearn_rust::{array, metrics::PairedRegressionBootstrap};
/// let plan = PairedRegressionBootstrap::new(
///     &array![0., 0., 0.], &array![6., 1., 1.], &array![2., 2., 2.], &[2, 17, 17])?;
/// assert!(plan.observed().mae > 0.);
/// assert_eq!(plan.leave_one_out(2)?.mae, -1.);
/// let report = plan.sample(2_000, 42)?;
/// assert_eq!(report.defined, 2_000);
/// # Ok::<(), sklearn_rust::Error>(())
/// ```
#[derive(Debug)]
pub struct PairedRegressionBootstrap {
    keys: Vec<usize>,
    items: Vec<Totals>,
    unit: i32,
    observed: RegressionChange,
    total: Totals,
    target_moments: Option<Vec<r2::TargetMoments>>,
}

impl PairedRegressionBootstrap {
    /// Supply one item key per row. Keys may be nonconsecutive. Finite inputs
    /// are accumulated in exact binary units before converting the reductions
    /// to `f64`. A nonfinite change is an error. Only aggregate totals are kept.
    pub fn new(y: &Vector, incumbent: &Vector, candidate: &Vector, keys: &[usize]) -> Result<Self> {
        Self::from_rows(y, incumbent, candidate, keys, |_, _| {})
    }

    fn from_rows(
        y: &Vector,
        incumbent: &Vector,
        candidate: &Vector,
        keys: &[usize],
        mut observe_target: impl FnMut(usize, &BigInt),
    ) -> Result<Self> {
        if y.is_empty() || [incumbent.len(), candidate.len(), keys.len()] != [y.len(); 3] {
            return Err("expected one target, two forecasts and one item key per row");
        }
        let unit = common_unit(y.iter().chain(incumbent).chain(candidate).copied())
            .ok_or("expected finite targets and forecasts")?;
        let mut by_item = BTreeMap::<_, Totals>::new();
        for (i, &key) in keys.iter().enumerate() {
            let item = by_item.entry(key).or_default();
            let target = integer(y[i], unit);
            observe_target(key, &target);
            let a = integer(incumbent[i], unit) - &target;
            let b = integer(candidate[i], unit) - target;
            item.rows += 1;
            item.squared[0] += &a * &a;
            item.squared[1] += &b * &b;
            item.absolute_gap += BigInt::from(a.into_parts().1) - BigInt::from(b.into_parts().1);
        }
        let (keys, items): (Vec<_>, Vec<_>) = by_item.into_iter().unzip();
        let mut all = Totals::default();
        for item in &items {
            keys.len()
                .checked_mul(item.rows)
                .ok_or("resampled row count overflow")?;
            all.add(item, 1);
        }
        Ok(Self {
            keys,
            items,
            unit,
            observed: all.change(unit)?,
            total: all,
            target_moments: None,
        })
    }

    /// Ascending item keys, the order for explicit multiplicities.
    pub fn groups(&self) -> &[usize] {
        &self.keys
    }

    /// Changes on the full sample with each item included once.
    pub fn observed(&self) -> RegressionChange {
        self.observed
    }

    /// Full-sample MSE change in squared target units: incumbent minus
    /// candidate. An out-of-range change returns an error. The other metrics
    /// can still be used when the MSE change overflows.
    pub fn observed_mse(&self) -> Result<f64> {
        self.total.mse_change(self.unit)
    }

    /// Compare fixed forecasts on distinct group keys and all remaining keys.
    /// Supply a nonempty proper subset in any order. Each row contributes
    /// once. The complement is computed by exact subtraction before taking
    /// means and roots. Returns an error for unknown or repeated keys or if
    /// a change exceeds the finite range. Scratch space is O(selected groups);
    /// the plan retains no previous partitions.
    ///
    /// ```
    /// use sklearn_rust::{array, metrics::PairedRegressionBootstrap};
    /// use std::cmp::Ordering::Equal;
    /// let plan = PairedRegressionBootstrap::new(
    ///     &array![0.,0.,0.,0.,0.,0.], &array![3.,4.,0.,1.,2.,0.],
    ///     &array![0.,0.,4.,1.,0.,2.], &[11,11,17,29,58,79])?;
    /// let (mut reversals, mut ties) = (0, 0);
    /// for (i, &left) in plan.groups().iter().enumerate() {
    ///     for &right in &plan.groups()[i+1..] {
    ///         let p = plan.paired_partition(&[left, right])?;
    ///         let (a, b) = (p.selected.squared_order, p.complement.squared_order);
    ///         if a == Equal || b == Equal { ties += 1; }
    ///         else if a != b { reversals += 1; }
    ///     }
    /// }
    /// assert_eq!((reversals, ties), (7, 2));
    /// # Ok::<_, sklearn_rust::Error>(())
    /// ```
    pub fn paired_partition(&self, selected_keys: &[usize]) -> Result<RegressionPartition> {
        let n = selected_keys.len();
        if n == 0 || n >= self.keys.len() {
            return Err("expected a nonempty proper subset of groups");
        }
        let mut keys = selected_keys.to_vec();
        keys.sort_unstable();
        if keys.windows(2).any(|w| w[0] == w[1]) {
            return Err("duplicate group key");
        }
        let mut selected = Totals::default();
        for key in keys {
            let i = self
                .keys
                .binary_search(&key)
                .map_err(|_| "unknown group key")?;
            selected.add(&self.items[i], 1);
        }
        Ok(RegressionPartition {
            selected: selected.losses(n, self.unit)?,
            complement: self
                .total
                .without(&selected)
                .losses(self.keys.len() - n, self.unit)?,
        })
    }

    /// Remove all readings of one known item. Requires at least two items.
    pub fn leave_one_out(&self, key: usize) -> Result<RegressionChange> {
        self.omit_item(key)?.change(self.unit)
    }

    /// MSE change after removing all readings of one known item.
    pub fn leave_one_out_mse(&self, key: usize) -> Result<f64> {
        self.omit_item(key)?.mse_change(self.unit)
    }

    fn omit_index(&self, key: usize) -> Result<usize> {
        let omit = self
            .keys
            .binary_search(&key)
            .map_err(|_| "unknown item key")?;
        if self.keys.len() == 1 {
            return Err("omitting the only item would leave no rows");
        }
        Ok(omit)
    }

    fn omit_item(&self, key: usize) -> Result<Totals> {
        let omit = self.omit_index(key)?;
        Ok(self.total.without(&self.items[omit]))
    }

    /// One shared vector of G multiplicities summing to G, the number of items.
    pub fn difference(&self, counts: &[usize]) -> Result<RegressionChange> {
        self.draw_totals(counts)?.change(self.unit)
    }

    /// Paired MSE reduction for one draw, dividing by the sampled row count.
    /// Validates multiplicities exactly as [`Self::difference`] does.
    pub fn difference_mse(&self, counts: &[usize]) -> Result<f64> {
        self.draw_totals(counts)?.mse_change(self.unit)
    }

    fn draw_totals(&self, counts: &[usize]) -> Result<Totals> {
        validate_counts(counts, self.keys.len())?;
        let mut total = Totals::default();
        for (item, &count) in self.items.iter().zip(counts) {
            if count != 0 {
                total.add(item, count);
            }
        }
        Ok(total)
    }

    /// Stream explicit counts, retaining one pair of changes per draw.
    pub fn resample<I, T>(&self, draws: I) -> Result<RegressionBootstrapReport>
    where
        I: IntoIterator<Item = T>,
        T: AsRef<[usize]>,
    {
        self.summarize(draws.into_iter().map(|d| self.difference(d.as_ref())))
    }

    /// MSE changes in the supplied draw order, aligned with [`Self::resample`]
    /// on the same multiplicities. An invalid draw fails the operation.
    pub fn resample_mse<I, T>(&self, draws: I) -> Result<Vec<f64>>
    where
        I: IntoIterator<Item = T>,
        T: AsRef<[usize]>,
    {
        let values: Vec<_> = draws
            .into_iter()
            .map(|d| self.difference_mse(d.as_ref()))
            .collect::<Result<_>>()?;
        if values.is_empty() {
            return Err("expected at least one bootstrap draw");
        }
        Ok(values)
    }

    /// Draw G items with replacement per attempt using MT19937 and masked
    /// rejection sampling. A single item gives the observed changes every time.
    pub fn sample(&self, draws: usize, seed: u32) -> Result<RegressionBootstrapReport> {
        if draws > isize::MAX as usize / size_of::<RegressionChange>() {
            return Err("too many bootstrap draws");
        }
        self.summarize(sampled(self.keys.len(), draws, seed, |counts| {
            self.difference(counts)
        }))
    }

    /// MSE changes on the same item draws as [`Self::sample`] for the same
    /// seed. These changes measure sensitivity of fixed forecasts, excluding
    /// uncertainty from training and model selection.
    pub fn sample_mse(&self, draws: usize, seed: u32) -> Result<Vec<f64>> {
        if draws == 0 {
            return Err("expected at least one bootstrap draw");
        }
        if draws > isize::MAX as usize / size_of::<f64>() {
            return Err("too many bootstrap draws");
        }
        sampled(self.keys.len(), draws, seed, |counts| {
            self.difference_mse(counts)
        })
        .collect()
    }

    fn summarize(
        &self,
        source: impl Iterator<Item = Result<RegressionChange>>,
    ) -> Result<RegressionBootstrapReport> {
        let mut draws = Vec::new();
        let mut joint = [[0; 3]; 3];
        let index = |v: f64| usize::from(v >= 0.) + usize::from(v > 0.);
        for pair in source {
            let change = pair?;
            joint[index(change.mae)][index(change.rmse)] += 1;
            draws.push(change);
        }
        if draws.is_empty() {
            return Err("expected at least one bootstrap draw");
        }
        Ok(RegressionBootstrapReport {
            items: self.keys.len(),
            observed: self.observed,
            attempted: draws.len(),
            defined: draws.len(),
            joint,
            draws,
        })
    }
}
