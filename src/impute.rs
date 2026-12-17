//! Impute NaNs using training statistics, neighboring observations or chained regressions.
use crate::{Matrix, Result, Vector, array_all, preprocessing::quantile, reduction::roundoff};
#[cfg(feature = "serde")]
mod checkpoint;
mod iterative;
pub use iterative::{ChainedImputation, ImputationOrder, ImputationStep, IterativeImputer};
mod knn;
mod sparse;
#[cfg(feature = "full")]
pub use ferrolearn_preprocess::{ImputeStrategy, imputer as backend};
pub use knn::{KNNImputer, NeighborImputation};

#[derive(Clone, Copy, Debug)]
pub enum Strategy {
    Mean,
    Median,
}

/// Numeric imputation for NaNs. Fit only on training data. All-missing columns
/// are dropped unless `keep_empty_features` requests a zero fallback.
pub struct SimpleImputer {
    pub strategy: Strategy,
    pub keep_empty_features: bool,
}

#[derive(Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct Imputation {
    #[cfg_attr(feature = "serde", serde(serialize_with = "crate::nullable::write"))]
    statistics: Vector,
    #[cfg_attr(feature = "serde", serde(skip))]
    retained: Vec<usize>,
    #[cfg_attr(feature = "serde", serde(skip_serializing_if = "Option::is_none"))]
    indicator: Option<MissingIndicator>,
}

fn validate(x: &Matrix) -> Result<()> {
    if x.is_empty() || !array_all(x.view(), |v| !v.is_infinite()) {
        return Err("expected a nonempty matrix of finite values or NaNs");
    }
    Ok(())
}

// Count gaps, not stored values: a zero contributes to the divisor even
// when CSR omits it. Imputation and class centroids both visit nonzero
// observations in row order and supply the full row count for each group.
#[derive(Clone, Copy)]
pub(crate) struct Mean {
    sum: f64,
    gaps: usize,
    tail: f64,
    error_mass: f64,
}

impl Mean {
    pub(crate) const EMPTY: Self = Self {
        sum: 0.,
        gaps: 0,
        tail: 0.,
        error_mass: 0.,
    };

    // Generic CSR fits can be compiled in the caller's crate. Keep the
    // ordinary addition available there without a call per stored entry.
    #[inline]
    pub(crate) fn observe(&mut self, value: f64) {
        if value.is_nan() {
            self.gaps += 1;
        } else if value != 0. {
            let next = self.sum + value;
            // TwoSum recovers both rounding pieces without comparing the
            // magnitudes of each reading and the running sum.
            let added = next - self.sum;
            let error = (self.sum - (next - added)) + (value - added);
            self.sum = next;
            self.tail += error;
            self.error_mass += error.abs();
        }
    }

    fn needs_retry(self, rows: usize) -> bool {
        let total = self.sum + self.tail;
        // The correction is itself a sum. Its rounding error can be of
        // order n * epsilon * sum(|error|). Revisit the column if that
        // reaches the scale of rounding the total, or a sum overflowed.
        !total.is_finite()
            || (self.error_mass != 0. && total.abs() <= (rows - self.gaps) as f64 * self.error_mass)
    }

    pub(crate) fn column(
        values: impl ExactSizeIterator<Item = f64> + Clone,
    ) -> (usize, Option<f64>) {
        let mut mean = Self::EMPTY;
        for value in values.clone() {
            mean.observe(value);
        }
        mean.dense_statistic(values)
    }

    fn dense_statistic(self, values: impl ExactSizeIterator<Item = f64>) -> (usize, Option<f64>) {
        let rows = values.len();
        let retry = self.needs_retry(rows).then(|| {
            let mut sum = ExpandedMean::new();
            for value in values {
                sum.observe(value, rows);
            }
            sum
        });
        self.statistic(rows, retry.as_ref())
    }

    // Rows may be sparse or grouped by class. Revisit them at most once
    // for all uncertain columns together, without storing the observations.
    pub(crate) fn statistics(
        means: &[Self],
        rows: usize,
        replay: impl FnOnce(&mut dyn FnMut(usize, f64)),
    ) -> Result<impl Fn(usize) -> (usize, Option<f64>) + '_> {
        let mut retries = Vec::new();
        for (j, mean) in means.iter().enumerate() {
            if mean.needs_retry(rows) {
                if retries.is_empty() {
                    retries
                        .try_reserve_exact(means.len())
                        .map_err(|_| "too many columns for mean corrections")?;
                    retries.resize_with(means.len(), || None);
                }
                retries[j] = Some(Box::new(ExpandedMean::new()));
            }
        }
        if !retries.is_empty() {
            replay(&mut |j, value| {
                if let Some(sum) = &mut retries[j] {
                    sum.observe(value, rows);
                }
            });
        }
        Ok(move |j: usize| means[j].statistic(rows, retries.get(j).and_then(Option::as_deref)))
    }

    fn statistic(self, rows: usize, retry: Option<&ExpandedMean>) -> (usize, Option<f64>) {
        let count = rows - self.gaps;
        let mean = (count > 0).then(|| match retry {
            Some(sum) => sum.finish(count as f64),
            None => (self.sum + self.tail) / count as f64,
        });
        (count, mean)
    }
}

struct ExpandedMean {
    sum: f64,
    divisor: f64,
    parts: Vec<f64>,
}

impl ExpandedMean {
    fn new() -> Self {
        Self {
            sum: 0.,
            divisor: 1.,
            parts: Vec::new(),
        }
    }

    fn correct(&mut self, mut value: f64) {
        if value == 0. {
            return;
        }
        // Carry each rounded sum up through non-overlapping parts, keeping
        // its exact remainder below it. Only the f64 exponent range limits
        // the number of distinct scales, not the number of observations.
        self.parts.retain_mut(|part| {
            let next = *part + value;
            *part = roundoff(*part, value, next);
            value = next;
            *part != 0.
        });
        if value != 0. {
            self.parts.push(value);
        }
    }

    // A finite mean can have an unrepresentable sum. Scale the high part
    // by a power of two with room for every remaining row. Keep the tail
    // in input units, including any subnormal bits lost while scaling.
    fn observe(&mut self, value: f64, rows: usize) {
        if value.is_nan() || value == 0. {
            return;
        }
        if self.divisor == 1. && !(self.sum + value).is_finite() {
            self.divisor = 2. * rows.next_power_of_two() as f64;
            self.sum /= self.divisor;
        }
        let term = value / self.divisor;
        let next = self.sum + term;
        self.correct(roundoff(self.sum, term, next) * self.divisor);
        self.correct(value - term * self.divisor);
        self.sum = next;
    }

    fn finish(&self, n: f64) -> f64 {
        // Cancel opposing high parts before adding smaller readings.
        let mut total = self.sum * self.divisor;
        for &part in self.parts.iter().rev() {
            total += part;
        }
        if total.is_finite() {
            return total / n;
        }
        // Even the correction alone can push the sum over MAX. Divide
        // first and account for rounding before restoring the input units.
        let mean = self.sum / n;
        let mut remainder = (-mean).mul_add(n, self.sum);
        for &part in self.parts.iter().rev() {
            remainder += part / self.divisor;
        }
        (mean + remainder / n) * self.divisor
    }
}

impl SimpleImputer {
    pub fn new(strategy: Strategy) -> Self {
        Self {
            strategy,
            keep_empty_features: false,
        }
    }

    pub fn fit(&self, x: &Matrix) -> Result<Imputation> {
        self.fit_with_options(x, false)
    }

    /// Optionally append flags for training columns with missing values,
    /// even when their imputed values are dropped.
    pub fn fit_with_options(&self, x: &Matrix, add_indicator: bool) -> Result<Imputation> {
        validate(x)?;
        let width = x.ncols();
        if matches!(self.strategy, Strategy::Mean) {
            // Scan packed rows once instead of revisiting a cache line for
            // each feature. Strided inputs need only one accumulator at a time.
            if let Some(data) = x.as_slice() {
                let mut means = vec![Mean::EMPTY; width];
                for row in data.chunks_exact(width) {
                    for (mean, &value) in means.iter_mut().zip(row) {
                        mean.observe(value);
                    }
                }
                return self.fit_columns(x.dim(), add_indicator, |j| {
                    means[j].dense_statistic(x.column(j).iter().copied())
                });
            }
            return self.fit_columns(x.dim(), add_indicator, |j| {
                Mean::column(x.column(j).iter().copied())
            });
        }
        self.fit_columns(x.dim(), add_indicator, |j| {
            let mut values: Vec<_> = x
                .column(j)
                .iter()
                .copied()
                .filter(|v| !v.is_nan())
                .collect();
            values.sort_unstable_by(f64::total_cmp);
            let median = (!values.is_empty()).then(|| quantile(&values, 0.5));
            (values.len(), median)
        })
    }

    // Both representations must learn the same output layout, including
    // indicators for dropped columns and the keep-empty zero fallback.
    fn fit_columns(
        &self,
        (rows, width): (usize, usize),
        add_indicator: bool,
        mut statistic: impl FnMut(usize) -> (usize, Option<f64>),
    ) -> Result<Imputation> {
        let mut statistics = Vector::from_elem(width, f64::NAN);
        let mut retained = Vec::new();
        let mut indicator = add_indicator.then(|| MissingIndicator {
            width,
            columns: Vec::new(),
            error_on_new: false,
        });
        for j in 0..width {
            let (count, value) = statistic(j);
            if count < rows
                && let Some(flags) = &mut indicator
            {
                flags.columns.push(j);
            }
            if let Some(v) = value.or(self.keep_empty_features.then_some(0.)) {
                if !v.is_finite() {
                    return Err("invalid imputation statistic");
                }
                statistics[j] = v;
                retained.push(j);
            }
        }
        Ok(Imputation {
            statistics,
            retained,
            indicator,
        })
    }
}

impl Imputation {
    /// Input column indices of the imputed values, before any indicators.
    pub fn retained_features(&self) -> &[usize] {
        &self.retained
    }
    /// Fitted flag columns, including an empty set when training had no gaps.
    pub fn indicator(&self) -> Option<&MissingIndicator> {
        self.indicator.as_ref()
    }
    /// Original input indices of flags appended by `transform`.
    pub fn indicator_features(&self) -> &[usize] {
        self.indicator().map_or(&[], MissingIndicator::features)
    }
    pub fn statistics(&self) -> &Vector {
        &self.statistics
    }
    pub fn transform(&self, x: &Matrix) -> Result<Matrix> {
        validate(x)?;
        if x.ncols() != self.statistics.len() {
            return Err("feature count mismatch");
        }
        let flags = self.indicator_features();
        let width = self.retained.len();
        Ok(Matrix::from_shape_fn(
            (x.nrows(), width + flags.len()),
            |(i, j)| {
                if j >= width {
                    return f64::from(x[[i, flags[j - width]]].is_nan());
                }
                let c = self.retained[j];
                let v = x[[i, c]];
                if v.is_nan() { self.statistics[c] } else { v }
            },
        ))
    }
}

/// Track columns with NaNs in the training set. Reject new missing columns.
#[derive(Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct MissingIndicator {
    width: usize,
    columns: Vec<usize>,
    error_on_new: bool,
}

impl MissingIndicator {
    pub fn fit(x: &Matrix) -> Result<Self> {
        Self::fit_with_options(x, false, true)
    }
    pub fn fit_with_options(x: &Matrix, all_features: bool, error_on_new: bool) -> Result<Self> {
        validate(x)?;
        let columns = (0..x.ncols())
            .filter(|&j| all_features || x.column(j).iter().any(|v| v.is_nan()))
            .collect();
        Ok(Self {
            width: x.ncols(),
            columns,
            error_on_new,
        })
    }
    pub fn features(&self) -> &[usize] {
        &self.columns
    }
    pub fn transform(&self, x: &Matrix) -> Result<Matrix> {
        validate(x)?;
        if x.ncols() != self.width
            || (self.error_on_new
                && (0..self.width).any(|j| {
                    self.columns.binary_search(&j).is_err()
                        && x.column(j).iter().any(|v| v.is_nan())
                }))
        {
            return Err("unexpected columns or new missing values");
        }
        Ok(Matrix::from_shape_fn(
            (x.nrows(), self.columns.len()),
            |(i, j)| f64::from(x[[i, self.columns[j]]].is_nan()),
        ))
    }
}
