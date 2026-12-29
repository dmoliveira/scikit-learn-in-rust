//! Impute NaNs using training statistics, neighboring observations or chained regressions.
use crate::{
    Matrix, Result, Vector, array_all,
    binary_units::{integer, rounded_ratio},
    preprocessing::quantiles::landmark,
};
use num_bigint::BigInt;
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
#[derive(Clone)]
pub(crate) struct Mean {
    sum: f64,
    tail: f64,
    // Allocate a wide residual only if two doubles cannot hold the sum.
    extra: Option<Box<BigInt>>,
    gaps: usize,
}

impl Mean {
    const UNIT: i32 = -1074;
    pub(crate) const EMPTY: Self = Self {
        sum: 0.,
        tail: 0.,
        extra: None,
        gaps: 0,
    };

    // Knuth's TwoSum returns the rounded sum and its exact residual unless
    // an operation overflows. Even for a finite sum, sum - a can overflow
    // near f64::MAX. Either overflow makes the residual nonfinite.
    #[inline]
    fn two_sum(a: f64, b: f64) -> (f64, f64) {
        let sum = a + b;
        let part = sum - a;
        (sum, (a - (sum - part)) + (b - part))
    }

    // Generic CSR fits can be compiled in the caller's crate. Keep the
    // ordinary addition available there without a call per stored entry.
    #[inline]
    pub(crate) fn observe(&mut self, value: f64) {
        if value.is_nan() {
            self.gaps += 1;
        } else if value != 0. {
            let (sum, error) = Self::two_sum(self.sum, value);
            if !error.is_finite() {
                self.preserve(value);
                return;
            }
            self.sum = sum;
            let (tail, lost) = Self::two_sum(self.tail, error);
            if lost != 0. {
                // On overflow keep the old tail and save the whole correction.
                if !lost.is_finite() {
                    self.preserve(error);
                    return;
                }
                self.preserve(lost);
            }
            self.tail = tail;
        }
    }

    // Both floating parts may later cancel. Store any residual in units
    // of the smallest subnormal without retaining the observations.
    #[cold]
    fn preserve(&mut self, lost: f64) {
        **self.extra.get_or_insert_with(Box::default) += integer(lost, Self::UNIT);
    }

    fn statistic(&self, rows: usize) -> (usize, Option<f64>) {
        let count = rows - self.gaps;
        (count, (count > 0).then(|| self.finish(count)))
    }

    pub(crate) fn finish(&self, count: usize) -> f64 {
        // Divide directly only when both operands are exact. Rounding
        // 1 + 2^-53 before dividing by three changes the last bit.
        let (total, error) = Self::two_sum(self.sum, self.tail);
        if error == 0. && self.extra.is_none() && count as u64 <= 1 << 53 {
            return total / count as f64;
        }
        let mut units = integer(self.sum, Self::UNIT) + integer(self.tail, Self::UNIT);
        if let Some(extra) = self.extra.as_deref() {
            units += extra;
        }
        rounded_ratio(units, BigInt::from(count), Self::UNIT)
            .expect("the mean of finite observations is finite")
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
        let (rows, width) = x.dim();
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
                return self.fit_columns(x.dim(), add_indicator, |j| means[j].statistic(rows));
            }
            return self.fit_columns(x.dim(), add_indicator, |j| {
                let mut mean = Mean::EMPTY;
                for &value in x.column(j) {
                    mean.observe(value);
                }
                mean.statistic(rows)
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
            // The median is the middle value or the midpoint of the two
            // middle values. Halving each reading first can round both to zero.
            let median = (!values.is_empty()).then(|| landmark(&values, 0, 0.5));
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
