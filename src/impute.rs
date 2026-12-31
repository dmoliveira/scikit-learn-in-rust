//! Impute NaNs or a finite marker using training statistics, neighboring
//! observations or chained regressions.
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
mod source_priority;
pub use source_priority::{SelectedReadings, select_backup_columns};
mod sparse;
#[cfg(feature = "full")]
pub use ferrolearn_preprocess::{ImputeStrategy, imputer as backend};
pub use knn::{KNNImputer, NeighborImputation};
pub(crate) use sparse::median as sparse_median;

/// Numeric fills for [`SimpleImputer`] and the first pass of [`IterativeImputer`].
/// Retained empty columns use zero unless a constant was supplied.
#[derive(Clone, Copy, Debug)]
pub enum Strategy {
    Mean,
    Median,
    /// Use the smallest value among those tied for the highest count.
    MostFrequent,
    /// Use a finite number, including for retained empty columns.
    Constant(f64),
}

impl Strategy {
    fn empty_fill(self) -> f64 {
        match self {
            Self::Constant(v) => v,
            _ => 0.,
        }
    }
}

// Zeros need no storage, even when they tie for the mode. Compare by value
// so that a negative candidate wins such a tie and a positive one loses.
fn most_frequent(nonzero: &mut [f64], count: usize) -> f64 {
    let mut best = 0.;
    let mut frequency = count - nonzero.len();
    if frequency > count / 2 {
        return best;
    }
    nonzero.sort_unstable_by(f64::total_cmp);
    for group in nonzero.chunk_by(|a, b| a == b) {
        if group.len() > frequency || (group.len() == frequency && group[0] < best) {
            best = group[0];
            frequency = group.len();
        }
    }
    best
}

/// Numeric imputation for NaNs or a finite marker. Fit only on training data. All-missing columns
/// are dropped unless `keep_empty_features` requests a fallback.
///
/// ```
/// use sklearn_rust::{array, impute::{SimpleImputer, Strategy}};
/// let rows = array![[0., 2.], [-1., 4.], [0., 4.], [-1., f64::NAN]];
/// let q = array![[f64::NAN, f64::NAN]];
/// let modes = SimpleImputer::new(Strategy::MostFrequent).fit(&rows)?;
/// assert_eq!(modes.transform(&q)?, array![[-1., 4.]]);
/// let fixed = SimpleImputer::new(Strategy::Constant(3.)).fit(&rows)?;
/// assert_eq!(fixed.transform(&q)?, array![[3., 3.]]);
/// # Ok::<_, sklearn_rust::Error>(())
/// ```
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
    #[cfg_attr(feature = "serde", serde(skip_serializing_if = "Marker::is_nan"))]
    marker: Marker,
}

// None is the original NaN convention. Keep a finite sentinel alongside
// the fitted statistics even if the caller did not request flags.
#[derive(Clone, Copy, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize), serde(transparent))]
struct Marker(Option<f64>);

impl Marker {
    fn new(value: f64) -> Result<Self> {
        if value.is_infinite() {
            return Err("expected a finite missing marker or NaN");
        }
        Ok(Self(value.is_finite().then_some(value)))
    }

    #[cfg(feature = "serde")]
    fn is_nan(&self) -> bool {
        self.0.is_none()
    }

    fn value(self) -> f64 {
        self.0.unwrap_or(f64::NAN)
    }

    fn check_dense(self, x: &Matrix, width: usize) -> Result<()> {
        if self.0.is_some() {
            crate::check(x, width)
        } else {
            validate(x)?;
            crate::check_shape(x, width)
        }
    }

    #[inline]
    fn missing(self, value: f64) -> bool {
        self.0.map_or_else(|| value.is_nan(), |v| value == v)
    }

    // The shared mean accumulator already counts NaNs as gaps.
    #[inline]
    fn reading(self, value: f64) -> f64 {
        if self.0 == Some(value) {
            f64::NAN
        } else {
            value
        }
    }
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
        self.fit_with_marker(x, f64::NAN, add_indicator)
    }

    /// Fit column fills using `marker` for missing observations. With
    /// a finite marker, all readings must be finite. The model uses the same
    /// marker on new rows and when appending training-gap indicators.
    ///
    /// ```
    /// use sklearn_rust::{array, impute::{SimpleImputer, Strategy}};
    /// let x = array![[-99., 2.], [4., 6.]];
    /// let fit = SimpleImputer::new(Strategy::Mean).fit_with_marker(&x, -99., true)?;
    /// assert_eq!(fit.statistics(), &array![4., 4.]);
    /// assert_eq!(fit.transform(&array![[-99., -99.]])?, array![[4., 4., 1.]]);
    /// # Ok::<_, sklearn_rust::Error>(())
    /// ```
    pub fn fit_with_marker(
        &self,
        x: &Matrix,
        marker: f64,
        add_indicator: bool,
    ) -> Result<Imputation> {
        let (rows, width) = x.dim();
        let marker = Marker::new(marker)?;
        marker.check_dense(x, width)?;
        if matches!(self.strategy, Strategy::Mean) {
            // Scan packed rows once instead of revisiting a cache line for
            // each feature. Strided inputs need only one accumulator at a time.
            if let Some(data) = x.as_slice() {
                let mut means = vec![Mean::EMPTY; width];
                for row in data.chunks_exact(width) {
                    for (mean, &value) in means.iter_mut().zip(row) {
                        mean.observe(marker.reading(value));
                    }
                }
                return self
                    .fit_columns(x.dim(), marker, add_indicator, |j| means[j].statistic(rows));
            }
            return self.fit_columns(x.dim(), marker, add_indicator, |j| {
                let mut mean = Mean::EMPTY;
                for &value in x.column(j) {
                    mean.observe(marker.reading(value));
                }
                mean.statistic(rows)
            });
        }
        if let Strategy::Constant(fill) = self.strategy {
            return self.fit_columns(x.dim(), marker, add_indicator, |j| {
                let n = x.column(j).iter().filter(|&&v| !marker.missing(v)).count();
                (n, (n > 0).then_some(fill))
            });
        }
        self.fit_columns(x.dim(), marker, add_indicator, |j| {
            let mut values: Vec<_> = x
                .column(j)
                .iter()
                .copied()
                .filter(|&v| !marker.missing(v))
                .collect();
            if matches!(self.strategy, Strategy::MostFrequent) {
                let n = values.len();
                values.retain(|&v| v != 0.);
                return (n, (n > 0).then(|| most_frequent(&mut values, n)));
            }
            values.sort_unstable_by(f64::total_cmp);
            // The median is the middle value or the midpoint of the two
            // middle values. Halving each reading first can round both to zero.
            let median = (!values.is_empty()).then(|| landmark(&values, 0, 0.5));
            (values.len(), median)
        })
    }

    // Both representations must learn the same output layout, including
    // indicators for dropped columns and the fallback for retained ones.
    fn fit_columns(
        &self,
        (rows, width): (usize, usize),
        marker: Marker,
        add_indicator: bool,
        mut statistic: impl FnMut(usize) -> (usize, Option<f64>),
    ) -> Result<Imputation> {
        let fallback = self.strategy.empty_fill();
        if !fallback.is_finite() {
            return Err("expected a finite constant fill value");
        }
        let mut statistics = Vector::from_elem(width, f64::NAN);
        let mut retained = Vec::new();
        let mut indicator = add_indicator.then(|| MissingIndicator {
            width,
            columns: Vec::new(),
            error_on_new: false,
            marker,
        });
        for j in 0..width {
            let (count, value) = statistic(j);
            if count < rows
                && let Some(flags) = &mut indicator
            {
                flags.columns.push(j);
            }
            if let Some(v) = value.or(self.keep_empty_features.then_some(fallback)) {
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
            marker,
        })
    }
}

impl Imputation {
    /// The fitted finite marker, or NaN for the default convention.
    pub fn missing_value(&self) -> f64 {
        self.marker.value()
    }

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
        self.marker.check_dense(x, self.statistics.len())?;
        let flags = self.indicator_features();
        let width = self.retained.len();
        Ok(Matrix::from_shape_fn(
            (x.nrows(), width + flags.len()),
            |(i, j)| {
                if j >= width {
                    return f64::from(self.marker.missing(x[[i, flags[j - width]]]));
                }
                let c = self.retained[j];
                let v = x[[i, c]];
                if self.marker.missing(v) {
                    self.statistics[c]
                } else {
                    v
                }
            },
        ))
    }
}

/// Track columns with missing readings. By default, flag NaNs and reject
/// new missing columns. The fitted marker also applies to later queries.
#[derive(Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct MissingIndicator {
    width: usize,
    columns: Vec<usize>,
    error_on_new: bool,
    // The original checkpoint omits the marker and always flags NaN.
    #[cfg_attr(feature = "serde", serde(skip_serializing_if = "Marker::is_nan"))]
    marker: Marker,
}

impl MissingIndicator {
    fn new(width: usize, marker: f64, error_on_new: bool) -> Result<Self> {
        Ok(Self {
            width,
            columns: Vec::new(),
            error_on_new,
            marker: Marker::new(marker)?,
        })
    }

    pub fn fit(x: &Matrix) -> Result<Self> {
        Self::fit_with_options(x, false, true)
    }
    pub fn fit_with_options(x: &Matrix, all_features: bool, error_on_new: bool) -> Result<Self> {
        Self::fit_with_marker(x, f64::NAN, all_features, error_on_new)
    }

    /// Flag a numeric marker. Finite markers require finite observations;
    /// NaN selects the default behavior. Zero is allowed only for dense data.
    ///
    /// ```
    /// use sklearn_rust::{array, impute::MissingIndicator};
    /// let train = array![[3., -99.], [0., 2.]];
    /// let flags = MissingIndicator::fit_with_marker(&train, -99., false, true)?;
    /// assert_eq!(flags.features(), &[1]);
    /// assert_eq!(flags.transform(&train)?, array![[1.], [0.]]);
    /// assert!(flags.transform(&array![[-99., 3.]]).is_err());
    /// # Ok::<_, sklearn_rust::Error>(())
    /// ```
    pub fn fit_with_marker(
        x: &Matrix,
        marker: f64,
        all_features: bool,
        error_on_new: bool,
    ) -> Result<Self> {
        let mut model = Self::new(x.ncols(), marker, error_on_new)?;
        model.marker.check_dense(x, model.width)?;
        model.columns = (0..x.ncols())
            .filter(|&j| all_features || x.column(j).iter().any(|&v| model.marker.missing(v)))
            .collect();
        Ok(model)
    }
    /// The fitted finite marker, or NaN for the default indicator.
    pub fn missing_value(&self) -> f64 {
        self.marker.value()
    }
    pub fn features(&self) -> &[usize] {
        &self.columns
    }
    pub fn transform(&self, x: &Matrix) -> Result<Matrix> {
        self.marker.check_dense(x, self.width)?;
        if self.error_on_new
            && self.columns.len() != self.width
            && (0..self.width).any(|j| {
                self.columns.binary_search(&j).is_err()
                    && x.column(j).iter().any(|&v| self.marker.missing(v))
            })
        {
            return Err("unexpected columns or new missing values");
        }
        Ok(Matrix::from_shape_fn(
            (x.nrows(), self.columns.len()),
            |(i, j)| f64::from(self.marker.missing(x[[i, self.columns[j]]])),
        ))
    }
}
