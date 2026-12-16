//! Impute NaNs using training statistics, neighboring observations or chained regressions.
use crate::{Matrix, Result, Vector, preprocessing::quantile};
#[cfg(feature = "serde")]
mod checkpoint;
mod iterative;
pub use iterative::{ChainedImputation, ImputationOrder, ImputationStep, IterativeImputer};
mod knn;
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
    if x.is_empty() || x.iter().any(|v| v.is_infinite()) {
        return Err("expected a nonempty matrix of finite values or NaNs");
    }
    Ok(())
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
        let mut statistics = Vector::from_elem(x.ncols(), f64::NAN);
        let mut retained = Vec::new();
        let mut indicator = add_indicator.then(|| MissingIndicator {
            width: x.ncols(),
            columns: Vec::new(),
            error_on_new: false,
        });
        for (j, col) in x.columns().into_iter().enumerate() {
            let present = col.iter().copied().filter(|v| !v.is_nan());
            let (count, value) = match self.strategy {
                Strategy::Mean => {
                    let (n, mean) = present.fold((0_usize, 0.), |(n, m), v| {
                        let k = (n + 1) as f64;
                        (n + 1, m * (n as f64 / k) + v / k)
                    });
                    (n, (n > 0).then_some(mean))
                }
                Strategy::Median => {
                    let mut values: Vec<_> = present.collect();
                    values.sort_unstable_by(f64::total_cmp);
                    let median = (!values.is_empty()).then(|| quantile(&values, 0.5));
                    (values.len(), median)
                }
            };
            if count < x.nrows()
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
