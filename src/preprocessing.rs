//! Feature transformations, categorical encodings and incremental scaling.
use crate::{Axis, Matrix, Result, Vector, check, csr::CsrMatrix};
use ndarray::ArrayViewMut1;
use rayon::prelude::*;

mod standard;
pub use standard::{ObservedStandardScaler, StandardScaler};
mod scaling;
pub use scaling::{MaxAbsScaler, MinMaxScaler, RobustOptions, RobustScaler};
pub(crate) mod quantiles;
pub use quantiles::{QuantileMap, QuantileOutput, QuantileTransformer};
mod power;
pub use power::{PowerMap, PowerMethod, PowerTransformer};
mod bins;
pub use bins::{BinMap, BinStrategy, KBinsDiscretizer, QuantileMethod};
mod splines;
pub use splines::{
    SplineExtrapolation, SplineInteractions, SplineKnots, SplineMap, SplineTransformer,
    row_tensor_product,
};
mod labels;
pub(crate) use labels::indicators;
pub use labels::{LabelBinarizer, LabelEncoder};
mod multilabel;
pub use multilabel::MultiLabelBinarizer;
mod categorical;
pub use categorical::{
    CategoryOptions, DecodedCategory, DropCategory, MinFrequency, OneHotEncoder, OrdinalEncoder,
    UnknownCategory,
};
mod target;
pub use target::{
    CountEncoder, CountMap, TargetEncoder, TargetEncoding, TargetMap, TargetType, WeightedTargetMap,
};
mod time_decay;
pub use time_decay::{GroupTimeDecay, ReadingTime, group_time_decay};
mod polynomial;
pub use polynomial::{PolynomialFeatures, PolynomialMap};
mod function;
pub use function::{FittedFunction, FunctionTransformer};
mod group_kernel;
pub use group_kernel::GroupKernelCenterer;

#[cfg(feature = "full")]
pub use ferrolearn_preprocess as backend;

/// Remove the mean residual's contribution to a two-pass sum of squares.
/// Divide first only when squaring would overflow. Clamp finite rounding
/// noise and leave nonfinite results for the caller's overflow checks.
pub(crate) fn correct_scatter(sum: f64, residual: f64, n: f64) -> f64 {
    let correction = if residual.abs() <= f64::MAX.sqrt() {
        residual * residual / n
    } else {
        (residual / n) * residual
    };
    let corrected = sum - correction;
    if corrected.is_finite() && corrected < 0. {
        0.
    } else {
        corrected
    }
}

/// scikit-learn's `_is_constant_feature` bounds the uncertainty of a
/// two-pass variance. Use the same units for features and response columns
/// without replacing their measured scatter.
pub(crate) fn standard_divisor(mean: f64, scatter: f64, n: f64) -> f64 {
    let variance = scatter / n;
    let eps = n * f64::EPSILON;
    if variance <= eps * variance + (eps * mean).powi(2) {
        1.
    } else {
        variance.sqrt()
    }
}

#[derive(Clone, Copy)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Norm {
    L1,
    L2,
    Max,
}

/// Unit-length rows. The all-zero vector is left unchanged.
pub struct Normalizer(pub Norm);
impl Normalizer {
    pub fn transform(&self, x: &Matrix) -> Result<Matrix> {
        let mut out = x.clone();
        self.transform_inplace(&mut out)?;
        Ok(out)
    }

    pub fn transform_inplace(&self, x: &mut Matrix) -> Result<()> {
        check(x, x.ncols())?;
        x.axis_iter_mut(Axis(0))
            .into_par_iter()
            .with_min_len(256)
            .for_each(|row| self.normalize(row));
        Ok(())
    }

    /// Normalize only stored entries. Empty rows and explicit zeros retain
    /// their positions; no buffer depends on the number of columns.
    pub fn transform_sparse(&self, x: &CsrMatrix) -> CsrMatrix {
        let mut out = x.clone();
        self.transform_sparse_inplace(&mut out);
        out
    }

    pub fn transform_sparse_inplace(&self, x: &mut CsrMatrix) {
        for i in 0..x.shape().0 {
            self.normalize(ArrayViewMut1::from(x.row_mut(i).1));
        }
    }

    fn normalize(&self, mut row: ArrayViewMut1<'_, f64>) {
        let largest = row.iter().fold(0.0_f64, |a, v| a.max(v.abs()));
        if largest == 0. {
            return;
        }
        // Normalize in two stages so squaring extreme magnitudes stays finite.
        row /= largest;
        let norm = match self.0 {
            Norm::L1 => row.iter().map(|v| v.abs()).sum(),
            Norm::L2 => row.dot(&row).sqrt(),
            Norm::Max => return,
        };
        row /= norm;
    }
}

/// A value exactly at the threshold maps to zero.
pub struct Binarizer(pub f64);
impl Binarizer {
    pub fn transform(&self, x: &Matrix) -> Result<Matrix> {
        let mut out = x.clone();
        self.transform_inplace(&mut out)?;
        Ok(out)
    }

    pub fn transform_inplace(&self, x: &mut Matrix) -> Result<()> {
        check(x, x.ncols())?;
        self.check_threshold()?;
        x.mapv_inplace(|v| f64::from(v > self.0));
        Ok(())
    }

    /// Keep a single one for each value above the threshold. A negative
    /// threshold would turn even an absent entry into a one.
    pub fn transform_sparse(&self, x: &CsrMatrix) -> Result<CsrMatrix> {
        self.check_threshold()?;
        if self.0 < 0. {
            return Err("cannot binarize a sparse matrix with threshold < 0");
        }
        let mut offsets = Vec::with_capacity(x.shape().0 + 1);
        let mut indices = Vec::new();
        offsets.push(0);
        for i in 0..x.shape().0 {
            indices.extend(x.row(i).filter_map(|(j, v)| (v > self.0).then_some(j)));
            offsets.push(indices.len());
        }
        let values = vec![1.; indices.len()];
        CsrMatrix::new(x.shape(), offsets, indices, values)
    }

    fn check_threshold(&self) -> Result<()> {
        if !self.0.is_finite() {
            return Err("threshold must be finite");
        }
        Ok(())
    }
}

/// Linear interpolation between neighboring order statistics.
pub(crate) fn quantile(sorted: &[f64], q: f64) -> f64 {
    let rank = (sorted.len() - 1) as f64 * q;
    let t = rank.fract();
    sorted[rank.floor() as usize] * (1. - t) + sorted[rank.ceil() as usize] * t
}

/// Center a train Gram matrix or a test-by-train cross kernel in feature space.
#[derive(Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct KernelCenterer {
    column_mean: Vector,
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for KernelCenterer {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        #[derive(serde::Deserialize)]
        #[serde(rename = "KernelCenterer", deny_unknown_fields)]
        struct State {
            column_mean: Vector,
        }
        Self::from_means(State::deserialize(d)?.column_mean).map_err(serde::de::Error::custom)
    }
}

impl KernelCenterer {
    pub fn column_mean(&self) -> &Vector {
        &self.column_mean
    }
    pub fn fit(k: &Matrix) -> Result<Self> {
        check(k, k.nrows())?;
        Self::from_means(k.mean_axis(Axis(0)).unwrap())
    }
    fn from_means(column_mean: Vector) -> Result<Self> {
        if column_mean.mean().is_none_or(|mean| !mean.is_finite()) {
            return Err("expected finite kernel means");
        }
        Ok(Self { column_mean })
    }
    pub fn transform(&self, k: &Matrix) -> Result<Matrix> {
        let mut centered = k.clone();
        self.transform_in_place(&mut centered)?;
        Ok(centered)
    }
    pub fn transform_in_place(&self, k: &mut Matrix) -> Result<()> {
        check(k, self.column_mean.len())?;
        let mean = self.column_mean.mean().unwrap();
        for mut row in k.rows_mut() {
            let offset = row.mean().unwrap() - mean;
            row -= &self.column_mean;
            row -= offset;
        }
        Ok(())
    }
}
