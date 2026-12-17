use super::quantile;
use crate::{
    Matrix, Result, Vector, array_all, check_shape,
    csr::{CsrMatrix, Features},
};
use ndarray::{ShapeBuilder, Zip};

#[cfg(feature = "serde")]
mod checkpoint;

fn nonzero(span: f64) -> f64 {
    if span < 10. * f64::EPSILON { 1. } else { span }
}

fn check(x: &Matrix, width: usize) -> Result<()> {
    check_shape(x, width)?;
    if !array_all(x.view(), |v| !v.is_infinite()) {
        return Err("expected finite values or NaNs");
    }
    Ok(())
}

// Within one batch, f64::min/max skip NaNs. Between batches scikit-learn
// uses minimum/maximum, which propagate an undefined batch statistic.
fn merge(previous: &Vector, batch: &mut Vector, reduce: fn(f64, f64) -> f64) {
    batch.zip_mut_with(previous, |b, &p| {
        if p.is_nan() {
            *b = f64::NAN;
        } else if !b.is_nan() {
            *b = reduce(p, *b);
        }
    });
}

fn range_width((low, high): (f64, f64)) -> Result<f64> {
    let span = high - low;
    if span.is_finite() && span > 0. {
        Ok(span)
    } else {
        Err("feature_range must have finite, increasing bounds and finite width")
    }
}

/// Map column extrema to `[0, 1]` or a chosen feature range.
/// By default extrapolate held-out values. [`Self::transform_with`] can
/// clip them at prediction time without changing the learned affine map.
/// Skip NaNs within a batch. An all-missing batch leaves that column's
/// extrema undefined, including after subsequent incremental updates.
#[derive(Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct MinMaxScaler {
    #[cfg_attr(feature = "serde", serde(serialize_with = "checkpoint::write"))]
    min: Vector,
    #[cfg_attr(feature = "serde", serde(serialize_with = "checkpoint::write"))]
    max: Vector,
    #[cfg_attr(feature = "serde", serde(skip))]
    scale: Vector,
    #[cfg_attr(feature = "serde", serde(skip))]
    offset: Vector,
    #[cfg_attr(
        feature = "serde",
        serde(skip_serializing_if = "checkpoint::unit_range")
    )]
    feature_range: (f64, f64),
}

impl MinMaxScaler {
    pub fn fit(x: &Matrix) -> Result<Self> {
        Self::fit_with_range(x, (0., 1.))
    }

    /// A constant column uses a unit divisor and maps to the lower endpoint.
    pub fn fit_with_range(x: &Matrix, feature_range: (f64, f64)) -> Result<Self> {
        let (lo, hi) = Self::extrema(x, x.ncols())?;
        Self::from_extrema(lo, hi, feature_range)
    }

    pub fn partial_fit(&mut self, x: &Matrix) -> Result<()> {
        self.partial_fit_with_range(x, self.feature_range)
    }

    /// Combine raw extrema before fitting the new map. Earlier batches
    /// contribute their original readings even if the output range changes.
    pub fn partial_fit_with_range(&mut self, x: &Matrix, feature_range: (f64, f64)) -> Result<()> {
        let (mut lo, mut hi) = Self::extrema(x, self.min.len())?;
        merge(&self.min, &mut lo, f64::min);
        merge(&self.max, &mut hi, f64::max);
        *self = Self::from_extrema(lo, hi, feature_range)?;
        Ok(())
    }

    fn extrema(x: &Matrix, width: usize) -> Result<(Vector, Vector)> {
        check(x, width)?;
        // For a packed column, walk the observations consecutively. Crossing
        // a tall matrix by rows instead jumps an entire column per reading.
        if x.strides()[0] == 1 && x.nrows() > 1 {
            let mut lo = Vector::zeros(width);
            let mut hi = Vector::zeros(width);
            for (j, col) in x.columns().into_iter().enumerate() {
                (lo[j], hi[j]) = col.fold((f64::NAN, f64::NAN), |(a, b), &v| (a.min(v), b.max(v)));
            }
            return Ok((lo, hi));
        }
        let mut lo = x.row(0).to_owned();
        let mut hi = lo.clone();
        for row in x.rows().into_iter().skip(1) {
            lo.zip_mut_with(&row, |a, b| *a = a.min(*b));
            hi.zip_mut_with(&row, |a, b| *a = a.max(*b));
        }
        Ok((lo, hi))
    }

    fn from_extrema(min: Vector, max: Vector, feature_range: (f64, f64)) -> Result<Self> {
        let width = range_width(feature_range)?;
        let mut scale = &max - &min;
        if min
            .iter()
            .zip(&max)
            .any(|(lo, hi)| lo.is_infinite() || hi.is_infinite() || lo.is_nan() != hi.is_nan())
            || scale.iter().any(|&v| v.is_infinite() || v < 0.)
        {
            return Err("feature range overflow");
        }
        scale.mapv_inplace(|v| width / nonzero(v));
        let offset = Zip::from(&min)
            .and(&scale)
            .map_collect(|&lo, &s| feature_range.0 - lo * s);
        if scale.iter().any(|s| *s == 0. || s.is_infinite())
            || offset.iter().any(|v| v.is_infinite())
        {
            return Err("unrepresentable feature scale or offset");
        }
        Ok(Self {
            min,
            max,
            scale,
            offset,
            feature_range,
        })
    }

    pub fn data_min(&self) -> &Vector {
        &self.min
    }
    pub fn data_max(&self) -> &Vector {
        &self.max
    }
    pub fn scale(&self) -> &Vector {
        &self.scale
    }
    /// Translation added *after* multiplication, called `min_` in Python.
    pub fn offset(&self) -> &Vector {
        &self.offset
    }
    pub fn feature_range(&self) -> (f64, f64) {
        self.feature_range
    }
    pub fn transform(&self, x: &Matrix) -> Result<Matrix> {
        self.transform_with(x, None)
    }

    /// Pass `Some(self.feature_range())` to saturate values at the fitted
    /// endpoints. The inverse cannot distinguish two saturated values.
    pub fn transform_with(&self, x: &Matrix, clip_to: Option<(f64, f64)>) -> Result<Matrix> {
        // Match the two roundings of X *= scale_; X += min_. Subtracting
        // the training minimum first can differ at large common offsets.
        if let Some((lo, hi)) = clip_to {
            range_width((lo, hi))?;
            // On packed rows, give the multiply, add and clamp contiguous
            // slices instead of two broadcast views. Keep the column walk
            // and general strided map below for other layouts.
            if x.ncols() > 1
                && let (Some(values), Some(scale), Some(offset)) =
                    (x.as_slice(), self.scale.as_slice(), self.offset.as_slice())
            {
                check(x, scale.len())?;
                let mut out = Matrix::zeros(x.dim());
                let rows = values.chunks_exact(x.ncols());
                let dest = out.as_slice_mut().unwrap().chunks_exact_mut(x.ncols());
                for (src, dst) in rows.zip(dest) {
                    for (((d, &v), &s), &b) in dst.iter_mut().zip(src).zip(scale).zip(offset) {
                        *d = (v * s + b).clamp(lo, hi);
                    }
                }
                return Ok(out);
            }
            self.map(x, |v, s, b| (v * s + b).clamp(lo, hi))
        } else {
            self.map(x, |v, s, b| v * s + b)
        }
    }

    pub fn inverse_transform(&self, x: &Matrix) -> Result<Matrix> {
        self.map(x, |v, s, b| (v - b) / s)
    }

    fn map(&self, x: &Matrix, op: impl Fn(f64, f64, f64) -> f64) -> Result<Matrix> {
        check(x, self.min.len())?;
        if x.strides()[0] == 1 && x.nrows() > 1 {
            let mut out = Matrix::zeros(x.dim().f());
            for (j, (col, mut dest)) in x.columns().into_iter().zip(out.columns_mut()).enumerate() {
                let (scale, offset) = (self.scale[j], self.offset[j]);
                dest.zip_mut_with(&col, |dst, &v| *dst = op(v, scale, offset));
            }
            return Ok(out);
        }
        Ok(Zip::from(x)
            .and_broadcast(&self.scale)
            .and_broadcast(&self.offset)
            .map_collect(|&v, &s, &b| op(v, s, b)))
    }
}

/// Divide by each column's maximum absolute value without shifting zero.
/// A stored NaN is missing; an absent sparse entry is an observed zero.
/// As for [`MinMaxScaler`], an all-missing batch propagates an undefined scale.
#[derive(Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct MaxAbsScaler {
    #[cfg_attr(feature = "serde", serde(serialize_with = "checkpoint::write"))]
    max_abs: Vector,
}

impl MaxAbsScaler {
    /// Learn from dense or finite CSR rows. For stored NaNs use [`Self::fit_sparse`].
    pub fn fit<'a>(x: impl Into<Features<'a>>) -> Result<Self> {
        match x.into() {
            Features::Dense(x) => Ok(Self {
                max_abs: Self::dense(x, x.ncols())?,
            }),
            Features::Sparse(x) => Self::fit_sparse(x),
        }
    }

    fn dense(x: &Matrix, width: usize) -> Result<Vector> {
        check(x, width)?;
        let mut maxima = Vector::from_elem(width, f64::NAN);
        for row in x.rows() {
            maxima.zip_mut_with(&row, |v, x| *v = v.max(x.abs()));
        }
        Ok(maxima)
    }

    /// Accept finite CSR or [`CsrMatrix::with_missing`] without densifying.
    pub fn fit_sparse<const ALLOW_NAN: bool>(x: &CsrMatrix<ALLOW_NAN>) -> Result<Self> {
        let width = x.shape().1;
        // A CSR shape can describe more columns than a dense vector can hold.
        let mut maxima = Vec::new();
        maxima
            .try_reserve_exact(width)
            .map_err(|_| "too many columns for MaxAbsScaler")?;
        maxima.resize(width, 0.);
        let mut scaler = Self {
            max_abs: Vector::from_vec(maxima),
        };
        scaler.partial_fit_sparse(x)?;
        Ok(scaler)
    }
    /// Dense and sparse batches can be mixed, including after a restart.
    pub fn partial_fit<'a>(&mut self, x: impl Into<Features<'a>>) -> Result<()> {
        match x.into() {
            Features::Dense(x) => {
                let mut batch = Self::dense(x, self.max_abs.len())?;
                merge(&self.max_abs, &mut batch, f64::max);
                self.max_abs = batch;
                Ok(())
            }
            Features::Sparse(x) => self.partial_fit_sparse(x),
        }
    }
    /// Only a stored NaN in every row makes a sparse column all missing.
    pub fn partial_fit_sparse<const ALLOW_NAN: bool>(
        &mut self,
        x: &CsrMatrix<ALLOW_NAN>,
    ) -> Result<()> {
        let (rows, width) = x.shape();
        if width != self.max_abs.len() {
            return Err("feature count mismatch");
        }
        let mut missing = Vec::new();
        for (j, value) in x.entries() {
            if ALLOW_NAN && value.is_nan() {
                if missing.is_empty() {
                    missing.resize(width, 0_usize);
                }
                missing[j] += 1;
                if missing[j] == rows {
                    self.max_abs[j] = f64::NAN;
                }
            } else if value.abs() > self.max_abs[j] {
                // A comparison with a previously undefined maximum is false.
                self.max_abs[j] = value.abs();
            }
        }
        Ok(())
    }
    pub fn max_abs(&self) -> &Vector {
        &self.max_abs
    }
    pub fn scale(&self) -> Vector {
        self.max_abs.mapv(nonzero)
    }
    pub fn transform(&self, x: &Matrix) -> Result<Matrix> {
        self.transform_with(x, false)
    }

    /// Optionally saturate the scaled values at −1 and 1.
    pub fn transform_with(&self, x: &Matrix, clip: bool) -> Result<Matrix> {
        check(x, self.max_abs.len())?;
        let scale = self.scale();
        if clip {
            Ok(Zip::from(x)
                .and_broadcast(&scale)
                .map_collect(|&v, &s| (v / s).clamp(-1., 1.)))
        } else {
            Ok(x / &scale)
        }
    }
    pub fn inverse_transform(&self, x: &Matrix) -> Result<Matrix> {
        check(x, self.max_abs.len())?;
        Ok(x * &self.scale())
    }

    /// Divide stored values only. Use [`CsrMatrix::with_missing`] if an
    /// undefined scale can turn a stored value (even zero) into NaN.
    pub fn transform_sparse<const ALLOW_NAN: bool>(
        &self,
        x: &CsrMatrix<ALLOW_NAN>,
    ) -> Result<CsrMatrix<ALLOW_NAN>> {
        self.transform_sparse_with(x, false)
    }

    /// Clip only stored values. An implicit zero is already in range.
    pub fn transform_sparse_with<const ALLOW_NAN: bool>(
        &self,
        x: &CsrMatrix<ALLOW_NAN>,
        clip: bool,
    ) -> Result<CsrMatrix<ALLOW_NAN>> {
        self.sparse(x, false, clip)
    }

    /// Undo scaling without allocating a dense matrix.
    pub fn inverse_transform_sparse<const ALLOW_NAN: bool>(
        &self,
        x: &CsrMatrix<ALLOW_NAN>,
    ) -> Result<CsrMatrix<ALLOW_NAN>> {
        self.sparse(x, true, false)
    }

    fn sparse<const ALLOW_NAN: bool>(
        &self,
        x: &CsrMatrix<ALLOW_NAN>,
        inverse: bool,
        clip: bool,
    ) -> Result<CsrMatrix<ALLOW_NAN>> {
        if x.shape().1 != self.max_abs.len() {
            return Err("feature count mismatch");
        }
        let mut out = x.clone();
        for i in 0..x.shape().0 {
            let (indices, values) = out.row_mut(i);
            for (&j, v) in indices.iter().zip(values) {
                let scale = nonzero(self.max_abs[j]);
                // The sparse reference multiplies by the rounded reciprocal.
                *v *= if inverse { scale } else { scale.recip() };
                if clip {
                    *v = v.clamp(-1., 1.);
                }
                if !ALLOW_NAN && v.is_nan() {
                    return Err("undefined scale requires missing-aware CSR output");
                }
                if v.is_infinite() {
                    return Err("max-abs scaling overflow");
                }
            }
        }
        Ok(out)
    }
}

/// Subtract the median, then divide by the empirical interquartile range.
/// Omit NaNs per column. An empty column has an undefined center and scale.
#[derive(Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct RobustScaler {
    #[cfg_attr(feature = "serde", serde(serialize_with = "checkpoint::write"))]
    center: Vector,
    #[cfg_attr(feature = "serde", serde(serialize_with = "checkpoint::write"))]
    scale: Vector,
}

impl RobustScaler {
    pub fn fit(x: &Matrix) -> Result<Self> {
        check(x, x.ncols())?;
        let mut center = Vector::zeros(x.ncols());
        let mut scale = center.clone();
        let mut values = Vec::with_capacity(x.nrows());
        for (j, col) in x.columns().into_iter().enumerate() {
            values.clear();
            values.extend(col.iter().copied().filter(|v| !v.is_nan()));
            if values.is_empty() {
                center[j] = f64::NAN;
                scale[j] = f64::NAN;
                continue;
            }
            values.sort_unstable_by(f64::total_cmp);
            center[j] = quantile(&values, 0.5);
            scale[j] = nonzero(quantile(&values, 0.75) - quantile(&values, 0.25));
            if !scale[j].is_finite() {
                return Err("interquartile range overflow");
            }
        }
        Ok(Self { center, scale })
    }
    pub fn center(&self) -> &Vector {
        &self.center
    }
    pub fn scale(&self) -> &Vector {
        &self.scale
    }
    pub fn transform(&self, x: &Matrix) -> Result<Matrix> {
        check(x, self.center.len())?;
        Ok((x - &self.center) / &self.scale)
    }
    pub fn inverse_transform(&self, x: &Matrix) -> Result<Matrix> {
        check(x, self.center.len())?;
        Ok((x * &self.scale) + &self.center)
    }
}
