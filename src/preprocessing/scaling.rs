use super::quantile;
use crate::{
    Matrix, Result, Vector, array_all, check_shape,
    csr::{CsrMatrix, Features},
};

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

/// Column extrema map training values to [0, 1]. Test values are not clipped.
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
}

impl MinMaxScaler {
    pub fn fit(x: &Matrix) -> Result<Self> {
        let (lo, hi) = Self::extrema(x, x.ncols())?;
        Self::from_extrema(lo, hi)
    }

    pub fn partial_fit(&mut self, x: &Matrix) -> Result<()> {
        let (mut lo, mut hi) = Self::extrema(x, self.min.len())?;
        merge(&self.min, &mut lo, f64::min);
        merge(&self.max, &mut hi, f64::max);
        *self = Self::from_extrema(lo, hi)?;
        Ok(())
    }

    fn extrema(x: &Matrix, width: usize) -> Result<(Vector, Vector)> {
        check(x, width)?;
        let mut lo = x.row(0).to_owned();
        let mut hi = lo.clone();
        for row in x.rows().into_iter().skip(1) {
            lo.zip_mut_with(&row, |a, b| *a = a.min(*b));
            hi.zip_mut_with(&row, |a, b| *a = a.max(*b));
        }
        Ok((lo, hi))
    }

    fn from_extrema(min: Vector, max: Vector) -> Result<Self> {
        let mut scale = &max - &min;
        if min
            .iter()
            .zip(&max)
            .any(|(lo, hi)| lo.is_infinite() || hi.is_infinite() || lo.is_nan() != hi.is_nan())
            || scale.iter().any(|&v| v.is_infinite() || v < 0.)
        {
            return Err("feature range overflow");
        }
        scale.mapv_inplace(|v| 1. / nonzero(v));
        Ok(Self { min, max, scale })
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
    pub fn transform(&self, x: &Matrix) -> Result<Matrix> {
        check(x, self.min.len())?;
        Ok((x - &self.min) * &self.scale)
    }
    pub fn inverse_transform(&self, x: &Matrix) -> Result<Matrix> {
        check(x, self.min.len())?;
        Ok((x / &self.scale) + &self.min)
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
        check(x, self.max_abs.len())?;
        Ok(x / &self.scale())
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
        self.sparse(x, false)
    }

    /// Undo scaling without allocating a dense matrix.
    pub fn inverse_transform_sparse<const ALLOW_NAN: bool>(
        &self,
        x: &CsrMatrix<ALLOW_NAN>,
    ) -> Result<CsrMatrix<ALLOW_NAN>> {
        self.sparse(x, true)
    }

    fn sparse<const ALLOW_NAN: bool>(
        &self,
        x: &CsrMatrix<ALLOW_NAN>,
        inverse: bool,
    ) -> Result<CsrMatrix<ALLOW_NAN>> {
        if x.shape().1 != self.max_abs.len() {
            return Err("feature count mismatch");
        }
        let mut out = x.clone();
        for i in 0..x.shape().0 {
            let (indices, values) = out.row_mut(i);
            for (&j, v) in indices.iter().zip(values) {
                let scale = nonzero(self.max_abs[j]);
                *v = if inverse { *v * scale } else { *v / scale };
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
