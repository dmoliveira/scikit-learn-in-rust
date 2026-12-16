use super::quantile;
use crate::{
    Matrix, Result, Vector, check,
    csr::{CsrMatrix, Features},
};

#[cfg(feature = "serde")]
mod checkpoint;

fn nonzero(span: f64) -> f64 {
    if span < 10. * f64::EPSILON { 1. } else { span }
}

/// Column extrema map training values to [0, 1]. Test values are not clipped.
#[derive(Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct MinMaxScaler {
    min: Vector,
    max: Vector,
    #[cfg_attr(feature = "serde", serde(skip))]
    scale: Vector,
}

impl MinMaxScaler {
    pub fn fit(x: &Matrix) -> Result<Self> {
        check(x, x.ncols())?;
        let mut scaler = Self {
            min: x.row(0).to_owned(),
            max: x.row(0).to_owned(),
            scale: Vector::zeros(x.ncols()),
        };
        scaler.update(x)?;
        Ok(scaler)
    }

    pub fn partial_fit(&mut self, x: &Matrix) -> Result<()> {
        check(x, self.min.len())?;
        self.update(x)
    }

    fn update(&mut self, x: &Matrix) -> Result<()> {
        let (mut lo, mut hi) = (self.min.clone(), self.max.clone());
        for row in x.rows() {
            lo.zip_mut_with(&row, |a, b| *a = a.min(*b));
            hi.zip_mut_with(&row, |a, b| *a = a.max(*b));
        }
        *self = Self::from_extrema(lo, hi)?;
        Ok(())
    }

    fn from_extrema(min: Vector, max: Vector) -> Result<Self> {
        let mut scale = &max - &min;
        if scale.iter().any(|&v| !v.is_finite() || v < 0.) {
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
#[derive(Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct MaxAbsScaler {
    max_abs: Vector,
}

impl MaxAbsScaler {
    /// Learn from finite dense or CSR rows. An absent entry counts as zero.
    pub fn fit<'a>(x: impl Into<Features<'a>>) -> Result<Self> {
        let x = x.into();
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
        scaler.partial_fit(x)?;
        Ok(scaler)
    }
    /// Dense and sparse batches can be mixed, including after a restart.
    pub fn partial_fit<'a>(&mut self, x: impl Into<Features<'a>>) -> Result<()> {
        match x.into() {
            Features::Dense(x) => {
                check(x, self.max_abs.len())?;
                for row in x.rows() {
                    self.max_abs.zip_mut_with(&row, |v, x| *v = v.max(x.abs()));
                }
            }
            Features::Sparse(x) => {
                if x.shape().1 != self.max_abs.len() {
                    return Err("feature count mismatch");
                }
                // The running maxima start at zero, so implicit zeros can't raise them.
                for (j, value) in x.entries() {
                    self.max_abs[j] = self.max_abs[j].max(value.abs());
                }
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

    /// Divide stored values only, preserving empty rows and explicit zeros.
    pub fn transform_sparse(&self, x: &CsrMatrix) -> Result<CsrMatrix> {
        self.sparse(x, false)
    }

    /// Undo scaling without allocating a dense matrix.
    pub fn inverse_transform_sparse(&self, x: &CsrMatrix) -> Result<CsrMatrix> {
        self.sparse(x, true)
    }

    fn sparse(&self, x: &CsrMatrix, inverse: bool) -> Result<CsrMatrix> {
        if x.shape().1 != self.max_abs.len() {
            return Err("feature count mismatch");
        }
        let mut out = x.clone();
        for i in 0..x.shape().0 {
            let (indices, values) = out.row_mut(i);
            for (&j, v) in indices.iter().zip(values) {
                let scale = nonzero(self.max_abs[j]);
                *v = if inverse { *v * scale } else { *v / scale };
                if !v.is_finite() {
                    return Err("max-abs scaling overflow");
                }
            }
        }
        Ok(out)
    }
}

/// Subtract the median, then divide by the empirical interquartile range.
#[derive(Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct RobustScaler {
    center: Vector,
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
            values.extend(col.iter().copied());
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
