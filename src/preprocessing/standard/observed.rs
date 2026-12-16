//! Column-local counts for missing readings. Keep the finite, single-count
//! scaler used by online models separate: it can still reject a whole row.
use super::StandardScaler;
use crate::{
    Matrix, Result, Vector, check_shape,
    csr::CsrMatrix,
    preprocessing::{correct_scatter, standard_divisor},
};
use ndarray::Zip;

/// Population moments with one observation count per feature.
///
/// A stored NaN does not count. An absent sparse entry is a measured zero.
/// Sparse transformations never subtract the mean, since that would turn
/// implicit zeros into nonzero entries. Dense and sparse batches may be mixed.
///
/// ```
/// use sklearn_rust::{array, csr::CsrMatrix, preprocessing::ObservedStandardScaler};
/// let readings = CsrMatrix::with_missing((3, 1), vec![0, 0, 1, 2],
///     vec![0, 0], vec![f64::NAN, 4.])?;
/// let fit = ObservedStandardScaler::fit_sparse(&readings)?;
/// assert_eq!(fit.counts(), &[2]);
/// assert_eq!(fit.mean(), &array![2.]);
/// assert_eq!(fit.variance(), array![4.]);
/// let scaled = fit.transform_sparse(&readings)?;
/// assert_eq!(scaled.nnz(), 2);
/// assert_eq!(scaled.row(2).next(), Some((0, 2.)));
/// # Ok::<(), sklearn_rust::Error>(())
/// ```
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct ObservedStandardScaler {
    counts: Vec<usize>,
    #[cfg_attr(feature = "serde", serde(serialize_with = "crate::nullable::write"))]
    mean: Vector,
    #[cfg_attr(feature = "serde", serde(serialize_with = "crate::nullable::write"))]
    m2: Vector,
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for ObservedStandardScaler {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        #[derive(serde::Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Snapshot {
            counts: Vec<usize>,
            #[serde(deserialize_with = "crate::nullable::vector")]
            mean: Vector,
            #[serde(deserialize_with = "crate::nullable::vector")]
            m2: Vector,
        }
        let Snapshot { counts, mean, m2 } = Snapshot::deserialize(d)?;
        if counts.is_empty()
            || counts.len() != mean.len()
            || counts.len() != m2.len()
            || counts
                .iter()
                .enumerate()
                .any(|(j, &n)| m2[j] < 0. || (n == 0 && !(mean[j].is_nan() && m2[j].is_nan())))
        {
            return Err(serde::de::Error::custom("invalid observed feature moments"));
        }
        Ok(Self { counts, mean, m2 })
    }
}

impl From<StandardScaler> for ObservedStandardScaler {
    fn from(value: StandardScaler) -> Self {
        Self {
            counts: vec![value.count; value.mean.len()],
            mean: value.mean,
            m2: value.m2,
        }
    }
}

impl ObservedStandardScaler {
    /// Fit a dense batch, skipping missing readings independently per column.
    pub fn fit(x: &Matrix) -> Result<Self> {
        check_shape(x, x.ncols())?;
        Self::batch(x.dim(), || x.indexed_iter().map(|((_, j), &v)| (j, v)))
    }

    /// Fit CSR in two visits to each stored entry and O(width) workspace.
    pub fn fit_sparse<const MISSING: bool>(x: &CsrMatrix<MISSING>) -> Result<Self> {
        Self::batch(x.shape(), || x.entries())
    }

    fn batch<I: Iterator<Item = (usize, f64)>>(
        (rows, width): (usize, usize),
        entries: impl Fn() -> I,
    ) -> Result<Self> {
        let mut counts = Vec::new();
        counts
            .try_reserve_exact(width)
            .map_err(|_| "too many columns for StandardScaler")?;
        counts.resize(width, rows);
        let mut implicit = vec![rows; width];
        let mut mean = Vector::zeros(width);
        for (j, v) in entries() {
            implicit[j] -= 1;
            if v.is_nan() {
                counts[j] -= 1;
            } else if v.is_infinite() {
                return Err("X must not contain infinity");
            } else {
                mean[j] += v;
            }
        }
        for (value, &n) in mean.iter_mut().zip(&counts) {
            if n == 0 {
                *value = f64::NAN;
                continue;
            }
            *value /= n as f64;
            if !value.is_finite() {
                return Err("feature moments overflow");
            }
        }
        let mut m2 = Vector::zeros(width);
        let mut residual = Vector::zeros(width);
        for (j, v) in entries() {
            if !v.is_nan() {
                let d = v - mean[j];
                m2[j] += d * d;
                residual[j] += d;
            }
        }
        for j in 0..width {
            // An absent zero contributes -mean to the centered sum. Avoid
            // squaring an extreme mean in a completely stored column.
            if implicit[j] > 0 {
                residual[j] -= implicit[j] as f64 * mean[j];
                m2[j] += implicit[j] as f64 * mean[j].powi(2);
            }
            if counts[j] == 0 {
                m2[j] = f64::NAN;
            } else {
                m2[j] = correct_scatter(m2[j], residual[j], counts[j] as f64);
                if !m2[j].is_finite() {
                    return Err("feature moments overflow");
                }
            }
        }
        Ok(Self { counts, mean, m2 })
    }

    /// Add a dense batch. As in scikit-learn 1.10, a wholly missing
    /// column in this batch leaves its prior mean but makes variance NaN.
    pub fn partial_fit(&mut self, x: &Matrix) -> Result<()> {
        check_shape(x, self.counts.len())?;
        self.combine(Self::fit(x)?, false)
    }

    /// The sparse reference skips an empty column update. When the entire
    /// history had no observations, the next sparse batch starts afresh.
    pub fn partial_fit_sparse<const MISSING: bool>(
        &mut self,
        x: &CsrMatrix<MISSING>,
    ) -> Result<()> {
        if x.shape().1 != self.counts.len() {
            return Err("feature count mismatch");
        }
        self.combine(Self::fit_sparse(x)?, true)
    }

    fn combine(&mut self, mut batch: Self, sparse: bool) -> Result<()> {
        if sparse && self.counts.iter().all(|&n| n == 0) {
            *self = batch;
            return Ok(());
        }
        // Write into the batch. If any feature overflows the old fit survives.
        for j in 0..self.counts.len() {
            let (a, b) = (self.counts[j], batch.counts[j]);
            let n = a.checked_add(b).ok_or("sample count overflow")?;
            batch.counts[j] = n;
            if b == 0 {
                batch.mean[j] = self.mean[j];
                if sparse {
                    batch.m2[j] = self.m2[j];
                }
                continue;
            }
            // The dense update replaces a zero-count scatter, but the old
            // undefined mean still enters its running sum. The CSR update
            // uses the old scatter too, unless every old count was zero.
            if a == 0 {
                batch.mean[j] = f64::NAN;
                if sparse {
                    batch.m2[j] = f64::NAN;
                }
                continue;
            }
            let delta = batch.mean[j] - self.mean[j];
            let fraction = b as f64 / n as f64;
            batch.mean[j] = self.mean[j] + fraction * delta;
            batch.m2[j] = self.m2[j] + batch.m2[j] + (a as f64 * fraction) * delta.powi(2);
            if batch.mean[j].is_infinite() || batch.m2[j].is_infinite() {
                return Err("feature moments overflow");
            }
        }
        *self = batch;
        Ok(())
    }

    pub fn counts(&self) -> &[usize] {
        &self.counts
    }

    pub fn mean(&self) -> &Vector {
        &self.mean
    }

    pub fn variance(&self) -> Vector {
        Vector::from_shape_fn(self.counts.len(), |j| self.m2[j] / self.counts[j] as f64)
    }

    pub fn scale(&self) -> Vector {
        Vector::from_shape_fn(self.counts.len(), |j| {
            standard_divisor(self.mean[j], self.m2[j], self.counts[j] as f64)
        })
    }

    /// Optionally center, then scale a dense query. Preserve missing readings.
    pub fn transform_with(&self, x: &Matrix, with_mean: bool, with_std: bool) -> Result<Matrix> {
        self.dense(x, with_mean, with_std, false)
    }

    /// Undo the selected operations in reverse order, using this same fit.
    pub fn inverse_transform_with(
        &self,
        x: &Matrix,
        with_mean: bool,
        with_std: bool,
    ) -> Result<Matrix> {
        self.dense(x, with_mean, with_std, true)
    }

    fn dense(&self, x: &Matrix, center: bool, scale: bool, inverse: bool) -> Result<Matrix> {
        check_shape(x, self.counts.len())?;
        let factors = self.scale();
        let mut out = x.clone();
        for mut row in out.rows_mut() {
            Zip::from(&mut row)
                .and(&self.mean)
                .and(&factors)
                .for_each(|v, &m, &s| {
                    let m = if center { m } else { 0. };
                    let s = if scale { s } else { 1. };
                    *v = if inverse { *v * s + m } else { (*v - m) / s };
                });
        }
        if x.iter().chain(&out).any(|v| v.is_infinite()) {
            return Err("infinite input or standardization overflow");
        }
        Ok(out)
    }

    /// Divide stored values by their fitted scales without centering.
    pub fn transform_sparse<const MISSING: bool>(
        &self,
        x: &CsrMatrix<MISSING>,
    ) -> Result<CsrMatrix<MISSING>> {
        self.sparse(x, false)
    }

    /// Restore the units of stored values. Absent entries remain zero.
    pub fn inverse_transform_sparse<const MISSING: bool>(
        &self,
        x: &CsrMatrix<MISSING>,
    ) -> Result<CsrMatrix<MISSING>> {
        self.sparse(x, true)
    }

    fn sparse<const MISSING: bool>(
        &self,
        x: &CsrMatrix<MISSING>,
        inverse: bool,
    ) -> Result<CsrMatrix<MISSING>> {
        if x.shape().1 != self.counts.len() {
            return Err("feature count mismatch");
        }
        let mut scale = self.scale();
        if !inverse {
            scale.mapv_inplace(f64::recip);
        }
        let mut out = x.clone();
        for i in 0..x.shape().0 {
            let (indices, values) = out.row_mut(i);
            for (&j, v) in indices.iter().zip(values) {
                *v *= scale[j];
                if v.is_infinite() || (!MISSING && v.is_nan()) {
                    return Err("nonfinite result in sparse standardization");
                }
            }
        }
        Ok(out)
    }
}
