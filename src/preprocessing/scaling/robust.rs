//! Linear percentiles of observed values. Missing readings reduce the
//! sample size; sparse gaps contribute a run of zeros between the signs.
use super::{CsrMatrix, Matrix, Result, Vector, check, nonzero};
use statrs::distribution::{ContinuousCDF, Normal};

/// Choose which robust statistics to learn. Bounds are percentages.
///
/// ```
/// use sklearn_rust::{array, preprocessing::RobustOptions};
/// let fit = RobustOptions {
///     with_centering: false, quantile_range: (10., 90.), ..Default::default()
/// }.fit(&array![[0.], [0.], [10.]])?;
/// assert_eq!(fit.scale()[0], 8.);
/// assert_eq!(fit.transform(&array![[4.]])?[[0, 0]], 0.5);
/// # Ok::<_, sklearn_rust::Error>(())
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(deny_unknown_fields))]
pub struct RobustOptions {
    pub with_centering: bool,
    pub with_scaling: bool,
    pub quantile_range: (f64, f64),
    /// Divide the empirical span by the same span of a standard normal.
    pub unit_variance: bool,
}

impl Default for RobustOptions {
    fn default() -> Self {
        Self {
            with_centering: true,
            with_scaling: true,
            quantile_range: (25., 75.),
            unit_variance: false,
        }
    }
}

/// Per-column medians and percentile spans, omitting NaNs. Disabled
/// operations have an identity offset or divisor, even for missing columns.
#[derive(Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct RobustScaler {
    #[cfg_attr(feature = "serde", serde(serialize_with = "super::checkpoint::write"))]
    pub(super) center: Vector,
    #[cfg_attr(feature = "serde", serde(serialize_with = "super::checkpoint::write"))]
    pub(super) scale: Vector,
    #[cfg_attr(
        feature = "serde",
        serde(skip_serializing_if = "RobustOptions::is_default")
    )]
    pub(super) options: RobustOptions,
}

impl RobustOptions {
    #[cfg(feature = "serde")]
    fn is_default(&self) -> bool {
        *self == Self::default()
    }

    pub(super) fn adjustment(&self) -> Result<f64> {
        let (lo, hi) = self.quantile_range;
        if !(0. <= lo && lo <= hi && hi <= 100.) {
            return Err("quantile_range requires 0 <= low <= high <= 100");
        }
        if !self.with_scaling || !self.unit_variance {
            return Ok(1.);
        }
        let normal = Normal::standard();
        let span = normal.inverse_cdf(hi / 100.) - normal.inverse_cdf(lo / 100.);
        if !span.is_finite() || span <= 0. {
            return Err("unit_variance requires a positive finite normal quantile span");
        }
        Ok(span)
    }

    pub fn fit(&self, x: &Matrix) -> Result<RobustScaler> {
        self.fit_with_rounding(x, std::convert::identity)
    }

    /// For data widened on input, round the difference of adjacent
    /// readings in their original precision before percentile interpolation.
    pub fn fit_with_rounding(&self, x: &Matrix, round: fn(f64) -> f64) -> Result<RobustScaler> {
        check(x, x.ncols())?;
        self.columns(
            x.nrows(),
            x.ncols(),
            |j| x.column(j).into_iter().copied(),
            round,
        )
    }

    /// Fit compressed rows without expanding absent coordinates.
    pub fn fit_sparse<const MISSING: bool>(&self, x: &CsrMatrix<MISSING>) -> Result<RobustScaler> {
        if self.with_centering {
            return Err("cannot center sparse matrices; use with_centering=False");
        }
        if x.shape().1 >= isize::MAX as usize / size_of::<f64>() {
            return Err("too many columns for RobustScaler");
        }
        self.fit_sparse_columns(&x.transpose())
    }

    /// Fit CSC supplied as compressed rows of the transpose. This avoids
    /// allocating an offset for every observation in a tall, sparse input.
    pub fn fit_sparse_columns<const MISSING: bool>(
        &self,
        columns: &CsrMatrix<MISSING>,
    ) -> Result<RobustScaler> {
        self.fit_sparse_columns_with_rounding(columns, std::convert::identity)
    }

    /// Like [`Self::fit_with_rounding`] for compressed columns.
    pub fn fit_sparse_columns_with_rounding<const MISSING: bool>(
        &self,
        columns: &CsrMatrix<MISSING>,
        round: fn(f64) -> f64,
    ) -> Result<RobustScaler> {
        if self.with_centering {
            return Err("cannot center sparse matrices; use with_centering=False");
        }
        let (width, rows) = columns.shape();
        self.columns(rows, width, |j| columns.row(j).map(|(_, v)| v), round)
    }

    fn columns<I: Iterator<Item = f64>>(
        &self,
        rows: usize,
        width: usize,
        column: impl Fn(usize) -> I,
        round: fn(f64) -> f64,
    ) -> Result<RobustScaler> {
        let adjust = self.adjustment()?;
        let (lo, hi) = self.quantile_range;
        let mut center = Vector::zeros(width);
        let mut scale = Vector::ones(width);
        let mut values = Vec::new();
        if self.with_centering || self.with_scaling {
            for j in 0..width {
                values.clear();
                let mut count = rows;
                for v in column(j) {
                    if v.is_nan() {
                        count -= 1;
                    } else {
                        values.push(v);
                    }
                }
                let mut sample = Sample::new(&mut values, count);
                if self.with_centering {
                    center[j] = sample.median();
                }
                if self.with_scaling {
                    let span = sample.percentile(hi, round) - sample.percentile(lo, round);
                    scale[j] = nonzero(span) / adjust;
                    if count != 0 && (!scale[j].is_finite() || scale[j] <= 0.) {
                        return Err("unrepresentable robust scale");
                    }
                }
            }
        }
        Ok(RobustScaler {
            center,
            scale,
            options: *self,
        })
    }
}

struct Sample<'a> {
    values: &'a mut [f64],
    negative: usize,
    zeros: usize,
    ordered: bool,
    // At most two ranks each for the median and both percentiles.
    pivots: [usize; 6],
    used: usize,
}

impl<'a> Sample<'a> {
    fn new(values: &'a mut [f64], count: usize) -> Self {
        let zeros = count - values.len();
        let negative = if zeros == 0 {
            0
        } else {
            values.iter().filter(|&&v| v < 0.).count()
        };
        let mut ordered = values.is_sorted_by(|a, b| a.total_cmp(b).is_le());
        if !ordered && values.is_sorted_by(|a, b| a.total_cmp(b).is_ge()) {
            values.reverse();
            ordered = true;
        }
        Self {
            values,
            negative,
            zeros,
            ordered,
            pivots: [0; 6],
            used: 0,
        }
    }

    // Select only ranks touched by the requested percentiles. In the
    // virtual zero run even a billion equal observations cost one branch.
    fn at(&mut self, rank: usize) -> f64 {
        let index = if rank < self.negative {
            rank
        } else if rank < self.negative + self.zeros {
            return 0.;
        } else {
            rank - self.zeros
        };
        if self.ordered {
            return self.values[index];
        }
        // A selected reading is already at its final rank. Searching only
        // between the nearest fixed ranks preserves every previous partition.
        let (mut start, mut end) = (0, self.values.len());
        for &pivot in &self.pivots[..self.used] {
            match index.cmp(&pivot) {
                std::cmp::Ordering::Equal => return self.values[pivot],
                std::cmp::Ordering::Less => end = end.min(pivot),
                std::cmp::Ordering::Greater => start = start.max(pivot + 1),
            }
        }
        self.values[start..end].select_nth_unstable_by(index - start, f64::total_cmp);
        self.pivots[self.used] = index;
        self.used += 1;
        self.values[index]
    }

    fn median(&mut self) -> f64 {
        let count = self.values.len() + self.zeros;
        if count == 0 {
            return f64::NAN;
        }
        let middle = self.at(count / 2);
        if count.is_multiple_of(2) {
            middle.midpoint(self.at(count / 2 - 1))
        } else {
            middle
        }
    }

    fn percentile(&mut self, percent: f64, round: fn(f64) -> f64) -> f64 {
        let count = self.values.len() + self.zeros;
        if count == 0 {
            return f64::NAN;
        }
        let rank = (count - 1) as f64 * (percent / 100.);
        let i = (rank as usize).min(count - 1);
        let a = self.at(i);
        let t = rank.fract();
        if t == 0. || i == count - 1 {
            return a;
        }
        let b = self.at(i + 1);
        // Interpolate from the nearer endpoint, as in NumPy. Avoid
        // overflowing the difference of finite, opposite-sign readings.
        let delta = round(b - a);
        if !delta.is_finite() {
            a * (1. - t) + b * t
        } else if t < 0.5 {
            a + delta * t
        } else {
            b - delta * (1. - t)
        }
    }
}

impl RobustScaler {
    /// Center by the median and scale by the interquartile range.
    pub fn fit(x: &Matrix) -> Result<Self> {
        RobustOptions::default().fit(x)
    }

    pub fn center(&self) -> &Vector {
        &self.center
    }

    pub fn scale(&self) -> &Vector {
        &self.scale
    }

    // One traversal, still two roundings. Keep the broadcast operations
    // for a single feature or views without contiguous rows.
    fn packed(&self, x: &Matrix, op: impl Fn(f64, f64, f64) -> f64) -> Option<Matrix> {
        let width = x.ncols();
        if width == 1 {
            return None;
        }
        let rows = x.as_slice()?.chunks_exact(width);
        let center = self.center.as_slice()?;
        let scale = self.scale.as_slice()?;
        let mut out = Matrix::zeros(x.dim());
        for (src, dst) in rows.zip(out.as_slice_mut()?.chunks_exact_mut(width)) {
            for (((d, &v), &c), &s) in dst.iter_mut().zip(src).zip(center).zip(scale) {
                *d = op(v, c, s);
            }
        }
        Some(out)
    }

    pub fn transform(&self, x: &Matrix) -> Result<Matrix> {
        check(x, self.center.len())?;
        // The first enabled operation creates the output. A separate clone
        // would read and write the whole input once more.
        Ok(
            match (self.options.with_centering, self.options.with_scaling) {
                (true, true) => self
                    .packed(x, |v, c, s| (v - c) / s)
                    .unwrap_or_else(|| (x - &self.center) / &self.scale),
                (true, false) => x - &self.center,
                (false, true) => x / &self.scale,
                (false, false) => x.clone(),
            },
        )
    }

    pub fn inverse_transform(&self, x: &Matrix) -> Result<Matrix> {
        check(x, self.center.len())?;
        Ok(
            match (self.options.with_centering, self.options.with_scaling) {
                (true, true) => self
                    .packed(x, |v, c, s| v * s + c)
                    .unwrap_or_else(|| (x * &self.scale) + &self.center),
                (true, false) => x + &self.center,
                (false, true) => x * &self.scale,
                (false, false) => x.clone(),
            },
        )
    }

    /// Sparse queries only scale stored values, even after a dense fit.
    pub fn transform_sparse<const MISSING: bool>(
        &self,
        x: &CsrMatrix<MISSING>,
    ) -> Result<CsrMatrix<MISSING>> {
        self.compressed(x, false, false)
    }

    pub fn inverse_transform_sparse<const MISSING: bool>(
        &self,
        x: &CsrMatrix<MISSING>,
    ) -> Result<CsrMatrix<MISSING>> {
        self.compressed(x, false, true)
    }

    /// Apply or undo scaling directly on CSC, supplied as CSR of the transpose.
    pub fn scale_sparse_columns<const MISSING: bool>(
        &self,
        columns: &CsrMatrix<MISSING>,
        inverse: bool,
    ) -> Result<CsrMatrix<MISSING>> {
        self.compressed(columns, true, inverse)
    }

    fn compressed<const MISSING: bool>(
        &self,
        x: &CsrMatrix<MISSING>,
        columns: bool,
        inverse: bool,
    ) -> Result<CsrMatrix<MISSING>> {
        if self.scale.len() != if columns { x.shape().0 } else { x.shape().1 } {
            return Err("feature count mismatch");
        }
        let mut out = x.clone();
        if self.options.with_scaling {
            for i in 0..x.shape().0 {
                let (indices, data) = out.row_mut(i);
                for (&j, v) in indices.iter().zip(data) {
                    let s = self.scale[if columns { i } else { j }];
                    *v *= if inverse { s } else { s.recip() };
                    if !MISSING && v.is_nan() {
                        return Err("undefined scale requires missing-aware CSR output");
                    }
                    if v.is_infinite() {
                        return Err("robust scaling overflow");
                    }
                }
            }
        }
        Ok(out)
    }
}
