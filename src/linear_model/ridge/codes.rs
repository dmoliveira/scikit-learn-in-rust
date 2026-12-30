use super::{LinearModel, Ridge, indicator};
use crate::{
    Result, Vector, binary_units::affine, linear_model::least_squares::lsqr, reduction::roundoff,
};

/// A checked, borrowed design with one active category in each field.
///
/// Codes are row-major `u16` indices local to their field. Adjacent entries
/// in `field_starts` give each field's column range; the final entry is the
/// total expanded width. Code zero is an ordinary category. Reserve a
/// level explicitly to represent missing or unknown values.
#[derive(Clone, Copy, Debug)]
pub struct IndicatorCodes<'a> {
    codes: &'a [u16],
    field_starts: &'a [usize],
}

impl<'a> IndicatorCodes<'a> {
    /// Validate complete rows and verify every code against its field.
    pub fn new(codes: &'a [u16], field_starts: &'a [usize]) -> Result<Self> {
        if field_starts.len() < 2
            || field_starts[0] != 0
            || !field_starts.is_sorted_by(|a, b| a < b)
        {
            return Err("expected strictly increasing field starts beginning at zero");
        }
        let fields = field_starts.len() - 1;
        if !codes.len().is_multiple_of(fields) {
            return Err("expected one indicator code per field in every row");
        }
        for row in codes.chunks_exact(fields) {
            if row
                .iter()
                .zip(field_starts.windows(2))
                .any(|(&code, span)| usize::from(code) >= span[1] - span[0])
            {
                return Err("indicator code out of range for its field");
            }
        }
        Ok(Self {
            codes,
            field_starts,
        })
    }

    /// The row count and the total expanded column count.
    pub fn shape(&self) -> (usize, usize) {
        (
            self.codes.len() / self.n_fields(),
            self.field_starts[self.n_fields()],
        )
    }

    pub(super) fn n_fields(&self) -> usize {
        self.field_starts.len() - 1
    }

    pub(super) fn nnz(&self) -> usize {
        self.codes.len()
    }

    pub(super) fn row(&self, i: usize) -> impl Iterator<Item = usize> + '_ {
        let fields = self.n_fields();
        self.codes[i * fields..(i + 1) * fields]
            .iter()
            .zip(self.field_starts)
            .map(|(&code, &start)| start + usize::from(code))
    }
}

impl Ridge {
    /// Fit an unweighted, single-output Ridge model with an unpenalized
    /// intercept. `alpha` penalizes the sum of squared coefficients as in
    /// [`Self::fit`]. Use the same frozen field starts for fitting and querying.
    ///
    /// Tall and narrow designs with a sufficient penalty reuse the indicator
    /// count solver. Other designs use an implicitly centered LSQR operator.
    /// Neither solver constructs the expanded design or a CSR input.
    ///
    /// ```
    /// use sklearn_rust::{array, linear_model::{IndicatorCodes, Ridge}};
    /// let x = IndicatorCodes::new(&[0, 1, 0, 1], &[0, 2])?;
    /// let fit = Ridge::new(2.).fit_indicator_codes(&x, &array![0., 2., 0., 2.])?;
    /// let p = fit.predict_indicator_codes(&x)?;
    /// assert!((p[0] - 0.5).abs() < 1e-12 && (p[1] - 1.5).abs() < 1e-12);
    /// # Ok::<(), sklearn_rust::Error>(())
    /// ```
    pub fn fit_indicator_codes(&self, x: &IndicatorCodes<'_>, y: &Vector) -> Result<LinearModel> {
        let (n, p) = x.shape();
        if n == 0 || y.len() != n || y.iter().any(|v| !v.is_finite()) {
            return Err("expected one finite target per nonempty indicator row");
        }
        if !self.alpha.is_finite() || self.alpha < 0. {
            return Err("expected finite nonnegative alpha");
        }
        let limit = isize::MAX as usize / size_of::<f64>();
        if p > limit || n > limit - p {
            return Err("too many features for indicator Ridge");
        }
        if let Some(fit) = indicator::solve_codes(x, y, self.alpha) {
            return Ok(fit.single());
        }
        fit_lsqr(x, y, self.alpha)
    }
}

impl LinearModel {
    /// Predict using only the active category in each field, without
    /// materializing an expanded matrix. An empty view returns an empty vector.
    pub fn predict_indicator_codes(&self, x: &IndicatorCodes<'_>) -> Result<Vector> {
        let (n, p) = x.shape();
        if p != self.coef.len() {
            return Err("feature count mismatch");
        }
        let mut predictions = Vec::new();
        predictions
            .try_reserve_exact(n)
            .map_err(|_| "cannot allocate indicator predictions")?;
        for i in 0..n {
            let value = x.row(i).map(|j| self.coef[j]).sum::<f64>() + self.intercept;
            predictions.push(if value.is_finite() {
                value
            } else {
                affine(x.row(i).map(|j| (1., self.coef[j])), self.intercept)?
            });
        }
        Ok(Vector::from_vec(predictions))
    }
}

fn fit_lsqr(x: &IndicatorCodes<'_>, y: &Vector, alpha: f64) -> Result<LinearModel> {
    let (n, p) = x.shape();
    let mut counts = Vec::new();
    counts
        .try_reserve_exact(p)
        .map_err(|_| "cannot allocate indicator column counts")?;
    counts.resize(p, 0_usize);
    for i in 0..n {
        for j in x.row(i) {
            counts[j] += 1;
        }
    }
    // Constant columns have zero centered contribution in both products.
    let mean = Vector::from_iter(counts.into_iter().map(|count| {
        if count == n {
            0.
        } else {
            count as f64 / n as f64
        }
    }));
    let anchor = y[0];
    let delta = y.iter().map(|v| v - anchor).sum::<f64>() / n as f64;
    let center = anchor + delta;
    let tail = roundoff(anchor, delta, center);
    if !center.is_finite() || !tail.is_finite() {
        return Err("indicator target centering overflow");
    }
    let damp = alpha.sqrt();
    let len = if damp == 0. { n } else { n + p };
    let target = Vector::from_shape_fn(len, |i| if i < n { (y[i] - center) - tail } else { 0. });
    let active = |i| x.row(i).filter(|&j| mean[j] != 0.);
    let apply = |v: &Vector, u: &mut Vector, scale: f64| {
        let offset = mean.dot(v);
        for i in 0..n {
            let dot = active(i).map(|j| v[j]).sum::<f64>();
            u[i] = scale * u[i] + (dot - offset);
        }
        if damp != 0. {
            for j in 0..p {
                u[n + j] = scale * u[n + j] + damp * v[j];
            }
        }
    };
    let transpose = |u: &Vector, v: &mut Vector, scale: f64| {
        *v *= scale;
        let mut sum = 0.;
        for i in 0..n {
            sum += u[i];
            for j in active(i) {
                v[j] += u[i];
            }
        }
        v.scaled_add(-sum, &mean);
        if damp != 0. {
            for j in 0..p {
                v[j] += damp * u[n + j];
            }
        }
    };
    let (coef, _) = lsqr(p, target, 1e-10, 4 * p.min(len) + 8, apply, transpose)?;
    let intercept = (center - coef.dot(&mean)) + tail;
    if !intercept.is_finite() || coef.iter().any(|v| !v.is_finite()) {
        return Err("nonfinite least-squares fit");
    }
    Ok(LinearModel { coef, intercept })
}
