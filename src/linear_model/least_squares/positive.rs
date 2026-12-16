//! Lawson–Hanson nonnegative least squares on the weighted, centered design.
//! Reuse the incremental QR from pursuit and LARS, including column deletion.
use super::{LinearRegression, MultiLinearModel, RegressionData, weighted_delta};
use crate::{
    Matrix, Result, Vector,
    linear_model::active::{Active, Design},
};
use ndarray::ArrayView2;

impl LinearRegression {
    /// Least squares with nonnegative slopes and an optional **unconstrained**
    /// intercept. Each response has its own active columns. Only dense input
    /// is supported; the returned model can predict on dense or sparse rows.
    pub fn solve_positive(
        &self,
        x: &Matrix,
        y: ArrayView2<'_, f64>,
        weights: Option<&Vector>,
        fit_intercept: bool,
    ) -> Result<MultiLinearModel> {
        let data = RegressionData::new(x.into(), y, weights)?;
        let (n, p) = x.dim();
        let mut center = data.center(&(0..n).collect::<Vec<_>>(), fit_intercept)?;
        let root = &mut center.root;
        let contributors = root.iter().filter(|&&v| v > 0.).count();
        let rank = p.min(contributors - usize::from(fit_intercept));
        let mut a = Matrix::from_shape_fn((n, p), |(i, j)| {
            weighted_delta(root[i], x[[i, j]], center.mx[j])
        });
        // Keep the QR norms and correlations in range, even when different
        // features have very different units. Constant columns stay zero.
        let mut units = Vector::ones(p);
        for (j, mut column) in a.columns_mut().into_iter().enumerate() {
            units[j] = normalize(column.view_mut())?;
        }
        // These rows add a constant to the loss. Including their targets
        // in the normalization can round every informative target to zero.
        for (weight, row) in root.iter_mut().zip(a.rows()) {
            if row.iter().all(|&v| v == 0.) {
                *weight = 0.;
            }
        }
        let mut coef = Matrix::zeros((y.ncols(), p));
        for (k, mut slopes) in coef.rows_mut().into_iter().enumerate() {
            let mut b =
                Vector::from_shape_fn(n, |i| weighted_delta(root[i], y[[i, k]], center.my[k]));
            let target_unit = normalize(b.view_mut())?;
            let design = Design::new((&a).into(), &b, false, 0..0)?;
            let (columns, values) = solve(&design, &units, rank)?;
            for (j, value) in columns.into_iter().zip(values) {
                let scale = target_unit / units[j];
                slopes[j] = if scale.is_normal() {
                    value * scale
                } else {
                    (value * target_unit) / units[j]
                };
            }
        }
        MultiLinearModel::from_centered(coef, &center.mx, center.my)
    }
}

fn normalize(mut values: ndarray::ArrayViewMut1<'_, f64>) -> Result<f64> {
    let largest = values.iter().map(|v| v.abs()).fold(0., f64::max);
    if !largest.is_finite() {
        return Err("weighted centering overflow");
    }
    if largest == 0. {
        return Ok(1.);
    }
    values /= largest;
    Ok(largest)
}

fn solve(data: &Design<'_>, units: &Vector, rank: usize) -> Result<(Vec<usize>, Vec<f64>)> {
    let mut basis = Active::default();
    let mut values = Vec::new();
    let mut residual = data.y.clone();
    let mut correlations = Vector::zeros(units.len());
    let mut budget = 3 * units.len();
    while basis.ids.len() < rank {
        data.correlations(&residual, &mut correlations)?;
        for &j in &basis.ids {
            correlations[j] = 0.;
        }
        // At a solution no excluded column has a positive residual
        // correlation. Rank candidates in the original feature units.
        loop {
            let mut best = None;
            let mut peak = 0.;
            for (j, &c) in correlations.iter().enumerate() {
                let score = (c / data.n as f64) * units[j];
                // A positive correlation can underflow only when converted
                // back to the original units. It is still an eligible step.
                if c > 0. && (best.is_none() || score > peak) {
                    best = Some(j);
                    peak = score;
                }
            }
            let Some(j) = best else {
                return Ok((basis.ids, values));
            };
            correlations[j] = 0.;
            if basis.push(data, j)? {
                // The new diagonal of R is positive. Check the projected
                // response too, as a near-zero correlation can round upward.
                if basis.q.last().unwrap().dot(&data.y) > 0. {
                    break;
                }
                basis.remove(values.len());
            }
        }
        values.push(0.);
        loop {
            if budget == 0 {
                return Err("nonnegative least squares did not converge");
            }
            budget -= 1;
            let projected = basis.q.iter().map(|q| q.dot(&data.y)).collect();
            let trial = basis.backsolve(projected);
            // Walk only as far as the first zero coefficient. Refit the
            // remaining columns instead of clipping the unconstrained fit.
            let hit = values
                .iter()
                .zip(&trial)
                .enumerate()
                .filter(|(_, (_, z))| **z <= 0.)
                .map(|(i, (&v, &z))| (i, v / (v - z)))
                .min_by(|a, b| a.1.total_cmp(&b.1));
            let Some((drop, step)) = hit else {
                values = trial;
                break;
            };
            for (v, z) in values.iter_mut().zip(trial) {
                *v += step * (z - *v);
            }
            for i in (0..values.len()).rev() {
                if i == drop || values[i] <= 0. {
                    basis.remove(i);
                    values.remove(i);
                }
            }
        }
        residual.assign(&data.y);
        for q in &basis.q {
            residual.scaled_add(-q.dot(&data.y), q);
        }
    }
    Ok((basis.ids, values))
}
