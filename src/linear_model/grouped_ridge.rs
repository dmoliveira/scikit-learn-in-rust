use super::{LinearModel, Ridge};
use crate::binary_units::{common_unit, integer, rounded_ratio};
use crate::{Axis, Matrix, Result, Vector, supervised};
use num_bigint::BigInt;
use std::collections::BTreeMap;

/// Generalized least squares with known, independent group intercept errors.
///
/// Within a group the covariance is `residual_variance * I + shared_variance * 11ᵀ`.
/// Minimize the sum of precision-weighted squared residuals plus `alpha * ||coef||²`
/// once, with a free population intercept. At zero penalty the dense SVD returns
/// the minimum-norm slopes at its numerical rank. Supply the variances.
/// [`Self::fit`] predicts the population trend. Use [`Self::fit_conditional`]
/// for future readings of groups observed during training.
///
/// ```
/// use sklearn_rust::{array, linear_model::GroupedRidge};
/// let gls = GroupedRidge { alpha: 1., residual_variance: 1., shared_variance: 1. };
/// let model = gls.fit(&array![[0.],[1.],[2.],[3.]], &array![0.,1.,5.,6.], &[0,0,1,1])?;
/// assert!((model.predict_one(&[4.])? - 6.25).abs() < 1e-12);
/// # Ok::<(), sklearn_rust::Error>(())
/// ```
#[derive(Clone, Copy, Debug)]
pub struct GroupedRidge {
    pub alpha: f64,
    pub residual_variance: f64,
    pub shared_variance: f64,
}

impl GroupedRidge {
    /// Rows may be interleaved; group keys need not be consecutive. The working
    /// design has one deviation row per reading and one mean row per group.
    /// The returned [`LinearModel`] can predict without group membership.
    pub fn fit(&self, x: &Matrix, y: &Vector, groups: &[usize]) -> Result<LinearModel> {
        supervised(x, y)?;
        if groups.len() != y.len() {
            return Err("expected one group per reading");
        }
        if !self.residual_variance.is_finite()
            || self.residual_variance <= 0.
            || !self.shared_variance.is_finite()
            || self.shared_variance < 0.
            || !self.alpha.is_finite()
            || self.alpha < 0.
        {
            return Err(
                "expected positive residual variance and nonnegative shared variance and penalty, all finite",
            );
        }
        let mut by_group = BTreeMap::<usize, Vec<usize>>::new();
        for (i, &group) in groups.iter().enumerate() {
            by_group.entry(group).or_default().push(i);
        }
        let (n, p) = x.dim();
        let residual = self.residual_variance.sqrt();
        let shared = self.shared_variance.sqrt();
        // sqrt(m / (residual_variance + m * shared_variance)), without
        // forming a potentially overflowing product or reciprocal variance.
        let roots: Vec<_> = by_group
            .values()
            .map(|ids| (residual / (ids.len() as f64).sqrt()).hypot(shared).recip())
            .collect();
        let largest = roots.iter().copied().fold(0., f64::max);
        let weights: Vec<_> = roots.iter().map(|r| (r / largest).powi(2)).collect();
        let mass = weights.iter().sum::<f64>();
        let mut design = Matrix::zeros((n + roots.len(), p));
        let mut target = Vector::zeros(design.nrows());
        let mut centers = Vector::zeros(p);
        // Subtract an observed value *before* averaging. A half-unit offset
        // at 2^52 cannot be stored in an absolute f64 mean.
        let transform = |values: ndarray::ArrayView1<'_, f64>,
                         mut out: ndarray::ArrayViewMut1<'_, f64>| {
            let mut center = 0.;
            for (g, ids) in by_group.values().enumerate() {
                let origin = values[ids[0]];
                let mut delta = 0.;
                for (j, &i) in ids.iter().enumerate() {
                    delta += ((values[i] - origin) - delta) / (j + 1) as f64;
                }
                for &i in ids {
                    out[i] = ((values[i] - origin) - delta) / residual;
                }
                out[n + g] = (origin - values[0]) + delta;
                center += (weights[g] / mass) * out[n + g];
            }
            for (g, root) in roots.iter().enumerate() {
                out[n + g] = (out[n + g] - center) * root;
            }
            center
        };
        for (j, col) in x.columns().into_iter().enumerate() {
            centers[j] = transform(col, design.column_mut(j));
        }
        let offset = transform(y.view(), target.view_mut());
        let mut model = Ridge { alpha: self.alpha }
            .solve(&design, target.view().insert_axis(Axis(1)), None, false)?
            .single();
        model.intercept = (y[0] - x.row(0).dot(&model.coef)) + (offset - centers.dot(&model.coef));
        if !model.intercept.is_finite() || model.coef.iter().any(|v| !v.is_finite()) {
            return Err("grouped ridge solution overflow");
        }
        Ok(model)
    }

    /// Fit the same population model as [`Self::fit`], then estimate offsets
    /// from training residuals only. For `n` readings in one group, residual
    /// variance `R` and shared variance `S`, the offset is
    /// `S * sum(y - population(X)) / (R + n * S)`.
    ///
    /// Split before fitting. For a time split, include only earlier readings
    /// of each device. For a whole-device split all test keys will be unseen.
    ///
    /// ```
    /// use sklearn_rust::{array, linear_model::GroupedRidge};
    /// let gls = GroupedRidge { alpha: 1., residual_variance: 1., shared_variance: 1. };
    /// let fit = gls.fit_conditional(&array![[0.], [1.], [2.], [3.]],
    ///                               &array![0., 1., 5., 6.], &[19, 19, 81, 81])?;
    /// let query = array![[4.], [4.], [4.]];
    /// let (values, seen) = fit.predict_conditional(&query, &[19, 81, 22])?;
    /// assert_eq!(seen, [true, true, false]);
    /// assert!((values[0] - 5.45).abs() < 1e-12);
    /// assert!((values[1] - 7.05).abs() < 1e-12);
    /// assert_eq!(values[2], fit.predict_population(&query)?[2]);
    /// # Ok::<(), sklearn_rust::Error>(())
    /// ```
    pub fn fit_conditional(
        &self,
        x: &Matrix,
        y: &Vector,
        groups: &[usize],
    ) -> Result<ConditionalGroupedRidge> {
        let population = self.fit(x, y, groups)?;
        let fitted = population.predict(x)?;
        let unit = common_unit(y.iter().chain(&fitted).copied())
            .ok_or("nonfinite population prediction")?;
        // Subtract in integer units as well: a finite adjustment may have
        // an unrepresentable intermediate residual or sum of residuals.
        let mut totals = BTreeMap::<usize, (usize, BigInt)>::new();
        for (i, &key) in groups.iter().enumerate() {
            let (count, sum) = totals.entry(key).or_default();
            *count += 1;
            if self.shared_variance > 0. {
                *sum += integer(y[i], unit) - integer(fitted[i], unit);
            }
        }
        // The common variance unit cancels from the numerator and denominator.
        let scale = common_unit([self.residual_variance, self.shared_variance]).unwrap();
        let residual = integer(self.residual_variance, scale);
        let shared = integer(self.shared_variance, scale);
        let mut offsets = Vec::with_capacity(totals.len());
        for (key, (count, sum)) in totals {
            let offset = rounded_ratio(sum * &shared, &residual + &shared * count, unit)
                .ok_or("group offset overflow")?;
            offsets.push(GroupOffset { key, count, offset });
        }
        Ok(ConditionalGroupedRidge {
            population,
            offsets,
        })
    }
}

/// Shrunk intercept adjustment and number of training readings for one group.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GroupOffset {
    pub key: usize,
    pub count: usize,
    pub offset: f64,
}

/// Population model and one immutable adjustment per observed training group.
/// Prediction never updates the model or requires training targets.
#[derive(Clone, Debug)]
pub struct ConditionalGroupedRidge {
    population: LinearModel,
    offsets: Vec<GroupOffset>,
}

impl ConditionalGroupedRidge {
    /// The unadjusted linear model fitted on the same rows.
    pub fn population(&self) -> &LinearModel {
        &self.population
    }

    /// One entry per training group in ascending key order, including zero offsets.
    pub fn offsets(&self) -> &[GroupOffset] {
        &self.offsets
    }

    /// Predict the population trend without using group membership.
    pub fn predict_population(&self, x: &Matrix) -> Result<Vector> {
        let values = self.population.predict(x)?;
        if values.iter().any(|v| !v.is_finite()) {
            return Err("nonfinite population prediction");
        }
        Ok(values)
    }

    /// Return forecasts and a seen mask in query order. Unseen keys use the
    /// population prediction. A known key with zero offset still counts as seen.
    pub fn predict_conditional(&self, x: &Matrix, groups: &[usize]) -> Result<(Vector, Vec<bool>)> {
        if x.nrows() != groups.len() {
            return Err("expected one group per query");
        }
        let mut values = self.predict_population(x)?;
        let mut seen = Vec::with_capacity(groups.len());
        for (value, &key) in values.iter_mut().zip(groups) {
            let found = self.offsets.binary_search_by_key(&key, |g| g.key);
            seen.push(found.is_ok());
            if let Ok(i) = found
                && self.offsets[i].offset != 0.
            {
                *value += self.offsets[i].offset;
                if !value.is_finite() {
                    return Err("conditional prediction overflow");
                }
            }
        }
        Ok((values, seen))
    }
}
