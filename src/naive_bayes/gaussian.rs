//! Declared classes and batch-local smoothing for the scikit-learn API.
use super::{GaussianNB, normalize_log};
use crate::{
    Axis, Labels, Matrix, Result, Vector, argmax, check, preprocessing::StandardScaler,
    sample_weight,
};
use rayon::prelude::*;

enum Scores {
    Joint,
    Relative,
    LogPosterior,
}

/// Weighted Gaussian sufficient statistics for dense class codes `0..classes`.
/// Unlike the open-ended [`GaussianNB`] stream, this also represents classes
/// declared before their first observation, possibly with a nonzero prior.
#[derive(Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct GaussianBatch {
    count: Vector,
    mean: Matrix,
    variance: Matrix,
    priors: Option<Vector>,
    epsilon: f64,
}

impl GaussianBatch {
    /// Import an unweighted stream, filling in any classes declared by the
    /// caller but not yet observed. The old global variance adjustment is
    /// already part of the fitted likelihood for all previous rows.
    pub fn from_stream(stream: &GaussianNB, classes: usize) -> Result<Self> {
        if stream.groups.keys().any(|&c| c >= classes) {
            return Err("expected one declared class per observed label");
        }
        let epsilon = stream.smoothing().0;
        let mut count = Vector::zeros(classes);
        let mut mean = Matrix::zeros((classes, stream.n_features()));
        let mut variance = Matrix::from_elem(mean.dim(), epsilon);
        for (&c, group) in &stream.groups {
            count[c] = group.count() as f64;
            mean.row_mut(c).assign(group.mean());
            variance.row_mut(c).scaled_add(1., &group.variance());
        }
        Self {
            count,
            mean,
            variance,
            priors: None,
            epsilon,
        }
        .checked()
    }

    pub fn fit(
        x: &Matrix,
        y: &Labels,
        classes: usize,
        priors: Option<Vector>,
        var_smoothing: f64,
        weights: Option<&Vector>,
    ) -> Result<Self> {
        if y.len() != x.nrows() || y.iter().any(|&c| c >= classes) {
            return Err("expected one declared class per sample");
        }
        if !var_smoothing.is_finite() || var_smoothing < 0. {
            return Err("var_smoothing must be nonnegative and finite");
        }
        sample_weight::check(weights, x.nrows(), sample_weight::Rules::FINITE_MASS)?;
        // The scale of the smoothing term is unweighted, even for a batch
        // containing zero-weight outliers. Correct exactly constant columns
        // before summing their class likelihoods (e.g. repeated 0.1).
        let all = StandardScaler::fit_uncorrected(x)?;
        let constant: Vec<_> = x
            .columns()
            .into_iter()
            .map(|col| col.iter().all(|&v| v == col[0]))
            .collect();
        let largest = all
            .variances()
            .zip(&constant)
            .filter_map(|(v, &fixed)| (!fixed).then_some(v))
            .fold(0., f64::max);
        let epsilon = var_smoothing * largest;
        let mut count = Vector::zeros(classes);
        let mut mean = Matrix::zeros((classes, x.ncols()));
        let mut variance = Matrix::zeros(mean.dim());
        let weight = |i| weights.map_or(1., |w| w[i]);
        for (i, &c) in y.iter().enumerate() {
            count[c] += weight(i);
            mean.row_mut(c).scaled_add(weight(i), &x.row(i));
        }
        for (c, mut row) in mean.rows_mut().into_iter().enumerate() {
            if count[c] > 0. {
                for (j, v) in row.iter_mut().enumerate() {
                    *v = if constant[j] {
                        x[[0, j]]
                    } else {
                        *v / count[c]
                    };
                }
            }
        }
        for (i, &c) in y.iter().enumerate() {
            let w = weight(i);
            if w > 0. {
                for j in 0..x.ncols() {
                    variance[[c, j]] += w * (x[[i, j]] - mean[[c, j]]).powi(2);
                }
            }
        }
        for (c, mut row) in variance.rows_mut().into_iter().enumerate() {
            if count[c] > 0. {
                row /= count[c];
            }
            row += epsilon;
        }
        Self {
            count,
            mean,
            variance,
            priors,
            epsilon,
        }
        .checked()
    }

    fn checked(self) -> Result<Self> {
        let n = self.count.len();
        if self.priors.as_ref().is_some_and(|p| {
            p.len() != n
                || p.iter().any(|&v| !v.is_finite() || v < 0.)
                // Reference isclose(total, 1): absolute + relative tolerance.
                || (p.sum() - 1.).abs() > 1e-8 + 1e-5
        }) {
            return Err("expected one nonnegative prior per class, summing to one");
        }
        sample_weight::check(Some(&self.count), n, sample_weight::Rules::FINITE_MASS)?;
        if self.mean.is_empty()
            || self.mean.nrows() != n
            || self.variance.dim() != self.mean.dim()
            || !self.epsilon.is_finite()
            || self.epsilon < 0.
            || self.mean.iter().any(|v| !v.is_finite())
            || self.variance.iter().any(|&v| !v.is_finite() || v < 0.)
            || self
                .count
                .iter()
                .enumerate()
                .any(|(c, &n)| n == 0. && self.mean.row(c).iter().any(|&v| v != 0.))
        {
            return Err("invalid Gaussian moments");
        }
        Ok(self)
    }

    /// Merge a complete batch before committing any changes. A new batch's
    /// epsilon only regularizes its own mass. Applying it to the whole
    /// history would change even classes that never occur in this batch.
    pub fn partial_fit(
        &mut self,
        x: &Matrix,
        y: &Labels,
        var_smoothing: f64,
        weights: Option<&Vector>,
    ) -> Result<()> {
        if x.ncols() != self.mean.ncols() {
            return Err("expected matching feature count");
        }
        let mut next = Self::fit(
            x,
            y,
            self.count.len(),
            self.priors.clone(),
            var_smoothing,
            weights,
        )?;
        for (c, &old) in self.count.iter().enumerate() {
            let new = next.count[c];
            next.count[c] += old;
            if new == 0. {
                next.mean.row_mut(c).assign(&self.mean.row(c));
                next.variance.row_mut(c).assign(&self.variance.row(c));
            } else if old > 0. {
                let a = old / next.count[c];
                let b = new / next.count[c];
                for j in 0..x.ncols() {
                    let delta = next.mean[[c, j]] - self.mean[[c, j]];
                    next.mean[[c, j]] = self.mean[[c, j]] + b * delta;
                    next.variance[[c, j]] = a * self.variance[[c, j]]
                        + b * next.variance[[c, j]]
                        + a * b * delta.powi(2);
                }
            }
        }
        *self = next.checked()?;
        Ok(())
    }

    pub fn class_count(&self) -> &Vector {
        &self.count
    }
    pub fn class_prior(&self) -> Vector {
        self.priors
            .clone()
            .unwrap_or_else(|| &self.count / self.count.sum())
    }
    pub fn mean(&self) -> &Matrix {
        &self.mean
    }
    pub fn variance(&self) -> &Matrix {
        &self.variance
    }
    pub fn epsilon(&self) -> f64 {
        self.epsilon
    }

    pub fn predict_joint_log_proba(&self, x: &Matrix) -> Result<Matrix> {
        self.log_scores(x, Scores::Joint)
    }
    pub fn predict_log_proba(&self, x: &Matrix) -> Result<Matrix> {
        self.log_scores(x, Scores::LogPosterior)
    }
    pub fn predict_proba(&self, x: &Matrix) -> Result<Matrix> {
        Ok(self.predict_log_proba(x)?.mapv_into(f64::exp))
    }

    /// Choose the first maximum in declared class order. Cancel shared
    /// likelihoods as for posteriors, but compare before normalization.
    pub fn predict(&self, x: &Matrix) -> Result<Labels> {
        Ok(self
            .log_scores(x, Scores::Relative)?
            .map_axis(Axis(1), argmax))
    }

    fn log_scores(&self, x: &Matrix, output: Scores) -> Result<Matrix> {
        check(x, self.mean.ncols())?;
        let priors = self.class_prior();
        // Cancel identical features before subtracting large log scores.
        // Joint log likelihoods, in contrast, need the absolute density.
        let first = priors
            .iter()
            .position(|&p| p > 0.)
            .ok_or("no positive class prior")?;
        let shared: Vec<_> = (0..x.ncols())
            .map(|j| {
                !matches!(output, Scores::Joint)
                    && (first + 1..priors.len()).all(|c| {
                        priors[c] == 0.
                            || (self.mean[[c, j]] == self.mean[[first, j]]
                                && self.variance[[c, j]] == self.variance[[first, j]])
                    })
            })
            .collect();
        let skip = |j: usize| shared[j];
        let constant = shared.contains(&true).then_some(&skip);
        let positive = |&v: &f64| v.max(f64::MIN_POSITIVE);
        let base: Vec<_> = priors
            .iter()
            .enumerate()
            .map(|(c, prior)| {
                let log_det = self
                    .variance
                    .row(c)
                    .iter()
                    .map(positive)
                    .enumerate()
                    .filter(|(j, _)| !shared[*j])
                    .map(|(_, v)| v.ln() + std::f64::consts::TAU.ln())
                    .sum::<f64>();
                prior.ln() - 0.5 * log_det
            })
            .collect();
        let mut out = Matrix::zeros((x.nrows(), priors.len()));
        out.axis_iter_mut(Axis(0))
            .into_par_iter()
            .with_min_len(256)
            .enumerate()
            .try_for_each(|(i, mut row)| {
                for (c, score) in row.iter_mut().enumerate() {
                    if priors[c] == 0. {
                        *score = f64::NEG_INFINITY;
                        continue;
                    }
                    let d = GaussianNB::distance(
                        x.row(i),
                        self.mean.row(c),
                        self.variance.row(c).iter().map(positive),
                        constant,
                        |_| {},
                    );
                    *score = base[c] - 0.5 * d;
                    if !score.is_finite() {
                        return Err("likelihood overflow; scale X");
                    }
                }
                if matches!(output, Scores::LogPosterior) {
                    normalize_log(row)?;
                }
                Ok(())
            })?;
        Ok(out)
    }
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for GaussianBatch {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        #[derive(serde::Deserialize)]
        struct State {
            count: Vector,
            mean: Matrix,
            variance: Matrix,
            priors: Option<Vector>,
            epsilon: f64,
        }
        let State {
            count,
            mean,
            variance,
            priors,
            epsilon,
        } = State::deserialize(d)?;
        Self {
            count,
            mean,
            variance,
            priors,
            epsilon,
        }
        .checked()
        .map_err(serde::de::Error::custom)
    }
}
