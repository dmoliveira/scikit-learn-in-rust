//! Chained equations. Keep the learned linear predictors, not the
//! training matrix or each intermediate posterior covariance.
use super::{Imputation, MissingIndicator, SimpleImputer, Strategy};
use crate::{
    Axis, Matrix, Result, Vector,
    linear_model::{BayesianRidge, LinearModel},
    mt19937::Mt19937,
};

#[cfg(feature = "serde")]
mod checkpoint;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImputationOrder {
    Ascending,
    Descending,
    LeftToRight,
    RightToLeft,
    Random,
}

/// Predict each column from the others, using only observed targets.
/// The initial pass uses [`Strategy`]. Bounds apply only to
/// predictions; observed values are never clipped.
#[derive(Clone, Copy, Debug)]
pub struct IterativeImputer {
    pub max_iter: usize,
    pub tol: f64,
    pub initial_strategy: Strategy,
    pub order: ImputationOrder,
    pub seed: u32,
    pub skip_complete: bool,
    /// Sample at most this many predictors, favoring high absolute correlations.
    pub n_nearest_features: Option<usize>,
    pub min_value: f64,
    pub max_value: f64,
    pub keep_empty_features: bool,
    pub add_indicator: bool,
}

impl Default for IterativeImputer {
    fn default() -> Self {
        Self {
            max_iter: 10,
            tol: 1e-3,
            initial_strategy: Strategy::Mean,
            order: ImputationOrder::Ascending,
            seed: 0,
            skip_complete: false,
            n_nearest_features: None,
            min_value: f64::NEG_INFINITY,
            max_value: f64::INFINITY,
            keep_empty_features: false,
            add_indicator: false,
        }
    }
}

/// Column indices refer to the retained features, before adding indicators.
#[derive(Clone)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(deny_unknown_fields)
)]
pub struct ImputationStep {
    pub feature: usize,
    pub predictors: Vec<usize>,
    pub model: LinearModel,
}

#[derive(Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct ChainedImputation {
    #[cfg_attr(feature = "serde", serde(serialize_with = "checkpoint::limit"))]
    min_value: f64,
    #[cfg_attr(feature = "serde", serde(serialize_with = "checkpoint::limit"))]
    max_value: f64,
    initial: Imputation,
    empty: Vec<bool>,
    // Replay uses the initial statistics. The checkpoint additionally needs
    // to distinguish nonzero constant fills from older zero-only chains.
    #[cfg(feature = "serde")]
    #[serde(skip_serializing_if = "Option::is_none")]
    empty_fill: Option<f64>,
    indicators: Option<MissingIndicator>,
    sequence: Vec<ImputationStep>,
    pub n_iter: usize,
    pub converged: bool,
}

fn correlations(z: &Matrix) -> Matrix {
    let mut centered = z - &z.mean_axis(Axis(0)).unwrap();
    for mut col in centered.columns_mut() {
        let norm = col.dot(&col).sqrt();
        if norm > 0. {
            col /= norm;
        }
    }
    let mut corr = centered.t().dot(&centered);
    corr.mapv_inplace(|v| {
        if v.is_finite() {
            v.abs().clamp(1e-6, 1.)
        } else {
            1e-6
        }
    });
    corr.diag_mut().fill(0.);
    corr
}

// NumPy RandomState.choice draws the remaining number of samples together,
// then retries duplicates after removing the accepted predictors.
fn sample(corr: &Matrix, j: usize, k: usize, rng: &mut Mt19937) -> Vec<usize> {
    let mut weights = corr.column(j).to_vec();
    let mut cumulative = vec![0.; weights.len()];
    let mut selected = Vec::with_capacity(k);
    while selected.len() < k {
        let mut sum = 0.;
        for (&w, c) in weights.iter().zip(&mut cumulative) {
            sum += w;
            *c = sum;
        }
        for _ in selected.len()..k {
            let u = rng.uniform();
            let index = cumulative.partition_point(|&v| v / sum <= u);
            if weights[index] > 0. {
                weights[index] = 0.;
                selected.push(index);
            }
        }
    }
    selected
}

impl IterativeImputer {
    pub fn fit(&self, x: &Matrix) -> Result<ChainedImputation> {
        self.fit_transform(x).map(|(fit, _)| fit)
    }
    /// Return the fitted sequence and completed training rows in one pass.
    pub fn fit_transform(&self, x: &Matrix) -> Result<(ChainedImputation, Matrix)> {
        self.fit_transform_with_marker(x, f64::NAN)
    }
    /// Learn a chain for a finite missing marker or NaN. A finite marker
    /// requires finite training and query rows.
    ///
    /// ```
    /// use sklearn_rust::{array, impute::IterativeImputer};
    /// let x = array![[1., 3.], [2., 5.], [3., -99.], [4., 9.]];
    /// let fit = IterativeImputer::default().fit_with_marker(&x, -99.)?;
    /// let filled = fit.transform(&array![[5., -99.]])?;
    /// assert!((filled[[0, 1]] - 11.).abs() < 1e-4);
    /// # Ok::<_, sklearn_rust::Error>(())
    /// ```
    pub fn fit_with_marker(&self, x: &Matrix, marker: f64) -> Result<ChainedImputation> {
        self.fit_transform_with_marker(x, marker)
            .map(|(fit, _)| fit)
    }
    /// Return the fitted chain and completed rows for the chosen marker.
    pub fn fit_transform_with_marker(
        &self,
        x: &Matrix,
        marker: f64,
    ) -> Result<(ChainedImputation, Matrix)> {
        self.fit_with_linear_and_marker(x, marker, |x, y| {
            Ok(BayesianRidge::default().fit(x, y)?.model)
        })
    }
    /// Supply another linear estimator, e.g. `|x,y| Ridge::new(1.).fit(x,y)`.
    pub fn fit_with_linear(
        &self,
        x: &Matrix,
        train: impl FnMut(&Matrix, &Vector) -> Result<LinearModel>,
    ) -> Result<(ChainedImputation, Matrix)> {
        self.fit_with_linear_and_marker(x, f64::NAN, train)
    }
    /// Supply a linear estimator and a marker for gaps in the original data.
    pub fn fit_with_linear_and_marker(
        &self,
        x: &Matrix,
        marker: f64,
        mut train: impl FnMut(&Matrix, &Vector) -> Result<LinearModel>,
    ) -> Result<(ChainedImputation, Matrix)> {
        if !self.tol.is_finite()
            || self.tol < 0.
            || self.n_nearest_features == Some(0)
            || self.min_value.is_nan()
            || self.max_value.is_nan()
            || self.min_value >= self.max_value
        {
            return Err("invalid tolerance, predictor count or imputation bounds");
        }
        let mut initial = SimpleImputer {
            strategy: self.initial_strategy,
            keep_empty_features: self.keep_empty_features,
        }
        .fit_with_marker(x, marker, self.add_indicator)?;
        let marker = initial.marker;
        // Flags describe the original input; they are not predictors in the chain.
        let indicators = initial.indicator.take();
        let mut z = initial.transform(x)?;
        let (n, p) = z.dim();
        let mut counts: Vec<_> = initial
            .retained
            .iter()
            .map(|&c| x.column(c).iter().filter(|&&v| marker.missing(v)).count())
            .collect();
        let empty: Vec<_> = counts.iter().map(|&m| m == n).collect();
        #[cfg(feature = "serde")]
        let empty_fill = {
            let fallback = self.initial_strategy.empty_fill();
            (fallback != 0. && empty.contains(&true)).then_some(fallback)
        };
        // Kept all-missing columns use the initial fill as a fixed observation.
        for m in &mut counts {
            if *m == n {
                *m = 0;
            }
        }
        let mut fit = ChainedImputation {
            min_value: self.min_value,
            max_value: self.max_value,
            initial,
            empty,
            #[cfg(feature = "serde")]
            empty_fill,
            indicators,
            sequence: vec![],
            n_iter: 0,
            converged: false,
        };
        if self.max_iter == 0 || p <= 1 {
            let z = fit.append_flags(x, z)?;
            return Ok((fit, z));
        }
        let mut rng = Mt19937::new(self.seed);
        let order = |rng: &mut Mt19937| {
            let mut ids: Vec<_> = (0..p)
                .filter(|&j| !self.skip_complete || counts[j] > 0)
                .collect();
            match self.order {
                ImputationOrder::LeftToRight => (),
                ImputationOrder::RightToLeft => ids.reverse(),
                ImputationOrder::Ascending => ids.sort_by_key(|&j| counts[j]),
                ImputationOrder::Descending => {
                    ids.sort_by_key(|&j| counts[j]);
                    ids.reverse();
                }
                ImputationOrder::Random => {
                    ids = rng
                        .permutation(ids.len())
                        .into_iter()
                        .map(|i| ids[i])
                        .collect()
                }
            }
            ids
        };
        // RandomState also draws the initial order used to count features,
        // then draws a fresh permutation at the start of every round.
        let mut ids = order(&mut rng);
        let subset = self
            .n_nearest_features
            .filter(|&k| k < p)
            .map(|k| (k, correlations(&z)));
        // A large sentinel must not loosen the stopping criterion.
        let observed_max = x
            .iter()
            .filter(|&&v| !marker.missing(v))
            .fold(0f64, |m, v| m.max(v.abs()));
        let tolerance = self.tol * observed_max;
        let mut change = vec![0.; n];
        for _ in 0..self.max_iter {
            if self.order == ImputationOrder::Random {
                ids = order(&mut rng);
            }
            change.fill(0.);
            for &feature in &ids {
                let predictors = match &subset {
                    Some((k, corr)) => sample(corr, feature, *k, &mut rng),
                    None => (0..p).filter(|&j| j != feature).collect(),
                };
                let observed: Vec<_> = (0..n).filter(|&i| !fit.missing(x, i, feature)).collect();
                let design = Matrix::from_shape_fn((observed.len(), predictors.len()), |(i, j)| {
                    z[[observed[i], predictors[j]]]
                });
                let y = Vector::from_iter(observed.iter().map(|&i| z[[i, feature]]));
                let model = train(&design, &y)?;
                let step = ImputationStep {
                    feature,
                    predictors,
                    model,
                };
                step.check_model()?;
                fit.apply(&step, x, &mut z, Some(&mut change))?;
                fit.sequence.push(step);
            }
            fit.n_iter += 1;
            // Each coordinate is touched once per round, so accumulating the
            // absolute changes gives the matrix infinity norm without a copy.
            if change.iter().copied().fold(0f64, f64::max) < tolerance {
                fit.converged = true;
                break;
            }
        }
        let z = fit.append_flags(x, z)?;
        Ok((fit, z))
    }
}

impl ImputationStep {
    fn check_model(&self) -> Result<()> {
        if self.model.coef.len() != self.predictors.len()
            || !self.model.intercept.is_finite()
            || self.model.coef.iter().any(|v| !v.is_finite())
        {
            return Err("invalid chained linear predictor");
        }
        Ok(())
    }
}

impl ChainedImputation {
    /// The fitted finite marker, or NaN for the default convention.
    pub fn missing_value(&self) -> f64 {
        self.initial.missing_value()
    }

    pub fn sequence(&self) -> &[ImputationStep] {
        &self.sequence
    }
    pub fn retained_features(&self) -> &[usize] {
        self.initial.retained_features()
    }
    pub fn indicator(&self) -> Option<&MissingIndicator> {
        self.indicators.as_ref()
    }
    /// Original input columns flagged after the imputed values.
    pub fn indicator_features(&self) -> &[usize] {
        self.indicator().map_or(&[], MissingIndicator::features)
    }
    pub fn initial_statistics(&self) -> &Vector {
        self.initial.statistics()
    }

    fn missing(&self, x: &Matrix, i: usize, j: usize) -> bool {
        let col = self.initial.retained[j];
        !self.empty[j] && self.initial.marker.missing(x[[i, col]])
    }
    fn apply(
        &self,
        step: &ImputationStep,
        x: &Matrix,
        z: &mut Matrix,
        mut change: Option<&mut [f64]>,
    ) -> Result<()> {
        let j = step.feature;
        for i in 0..x.nrows() {
            if !self.missing(x, i, j) {
                continue;
            }
            let value = step.model.intercept
                + step
                    .predictors
                    .iter()
                    .zip(&step.model.coef)
                    .map(|(&k, &w)| w * z[[i, k]])
                    .sum::<f64>();
            if !value.is_finite() {
                return Err("imputation overflow; rescale features");
            }
            let next = value.clamp(self.min_value, self.max_value);
            if let Some(delta) = &mut change {
                delta[i] += (next - z[[i, j]]).abs();
            }
            z[[i, j]] = next;
        }
        Ok(())
    }
    fn append_flags(&self, x: &Matrix, mut z: Matrix) -> Result<Matrix> {
        if let Some(flags) = &self.indicators {
            z.append(Axis(1), flags.transform(x)?.view())
                .map_err(|_| "cannot append indicators")?;
        }
        Ok(z)
    }
    /// Replay the trained predictors in their original order on each row,
    /// including rows where every retained feature is missing.
    pub fn transform(&self, x: &Matrix) -> Result<Matrix> {
        let mut z = self.initial.transform(x)?;
        for step in &self.sequence {
            self.apply(step, x, &mut z, None)?;
        }
        self.append_flags(x, z)
    }
}
