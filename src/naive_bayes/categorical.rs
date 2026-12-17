use crate::{Axis, Labels, Matrix, Result, Vector, check, classes, sample_weight};
use rayon::prelude::*;
use std::collections::BTreeMap;

#[cfg(feature = "serde")]
mod checkpoint;

/// One nonnegative integer category code per feature. Smoothing counts
/// unobserved codes below the largest code but only observed codes use storage.
#[derive(Clone)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(deny_unknown_fields)
)]
pub struct CategoricalNB {
    pub alpha: f64,
    pub fit_prior: bool,
    /// Empty for inference from training data, one value for a common minimum,
    /// or one category count per feature.
    pub min_categories: Vec<usize>,
}
impl Default for CategoricalNB {
    fn default() -> Self {
        Self {
            alpha: 1.,
            fit_prior: true,
            min_categories: Vec::new(),
        }
    }
}

/// The latest batch widths are reported separately from cumulative widths.
/// A `serde` checkpoint keeps both and stores only codes seen in training.
#[derive(Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct CategoricalModel {
    config: CategoricalNB,
    labels: Vec<usize>,
    class_count: Vector,
    n_categories: Vec<usize>,
    batch_categories: Vec<usize>,
    counts: Vec<BTreeMap<usize, Vector>>,
    #[cfg_attr(feature = "serde", serde(skip_serializing_if = "Option::is_none"))]
    class_prior: Option<Vec<f64>>,
    // The prefix before the first weighted batch has exact integer counts.
    // Later additions can round differently in class and per-code order.
    #[cfg_attr(feature = "serde", serde(skip_serializing_if = "Option::is_none"))]
    weighted_rows: Option<usize>,
}

impl CategoricalNB {
    fn initial_widths(&self, width: usize) -> Result<Vec<usize>> {
        super::check_alpha(self.alpha)?;
        match self.min_categories.as_slice() {
            [] => Ok(vec![0; width]),
            &[n] => Ok(vec![n; width]),
            ns if ns.len() == width => Ok(ns.to_vec()),
            _ => Err("min_categories must be scalar or match the feature count"),
        }
    }

    pub fn new(alpha: f64) -> Self {
        Self {
            alpha,
            ..Self::default()
        }
    }

    pub fn fit(&self, x: &Matrix, y: &Labels) -> Result<CategoricalModel> {
        self.fit_with_classes(x, y, &classes(x, y)?)
    }

    /// Weight category counts, keeping the codes and labels of zero-weight
    /// rows. Weights must be nonnegative with positive finite total mass.
    pub fn fit_with_sample_weight(
        &self,
        x: &Matrix,
        y: &Labels,
        weights: &Vector,
    ) -> Result<CategoricalModel> {
        self.fit_with_prior_and_weights(x, y, &classes(x, y)?, None, Some(weights))
    }

    /// Declare distinct class IDs in any order. Counts and probability
    /// columns follow sorted order, even for classes absent from this batch.
    pub fn fit_with_classes(
        &self,
        x: &Matrix,
        y: &Labels,
        labels: &[usize],
    ) -> Result<CategoricalModel> {
        self.fit_with_prior(x, y, labels, None)
    }

    /// Supply fixed masses in sorted class order, including any declared
    /// but unobserved classes. `None` uses `fit_prior`.
    pub fn fit_with_prior(
        &self,
        x: &Matrix,
        y: &Labels,
        labels: &[usize],
        class_prior: Option<Vec<f64>>,
    ) -> Result<CategoricalModel> {
        self.fit_with_prior_and_weights(x, y, labels, class_prior, None)
    }

    /// Declare the sorted prior masses separately from per-row weights.
    pub fn fit_with_prior_and_weights(
        &self,
        x: &Matrix,
        y: &Labels,
        labels: &[usize],
        class_prior: Option<Vec<f64>>,
        weights: Option<&Vector>,
    ) -> Result<CategoricalModel> {
        let labels = super::declared_classes(labels)?;
        let mut model = CategoricalModel {
            config: self.clone(),
            class_count: Vector::zeros(labels.len()),
            labels,
            n_categories: vec![0; x.ncols()],
            batch_categories: Vec::new(),
            counts: vec![BTreeMap::new(); x.ncols()],
            class_prior: None,
            weighted_rows: None,
        };
        model.partial_fit_with_prior_and_weights(x, y, self.clone(), class_prior, weights)?;
        Ok(model)
    }
}

impl CategoricalModel {
    pub fn classes(&self) -> &[usize] {
        &self.labels
    }
    pub fn class_count(&self) -> &Vector {
        &self.class_count
    }
    pub fn n_categories(&self) -> &[usize] {
        &self.n_categories
    }
    /// Latest batch widths, including configured minima. The cumulative
    /// table can be wider when an earlier batch contained larger codes.
    pub fn batch_categories(&self) -> &[usize] {
        &self.batch_categories
    }
    pub fn class_log_prior(&self) -> Vector {
        super::log_prior(
            &self.class_count,
            self.config.fit_prior,
            self.class_prior.as_deref(),
        )
    }

    // `usize` must hold the largest code plus one. Keep integer codes exact in f64.
    fn validate(&self, x: &Matrix) -> Result<()> {
        check(x, self.counts.len())?;
        if x.iter()
            .any(|&v| v < 0. || v.fract() != 0. || v >= 2_f64.powi(53) || v >= usize::MAX as f64)
        {
            return Err("expected nonnegative, exactly representable integer categories");
        }
        Ok(())
    }

    pub fn partial_fit(&mut self, x: &Matrix, y: &Labels) -> Result<()> {
        self.partial_fit_with_config(x, y, self.config.clone())
    }

    /// Add weighted rows, retaining the fitted smoothing, minima and prior.
    pub fn partial_fit_with_sample_weight(
        &mut self,
        x: &Matrix,
        y: &Labels,
        weights: &Vector,
    ) -> Result<()> {
        self.partial_fit_with_prior_and_weights(
            x,
            y,
            self.config.clone(),
            self.class_prior.clone(),
            Some(weights),
        )
    }

    /// Adjust smoothing and minimum widths without discarding old codes.
    pub fn partial_fit_with_config(
        &mut self,
        x: &Matrix,
        y: &Labels,
        config: CategoricalNB,
    ) -> Result<()> {
        self.partial_fit_with_prior(x, y, config, self.class_prior.clone())
    }

    /// Update counts and replace the prior together. Passing `None`
    /// restores the empirical or uniform rule from `config`.
    pub fn partial_fit_with_prior(
        &mut self,
        x: &Matrix,
        y: &Labels,
        config: CategoricalNB,
        class_prior: Option<Vec<f64>>,
    ) -> Result<()> {
        self.partial_fit_with_prior_and_weights(x, y, config, class_prior, None)
    }

    /// Weight only this batch. Smoothing applies to all accumulated counts.
    pub fn partial_fit_with_prior_and_weights(
        &mut self,
        x: &Matrix,
        y: &Labels,
        config: CategoricalNB,
        class_prior: Option<Vec<f64>>,
        weights: Option<&Vector>,
    ) -> Result<()> {
        super::check_prior(class_prior.as_deref(), self.labels.len())?;
        self.validate(x)?;
        let mut sizes = config.initial_widths(x.ncols())?;
        if x.nrows() != y.len() {
            return Err("expected one label per row");
        }
        sample_weight::check(weights, y.len(), sample_weight::Rules::FINITE_MASS)?;
        let weighted_rows = if weights.is_some() || self.weighted_rows.is_some() {
            Some(
                self.weighted_rows
                    .unwrap_or(0)
                    .checked_add(y.len())
                    .ok_or("row count overflow")?,
            )
        } else {
            None
        };
        // Check every denominator before mutating the sparse histograms.
        let weight = |i| weights.map_or(1., |w| w[i]);
        let mut class_count = self.class_count.clone();
        let mut encoded = Vec::with_capacity(y.len());
        for (i, label) in y.iter().enumerate() {
            let k = self
                .labels
                .binary_search(label)
                .map_err(|_| "unknown label")?;
            class_count[k] += weight(i);
            encoded.push(k);
        }
        if !class_count.sum().is_finite() {
            return Err("cumulative sample weight overflow");
        }
        if config.alpha == 0. && class_count.iter().any(|&n| n == 0.) {
            return Err(super::EMPTY_LIKELIHOOD);
        }
        let largest = class_count.iter().copied().fold(0., f64::max);
        for (j, col) in x.columns().into_iter().enumerate() {
            sizes[j] = sizes[j].max(col.iter().copied().fold(0., f64::max) as usize + 1);
            if !(largest + config.alpha * sizes[j].max(self.n_categories[j]) as f64).is_finite() {
                return Err("smoothing overflow");
            }
        }
        for (i, (row, k)) in x.rows().into_iter().zip(encoded).enumerate() {
            let w = weight(i);
            for (counts, &code) in self.counts.iter_mut().zip(row) {
                counts
                    .entry(code as usize)
                    .or_insert_with(|| Vector::zeros(self.labels.len()))[k] += w;
            }
        }
        for (width, &size) in self.n_categories.iter_mut().zip(&sizes) {
            *width = (*width).max(size);
        }
        self.config = config;
        self.class_prior = class_prior;
        self.class_count = class_count;
        self.weighted_rows = weighted_rows;
        self.batch_categories = sizes;
        Ok(())
    }

    fn log_scores(&self, x: &Matrix, normalize: bool) -> Result<Matrix> {
        self.validate(x)?;
        let mut bias = self.class_log_prior();
        let alpha = self.config.alpha;
        for &size in &self.n_categories {
            for (b, &n) in bias.iter_mut().zip(&self.class_count) {
                *b -= (n + alpha * size as f64).ln();
            }
        }
        let mut out = Matrix::zeros((x.nrows(), self.labels.len()));
        out.axis_iter_mut(Axis(0))
            .into_par_iter()
            .with_min_len(128)
            .enumerate()
            .try_for_each(|(i, mut scores)| {
                scores.assign(&bias);
                for (j, &v) in x.row(i).iter().enumerate() {
                    let code = v as usize;
                    if code >= self.n_categories[j] {
                        return Err("category out of range; reserve codes with min_categories");
                    }
                    if let Some(counts) = self.counts[j].get(&code) {
                        for (s, &c) in scores.iter_mut().zip(counts) {
                            *s += (c + alpha).ln();
                        }
                    } else {
                        scores += alpha.ln();
                    }
                }
                if normalize {
                    super::normalize_log(scores)?;
                }
                Ok(())
            })?;
        Ok(out)
    }

    pub fn predict_log_proba(&self, x: &Matrix) -> Result<Matrix> {
        self.log_scores(x, true)
    }
    pub fn predict_proba(&self, x: &Matrix) -> Result<Matrix> {
        Ok(self.predict_log_proba(x)?.mapv_into(f64::exp))
    }
    pub fn predict(&self, x: &Matrix) -> Result<Labels> {
        super::predict_labels(&self.log_scores(x, false)?, &self.labels)
    }
}
