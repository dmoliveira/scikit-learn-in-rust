use crate::{Axis, Labels, Matrix, Result, Vector, argmax, csr::Features, sample_weight};
use rayon::prelude::*;

#[cfg(feature = "serde")]
mod checkpoint;
mod likelihood;

/// Presence/absence likelihood. `None` requires binary input. A threshold
/// maps strictly larger values to one; sparse inputs require a nonnegative cutoff.
#[derive(Clone, Copy)]
pub struct BernoulliNB {
    pub alpha: f64,
    pub binarize: Option<f64>,
    pub fit_prior: bool,
}

/// Nonnegative counts or fractional weights, with additive smoothing.
#[derive(Clone, Copy)]
pub struct MultinomialNB {
    pub alpha: f64,
    pub fit_prior: bool,
}

/// Use counts from all *other* classes to estimate feature weights.
#[derive(Clone, Copy)]
pub struct ComplementNB {
    pub alpha: f64,
    pub norm: bool,
}

#[derive(Clone, Copy)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
enum Likelihood {
    Binary(Option<f64>),
    Counts,
    Complement(bool),
}

impl Likelihood {
    fn validate(self, x: Features<'_>) -> Result<()> {
        match self {
            Self::Binary(Some(t)) => {
                if !t.is_finite() || (t < 0. && matches!(x, Features::Sparse(_))) {
                    return Err("invalid binarization threshold for this input");
                }
                x.validate(|_| true)
            }
            Self::Binary(None) => x.validate(|&v| v == 0. || v == 1.),
            _ => x.validate(|&v| v >= 0.),
        }
    }

    fn value(self, v: f64) -> f64 {
        match self {
            Self::Binary(Some(t)) => f64::from(v > t),
            _ => v,
        }
    }
}

/// A discrete likelihood and its smoothing settings. Construct from
/// [`BernoulliNB`], [`MultinomialNB`] or [`ComplementNB`].
#[derive(Clone, Copy)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct DiscreteOptions {
    kind: Likelihood,
    alpha: f64,
    fit_prior: bool,
}

impl From<BernoulliNB> for DiscreteOptions {
    fn from(cfg: BernoulliNB) -> Self {
        Self {
            kind: Likelihood::Binary(cfg.binarize),
            alpha: cfg.alpha,
            fit_prior: cfg.fit_prior,
        }
    }
}
impl From<MultinomialNB> for DiscreteOptions {
    fn from(cfg: MultinomialNB) -> Self {
        Self {
            kind: Likelihood::Counts,
            alpha: cfg.alpha,
            fit_prior: cfg.fit_prior,
        }
    }
}
impl From<ComplementNB> for DiscreteOptions {
    fn from(cfg: ComplementNB) -> Self {
        Self {
            kind: Likelihood::Complement(cfg.norm),
            alpha: cfg.alpha,
            fit_prior: true,
        }
    }
}

impl DiscreteOptions {
    fn fit_batch(
        self,
        x: Features<'_>,
        y: &Labels,
        weights: Option<&Vector>,
    ) -> Result<DiscreteModel> {
        let mut labels = y.to_vec();
        labels.sort_unstable();
        labels.dedup();
        self.fit_with_prior_and_weights(x, y, &labels, None, weights)
    }

    /// Use empirical rather than uniform priors unless fixed masses are
    /// supplied. ComplementNB reports the prior but ignores it when
    /// comparing two or more classes.
    pub fn with_fit_prior(mut self, fit_prior: bool) -> Self {
        self.fit_prior = fit_prior;
        self
    }

    /// Start a count table with an explicit class vocabulary.
    pub fn fit_with_classes<'a>(
        self,
        x: impl Into<Features<'a>>,
        y: &Labels,
        labels: &[usize],
    ) -> Result<DiscreteModel> {
        self.fit_with_prior(x, y, labels, None)
    }

    /// Supply one nonnegative mass per class in **sorted** class order.
    /// At least one mass must be positive. `None` uses `fit_prior`.
    pub fn fit_with_prior<'a>(
        self,
        x: impl Into<Features<'a>>,
        y: &Labels,
        labels: &[usize],
        class_prior: Option<Vec<f64>>,
    ) -> Result<DiscreteModel> {
        self.fit_with_prior_and_weights(x, y, labels, class_prior, None)
    }

    /// Declare the class vocabulary and optional prior independently of
    /// sample weights. A zero-weight row can still declare a class.
    pub fn fit_with_prior_and_weights<'a>(
        self,
        x: impl Into<Features<'a>>,
        y: &Labels,
        labels: &[usize],
        class_prior: Option<Vec<f64>>,
        weights: Option<&Vector>,
    ) -> Result<DiscreteModel> {
        DiscreteModel::train(
            self,
            x.into(),
            y,
            super::declared_classes(labels)?,
            class_prior,
            weights,
            None,
        )
    }
}

macro_rules! discrete {
    ($name:ident, $($field:ident: $default:expr),+) => {
        impl Default for $name {
            fn default() -> Self { Self { alpha: 1., $($field: $default),+ } }
        }
        impl $name {
            pub fn new(alpha: f64) -> Self { Self { alpha, ..Self::default() } }

            pub fn fit<'a>(&self, x: impl Into<Features<'a>>, y: &Labels) -> Result<DiscreteModel> {
                DiscreteOptions::from(*self).fit_batch(x.into(), y, None)
            }

            /// Weight each row after any binarization. Weights must be
            /// nonnegative with positive finite total mass.
            pub fn fit_with_sample_weight<'a>(
                &self, x: impl Into<Features<'a>>, y: &Labels, weights: &Vector,
            ) -> Result<DiscreteModel> {
                DiscreteOptions::from(*self).fit_batch(x.into(), y, Some(weights))
            }

            /// Declare distinct class IDs in any order, including classes that
            /// first appear in a later batch. Count rows follow sorted class order.
            pub fn fit_with_classes<'a>(
                &self, x: impl Into<Features<'a>>, y: &Labels, labels: &[usize],
            ) -> Result<DiscreteModel> {
                DiscreteOptions::from(*self).fit_with_classes(x, y, labels)
            }
        }
    };
}
discrete!(BernoulliNB, binarize: Some(0.), fit_prior: true);
discrete!(MultinomialNB, fit_prior: true);
discrete!(ComplementNB, norm: false);

/// With `C` classes and `P` features, training state uses `O(CP)` memory
/// regardless of batch count. Dense and CSR batches can be mixed. With
/// `serde`, only settings, labels and counts are saved. Reloading builds
/// the prediction tables with the same smoothing as the last update.
/// `alpha = 0` disables smoothing. Each distribution must have positive
/// total mass and prediction requires a normalizable set of class scores.
#[derive(Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct DiscreteModel {
    options: DiscreteOptions,
    labels: Vec<usize>,
    class_count: Vector,
    feature_count: Matrix,
    #[cfg_attr(feature = "serde", serde(skip_serializing_if = "Option::is_none"))]
    class_prior: Option<Vec<f64>>,
    #[cfg_attr(feature = "serde", serde(skip_serializing_if = "std::ops::Not::not"))]
    weighted: bool,
    #[cfg_attr(feature = "serde", serde(skip))]
    class_log_prior: Vector,
    #[cfg_attr(feature = "serde", serde(skip))]
    feature_log_prob: Matrix,
    #[cfg_attr(feature = "serde", serde(skip))]
    log_odds: Option<Matrix>,
    // Only unsmoothed Bernoulli can require a feature to occur in a query.
    #[cfg_attr(feature = "serde", serde(skip))]
    required: Option<Vec<usize>>,
    #[cfg_attr(feature = "serde", serde(skip))]
    bias: Vector,
}

impl DiscreteModel {
    pub fn classes(&self) -> &[usize] {
        &self.labels
    }
    pub fn class_count(&self) -> &Vector {
        &self.class_count
    }
    pub fn feature_count(&self) -> &Matrix {
        &self.feature_count
    }
    pub fn class_log_prior(&self) -> &Vector {
        &self.class_log_prior
    }
    pub fn feature_log_prob(&self) -> &Matrix {
        &self.feature_log_prob
    }

    /// Stage counts and check all normalizers before reusing the weight
    /// tables. An invalid batch leaves the previous model available.
    pub fn partial_fit<'a>(&mut self, x: impl Into<Features<'a>>, y: &Labels) -> Result<()> {
        self.partial_fit_with_config(x, y, self.options)
    }

    /// Add weighted rows, retaining the fitted smoothing, threshold and prior.
    pub fn partial_fit_with_sample_weight<'a>(
        &mut self,
        x: impl Into<Features<'a>>,
        y: &Labels,
        weights: &Vector,
    ) -> Result<()> {
        self.partial_fit_with_prior_and_weights(
            x,
            y,
            self.options,
            self.class_prior.clone(),
            Some(weights),
        )
    }

    /// Count this batch with the new settings, then smooth the accumulated
    /// counts. A new Bernoulli cutoff only affects incoming observations.
    pub fn partial_fit_with_config<'a>(
        &mut self,
        x: impl Into<Features<'a>>,
        y: &Labels,
        config: impl Into<DiscreteOptions>,
    ) -> Result<()> {
        self.partial_fit_with_prior(x, y, config, self.class_prior.clone())
    }

    /// Update the accumulated counts and replace the fixed prior. Pass
    /// `None` to use the new configuration's empirical or uniform prior.
    pub fn partial_fit_with_prior<'a>(
        &mut self,
        x: impl Into<Features<'a>>,
        y: &Labels,
        config: impl Into<DiscreteOptions>,
        class_prior: Option<Vec<f64>>,
    ) -> Result<()> {
        self.partial_fit_with_prior_and_weights(x, y, config, class_prior, None)
    }

    /// Weight only this batch and refresh the likelihood and prior from
    /// the accumulated counts. `None` weights give every row unit mass.
    pub fn partial_fit_with_prior_and_weights<'a>(
        &mut self,
        x: impl Into<Features<'a>>,
        y: &Labels,
        config: impl Into<DiscreteOptions>,
        class_prior: Option<Vec<f64>>,
        weights: Option<&Vector>,
    ) -> Result<()> {
        let options = config.into();
        if std::mem::discriminant(&self.options.kind) != std::mem::discriminant(&options.kind) {
            return Err("cannot change the likelihood of an existing count table");
        }
        *self = Self::train(
            options,
            x.into(),
            y,
            self.labels.clone(),
            class_prior,
            weights,
            Some(self),
        )?;
        Ok(())
    }

    fn train(
        options: DiscreteOptions,
        x: Features<'_>,
        y: &Labels,
        labels: Vec<usize>,
        class_prior: Option<Vec<f64>>,
        weights: Option<&Vector>,
        previous: Option<&mut Self>,
    ) -> Result<Self> {
        let DiscreteOptions { kind, alpha, .. } = options;
        super::check_alpha(alpha)?;
        let (nrows, width) = x.shape();
        if nrows != y.len()
            || previous
                .as_ref()
                .is_some_and(|m| m.feature_count.ncols() != width)
        {
            return Err("expected one label per row and matching feature count");
        }
        super::check_prior(class_prior.as_deref(), labels.len())?;
        sample_weight::check(weights, nrows, sample_weight::Rules::FINITE_MASS)?;
        kind.validate(x)?;
        let weighted = weights.is_some() || previous.as_ref().is_some_and(|m| m.weighted);
        let (mut class_count, mut feature_count) = match previous.as_ref() {
            Some(m) => (m.class_count.clone(), m.feature_count.clone()),
            None => (
                Vector::zeros(labels.len()),
                Matrix::zeros((labels.len(), width)),
            ),
        };
        // Encoded classes (including the binding's labels) already index
        // the sorted table. Other vocabularies can contain large, gapped IDs.
        let encoded = labels.last() == Some(&(labels.len() - 1));
        for (i, &label) in y.iter().enumerate() {
            let k = if encoded && label < labels.len() {
                label
            } else {
                labels
                    .binary_search(&label)
                    .map_err(|_| "unknown class in batch")?
            };
            let weight = weights.map_or(1., |w| w[i]);
            class_count[k] += weight;
            let mut row = feature_count.row_mut(k);
            if weight == 1. {
                x.visit(i, |j, v| row[j] += kind.value(v));
            } else if weight > 0. {
                x.visit(i, |j, v| row[j] += weight * kind.value(v));
            }
        }
        if weighted && !class_count.sum().is_finite() {
            return Err("cumulative sample weight overflow");
        }
        Self::from_counts(
            options,
            labels,
            class_count,
            feature_count,
            class_prior,
            weighted,
            previous,
        )
    }

    fn from_counts(
        options: DiscreteOptions,
        labels: Vec<usize>,
        class_count: Vector,
        feature_count: Matrix,
        class_prior: Option<Vec<f64>>,
        weighted: bool,
        previous: Option<&mut Self>,
    ) -> Result<Self> {
        let prior = super::log_prior(&class_count, options.fit_prior, class_prior.as_deref());
        let mut bias = prior.clone();
        let (weights, log_odds) =
            likelihood::tables(options, &class_count, &feature_count, &mut bias, previous)?;
        let required = log_odds
            .as_ref()
            .filter(|_| options.alpha == 0.)
            .map(|odds| {
                odds.rows()
                    .into_iter()
                    .map(|row| row.iter().filter(|&&v| v == f64::INFINITY).count())
                    .collect::<Vec<_>>()
            })
            .filter(|hits| hits.iter().any(|&n| n > 0));
        Ok(Self {
            options,
            labels,
            class_count,
            feature_count,
            class_prior,
            weighted,
            class_log_prior: prior,
            feature_log_prob: weights,
            log_odds,
            required,
            bias,
        })
    }

    pub fn predict_log_proba<'a>(&self, x: impl Into<Features<'a>>) -> Result<Matrix> {
        let x = x.into();
        let (n, p) = x.shape();
        if p != self.feature_count.ncols() {
            return Err("feature count mismatch");
        }
        let kind = self.options.kind;
        kind.validate(x)?;
        let weights = self.log_odds.as_ref().unwrap_or(&self.feature_log_prob);
        let mut out = Matrix::zeros((n, self.labels.len()));
        let rows = out
            .axis_iter_mut(Axis(0))
            .into_par_iter()
            .with_min_len(128)
            .enumerate();
        if let Some(required) = &self.required {
            // Canonical CSR visits each column at most once. Count off
            // required hits in O(classes) scratch, including empty queries.
            rows.try_for_each_init(
                || required.clone(),
                |left, (i, mut row)| {
                    left.copy_from_slice(required);
                    row.assign(&self.bias);
                    x.visit(i, |j, v| {
                        if kind.value(v) != 0. {
                            for ((s, needed), &w) in
                                row.iter_mut().zip(&mut *left).zip(weights.column(j))
                            {
                                if w == f64::INFINITY {
                                    *needed -= 1;
                                } else {
                                    *s += w;
                                }
                            }
                        }
                    });
                    for (s, &missing) in row.iter_mut().zip(left.iter()) {
                        if missing > 0 {
                            *s = f64::NEG_INFINITY;
                        }
                    }
                    super::normalize_log(row)
                },
            )?;
        } else {
            rows.try_for_each(|(i, mut row)| {
                row.assign(&self.bias);
                // Normalized complement weights sum to one per class.
                // Remove the common count before products can swallow a
                // small difference or overflow. An omitted word makes it zero.
                let offset = if matches!(kind, Likelihood::Complement(true)) {
                    let Some(common) = x.common_count(i) else {
                        return super::normalize_log(row);
                    };
                    common
                } else {
                    0.
                };
                x.visit(i, |j, v| {
                    let value = kind.value(v);
                    if value != offset {
                        let count = value - offset;
                        for (s, w) in row.iter_mut().zip(weights.column(j)) {
                            *s += count * w;
                        }
                    }
                });
                if self.options.alpha == 0.
                    && matches!(kind, Likelihood::Complement(false))
                    && row.iter().any(|&v| v == f64::INFINITY)
                {
                    return Err(
                        "cannot normalize infinite complement scores; use a positive alpha",
                    );
                }
                super::normalize_log(row)
            })?;
        }
        Ok(out)
    }

    pub fn predict_proba<'a>(&self, x: impl Into<Features<'a>>) -> Result<Matrix> {
        Ok(self.predict_log_proba(x)?.mapv_into(f64::exp))
    }
    pub fn predict<'a>(&self, x: impl Into<Features<'a>>) -> Result<Labels> {
        Ok(self
            .predict_log_proba(x)?
            .map_axis(Axis(1), |row| self.labels[argmax(row)]))
    }
}
