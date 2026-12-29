//! Incremental Gaussian and discrete likelihoods in log space.
use crate::{
    Axis, Labels, Matrix, Result, Vector, argmax, check, classes, preprocessing::StandardScaler,
};
use ndarray::{ArrayView1, ArrayViewMut1};
use rayon::prelude::*;
use std::collections::BTreeMap;

mod categorical;
mod discrete;
mod gaussian;
pub use categorical::{CategoricalModel, CategoricalNB};
pub use discrete::{BernoulliNB, ComplementNB, DiscreteModel, DiscreteOptions, MultinomialNB};
pub use gaussian::GaussianBatch;

#[cfg(feature = "full")]
pub use ferrolearn_bayes as backend;

// Sort the caller's declaration once, before assigning count rows. A repeated
// ID would give one label two slots, unlike repeated observations in `y`.
fn declared_classes(ids: &[usize]) -> Result<Vec<usize>> {
    let mut labels = ids.to_vec();
    labels.sort_unstable();
    if labels.is_empty() || labels.windows(2).any(|pair| pair[0] == pair[1]) {
        return Err("expected a nonempty list of distinct class IDs");
    }
    Ok(labels)
}

// The binding resolves the optional floor before passing a scalar to Rust.
// An unsmoothed table still needs a positive total for every distribution.
fn check_alpha(alpha: f64) -> Result<()> {
    if !alpha.is_finite() || alpha < 0. {
        return Err("alpha must be finite and nonnegative");
    }
    Ok(())
}

const EMPTY_LIKELIHOOD: &str = "zero likelihood denominator; use a positive alpha";

// Discrete estimators expose the logs of the supplied masses, even if
// they don't sum to one. Normalization happens after scoring a query.
fn check_prior(prior: Option<&[f64]>, classes: usize) -> Result<()> {
    if let Some(p) = prior {
        if p.len() != classes {
            return Err("expected one prior per class");
        }
        if p.iter().any(|&v| !v.is_finite() || v < 0.) || !p.iter().any(|&v| v > 0.) {
            return Err("class priors must be finite, nonnegative and not all zero");
        }
    }
    Ok(())
}

fn log_prior(counts: &Vector, fit: bool, prior: Option<&[f64]>) -> Vector {
    if let Some(p) = prior {
        Vector::from_iter(p.iter().map(|v| v.ln()))
    } else if fit {
        let n = counts.sum();
        counts.mapv(|v| {
            let p = v / n;
            if p < f64::MIN_POSITIVE && v > 0. {
                // Dividing first can round away some or all of a tiny prior.
                // Its log still participates in posterior odds.
                v.ln() - n.ln()
            } else {
                p.ln()
            }
        })
    } else {
        Vector::from_elem(counts.len(), -(counts.len() as f64).ln())
    }
}

#[cfg(feature = "serde")]
fn valid_class_counts(labels: &[usize], counts: &Vector, weighted: bool) -> bool {
    use crate::sample_weight;

    // Old snapshots and unit increments still require exact row counts.
    labels.windows(2).all(|pair| pair[0] < pair[1])
        && sample_weight::check(
            Some(counts),
            labels.len(),
            sample_weight::Rules::FINITE_MASS,
        )
        .is_ok()
        && (weighted
            || counts
                .iter()
                .all(|&n| n <= 2_f64.powi(53) && n.fract() == 0.))
}

fn normalize_log(mut scores: ArrayViewMut1<'_, f64>) -> Result<()> {
    let best = scores[argmax(scores.view())];
    if best == f64::NEG_INFINITY {
        return Err("no class gives this observation positive probability");
    }
    if !best.is_finite() {
        return Err("score overflow; rescale counts");
    }
    scores -= best;
    let z = scores.iter().map(|v| v.exp()).sum::<f64>().ln();
    if !z.is_finite() {
        return Err("invalid class scores");
    }
    scores -= z;
    Ok(())
}

/// Gaussian naive Bayes with empirical class priors and population variances.
///
/// At prediction, each class variance gets the same additive smoothing:
/// `max(1e-9 * largest_global_feature_variance, f64::MIN_POSITIVE)`.
/// The global variance includes **all** rows seen so far. In contrast,
/// scikit-learn's `GaussianNB.partial_fit` computes its smoothing term from
/// the incoming batch, whose variance is zero for a single row.
/// Features with identical means and smoothed variances across all classes
/// contribute to smoothing but cancel from the posterior odds.
#[derive(Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct GaussianNB {
    all: StandardScaler,
    groups: BTreeMap<usize, StandardScaler>,
    // Derived from the moments after each successful update and on reload.
    #[cfg_attr(feature = "serde", serde(skip))]
    epsilon: f64,
    #[cfg_attr(feature = "serde", serde(skip))]
    shared: Box<[bool]>,
}

impl GaussianNB {
    fn from_moments(all: StandardScaler, groups: BTreeMap<usize, StandardScaler>) -> Self {
        let mut model = Self {
            shared: vec![false; all.mean().len()].into_boxed_slice(),
            epsilon: 0.,
            all,
            groups,
        };
        model.refresh_likelihoods();
        model
    }

    fn refresh_likelihoods(&mut self) {
        // All columns share a count, so divide only the largest scatter.
        let largest = self.all.scatter().iter().copied().fold(0., f64::max);
        self.epsilon = (1e-9 * (largest / self.count() as f64)).max(f64::MIN_POSITIVE);
        // The global scatter can be positive for an uninformative sensor,
        // or round to zero despite distinct class means. Compare the actual
        // Gaussian parameters and reuse the mask across queries.
        let mut groups = self.groups.values();
        let first = groups.next().unwrap();
        for (j, shared) in self.shared.iter_mut().enumerate() {
            let variance = |g: &StandardScaler| g.scatter()[j] / g.count() as f64 + self.epsilon;
            *shared = groups
                .clone()
                .all(|g| g.mean()[j] == first.mean()[j] && variance(g) == variance(first));
        }
    }

    pub fn count(&self) -> usize {
        self.all.count()
    }
    pub fn n_features(&self) -> usize {
        self.all.mean().len()
    }

    /// Start with one label and a nonempty, finite slice or ndarray row.
    /// Strided views are accepted. Further labels can arrive at any time.
    pub fn fit_one<'a>(x: impl Into<ArrayView1<'a, f64>>, y: usize) -> Result<Self> {
        let all = StandardScaler::fit_one(x)?;
        let groups = BTreeMap::from([(y, all.clone())]);
        Ok(Self::from_moments(all, groups))
    }

    pub fn fit(x: &Matrix, y: &Labels) -> Result<Self> {
        let labels = classes(x, y)?;
        let mut indices: BTreeMap<_, Vec<usize>> = labels
            .into_iter()
            .map(|label| (label, Vec::new()))
            .collect();
        for (i, label) in y.iter().enumerate() {
            indices.get_mut(label).unwrap().push(i);
        }
        let mut groups = BTreeMap::new();
        for (label, rows) in indices {
            groups.insert(
                label,
                StandardScaler::fit_uncorrected(&x.select(Axis(0), &rows))?,
            );
        }
        let mut all = StandardScaler::fit_uncorrected(x)?;
        // Even a repeated value such as 0.1 can round to different means
        // when summed over different class sizes. Check exact equality only.
        if x.nrows() > 2 {
            for (j, &first) in x.row(0).iter().enumerate() {
                if x.column(j).iter().all(|&v| v == first) {
                    all.set_constant(j, first);
                    for g in groups.values_mut() {
                        g.set_constant(j, first);
                    }
                }
            }
        }
        Ok(Self::from_moments(all, groups))
    }

    /// Learn one borrowed row, including a strided view. Updating a known
    /// label does not allocate. A new label adds a column in sorted
    /// [`Self::classes`] order. A wrong width, non-finite input or
    /// overflow leaves both the global and class statistics untouched.
    pub fn partial_fit_one<'a>(
        &mut self,
        x: impl Into<ArrayView1<'a, f64>>,
        y: usize,
    ) -> Result<()> {
        let x = x.into();
        let commit_all = self.all.prepare_one(x)?;
        if let Some(group) = self.groups.get_mut(&y) {
            group.partial_fit_one(x)?;
        } else {
            self.groups.insert(y, StandardScaler::fit_one(x)?);
        }
        commit_all();
        self.refresh_likelihoods();
        Ok(())
    }

    /// Learn a batch. On error no rows or new labels are committed.
    pub fn partial_fit(&mut self, x: &Matrix, y: &Labels) -> Result<()> {
        let mut batch = Self::fit(x, y)?;
        // Stage only the affected classes, preserving the previous merge order.
        // A class delta can overflow even when the global delta is finite.
        for (label, group) in &mut batch.groups {
            if let Some(prev) = self.groups.get(label) {
                let mut merged = prev.clone();
                merged.merge(group)?;
                *group = merged;
            }
        }
        self.all.merge(&batch.all)?;
        self.groups.extend(batch.groups);
        self.refresh_likelihoods();
        Ok(())
    }

    /// Observed labels in ascending probability-column order.
    pub fn classes(&self) -> Vec<usize> {
        self.groups.keys().copied().collect()
    }

    /// Number of observations with this label, or zero for an unseen label.
    pub fn class_count(&self, label: usize) -> usize {
        self.groups.get(&label).map_or(0, StandardScaler::count)
    }

    // Borrowed predictions accumulate log variances here; batches precompute
    // them once per class. Keep the ordinary distance loop branch-free.
    #[inline]
    fn distance(
        x: ArrayView1<'_, f64>,
        mean: ArrayView1<'_, f64>,
        variance: impl Iterator<Item = f64>,
        shared: Option<&[bool]>,
        mut include_variance: impl FnMut(f64),
    ) -> f64 {
        let terms = x.iter().zip(mean).zip(variance);
        let mut d = 0.;
        let Some(shared) = shared else {
            for ((&a, &b), v) in terms {
                include_variance(v);
                d += (a - b).powi(2) / v;
            }
            return d;
        };
        // The common likelihood cancels before summation, but overflow
        // of the original class distance must still reject the row.
        let mut full = 0.;
        for (j, ((&a, &b), v)) in terms.enumerate() {
            let penalty = (a - b).powi(2) / v;
            full += penalty;
            if !shared[j] {
                include_variance(v);
                d += penalty;
            }
        }
        if full.is_finite() { d } else { full }
    }

    fn normalize(mut scores: ArrayViewMut1<'_, f64>) {
        let best = scores[argmax(scores.view())];
        scores.mapv_inplace(|v| (v - best).exp());
        let sum = scores.sum();
        scores /= sum;
    }

    /// Predict for one slice or strided row without allocating. `out` must
    /// have exactly one slot per observed label in [`Self::classes`] order,
    /// including during single-class warm-up. A shape mismatch, non-finite
    /// input or overflowing class score leaves `out` untouched.
    pub fn predict_proba_one_into<'a>(
        &self,
        x: impl Into<ArrayView1<'a, f64>>,
        out: &mut [f64],
    ) -> Result<()> {
        let x = x.into();
        if out.len() != self.groups.len() {
            return Err("expected one output per class");
        }
        if x.len() != self.n_features() {
            return Err("expected a row with matching feature count");
        }
        if x.iter().any(|v| !v.is_finite()) {
            return Err("X must be finite");
        }
        // Choose the likelihood loop once per row, before walking the classes.
        let epsilon = self.epsilon;
        if self.shared.contains(&true) {
            return self.score_row(out, |g| {
                let mut log_var = 0.;
                let d = Self::distance(
                    x,
                    g.mean().view(),
                    g.variances().map(|v| v + epsilon),
                    Some(&self.shared),
                    |v| log_var += v.ln(),
                );
                (log_var, d)
            });
        }
        self.score_row(out, |g| {
            let mut log_var = 0.;
            let mut d = 0.;
            for ((&a, &b), v) in x.iter().zip(g.mean()).zip(g.variances()) {
                let v = v + epsilon;
                log_var += v.ln();
                d += (a - b).powi(2) / v;
            }
            (log_var, d)
        })
    }

    fn score_row(
        &self,
        out: &mut [f64],
        terms: impl Fn(&StandardScaler) -> (f64, f64),
    ) -> Result<()> {
        let scores = self.groups.values().map(|g| {
            let (log_var, d) = terms(g);
            (g.count() as f64).ln() - 0.5 * log_var - 0.5 * d
        });
        // Stage small class sets on the stack so a late overflow leaves
        // `out` intact without evaluating the likelihoods a second time.
        let mut scratch = [0.; 8];
        if let Some(staged) = scratch.get_mut(..out.len()) {
            for (slot, score) in staged.iter_mut().zip(scores) {
                if !score.is_finite() {
                    return Err("likelihood overflow; scale X");
                }
                *slot = score;
            }
            out.copy_from_slice(staged);
        } else {
            // Keep the allocation-free preflight for larger class sets.
            if scores.clone().any(|score| !score.is_finite()) {
                return Err("likelihood overflow; scale X");
            }
            for (slot, score) in out.iter_mut().zip(scores) {
                *slot = score;
            }
        }
        Self::normalize(out.into());
        Ok(())
    }

    pub fn predict_proba(&self, x: &Matrix) -> Result<Matrix> {
        check(x, self.all.mean().len())?;
        let shared = self.shared.contains(&true).then_some(self.shared.as_ref());
        let params: Vec<_> = self
            .groups
            .values()
            .map(|g| {
                let var = g.variance() + self.epsilon;
                let log_var = if let Some(shared) = shared {
                    var.iter()
                        .enumerate()
                        .filter(|(j, _)| !shared[*j])
                        .map(|(_, v)| v.ln())
                        .sum()
                } else {
                    var.mapv(f64::ln).sum()
                };
                let base = (g.count() as f64).ln() - 0.5 * log_var;
                (g.mean(), var, base)
            })
            .collect();
        let mut out = Matrix::zeros((x.nrows(), params.len()));
        out.axis_iter_mut(Axis(0))
            .into_par_iter()
            .with_min_len(256)
            .enumerate()
            .try_for_each(|(i, mut scores)| {
                let row = x.row(i);
                for (j, (mu, var, base)) in params.iter().enumerate() {
                    let d = Self::distance(row, mu.view(), var.iter().copied(), shared, |_| {});
                    scores[j] = base - 0.5 * d;
                    if !scores[j].is_finite() {
                        return Err("likelihood overflow; scale X");
                    }
                }
                Self::normalize(scores);
                Ok(())
            })?;
        Ok(out)
    }

    pub fn predict(&self, x: &Matrix) -> Result<Labels> {
        let labels = self.classes();
        Ok(self
            .predict_proba(x)?
            .map_axis(Axis(1), |row| labels[argmax(row)]))
    }
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for GaussianNB {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Self, D::Error> {
        #[derive(serde::Deserialize)]
        struct State {
            all: StandardScaler,
            groups: BTreeMap<usize, StandardScaler>,
        }
        let State { all, groups } = State::deserialize(deserializer)?;
        let rows = groups
            .values()
            .try_fold(0usize, |n, g| n.checked_add(g.count()));
        if rows != Some(all.count()) || groups.values().any(|g| g.mean().len() != all.mean().len())
        {
            return Err(serde::de::Error::custom(
                "invalid Gaussian class statistics",
            ));
        }
        Ok(Self::from_moments(all, groups))
    }
}
