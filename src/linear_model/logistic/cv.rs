//! Logistic paths share the dense or sparse matrix. Stratified folds mask
//! held-out rows; explicit folds traverse only their training indices.
use super::{LogisticModel, LogisticRegression, Objective, Training, likelihood};
use crate::{
    Axis, Labels, Matrix, Result, Vector, argmax,
    csr::Features,
    folds::Plan,
    metrics::{
        average_precision_score, average_precision_score_with_sample_weight, roc_auc_score,
        roc_auc_score_with_sample_weight,
    },
    model_selection::Split,
    parallel::try_map_bounded,
    reduction::roundoff,
    sample_weight::{self, Rules},
};
use ndarray::{Array2, Array3, Array4, Array5, s};
use std::num::NonZeroUsize;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LogisticScore {
    Accuracy,
    /// Mean log probability of the observed class, clipped at f64 precision.
    NegLogLoss,
    /// Negative Brier loss, halved for two classes only.
    NegBrierScore,
    /// Rank binary margins for the larger class label, grouping ties.
    AveragePrecision,
    /// Each validation set needs positive weight in both classes.
    RocAuc,
}

type RowScore = fn(ndarray::ArrayViewMut1<'_, f64>, usize) -> f64;
type RankScore = fn(&Labels, &Vector, Option<&Vector>) -> Result<f64>;

enum Scorer {
    Row(RowScore),
    Rank(RankScore),
}

// A finite mean can have an overflowing weighted sum. Normalize before
// multiplying and retain low-order terms when summing many small weights.
#[derive(Default)]
struct RowMean {
    total: f64,
    correction: f64,
}

impl RowMean {
    fn add(&mut self, weight: f64, mass: f64, score: f64) {
        let term = (weight / mass) * score;
        let next = self.total + term;
        self.correction += roundoff(self.total, term, next);
        self.total = next;
    }

    fn value(self) -> Result<f64> {
        let mean = self.total + self.correction;
        mean.is_finite()
            .then_some(mean)
            .ok_or("invalid logistic score")
    }
}

impl LogisticScore {
    fn scorer(self, outputs: usize) -> Result<Scorer> {
        Ok(match self {
            Self::NegLogLoss => Scorer::Row(|mut scores, truth| {
                // Clip in log space: two candidates that both predict zero
                // probability must tie even when their margins differ.
                let log_p = -likelihood(scores.as_slice_mut().unwrap(), truth);
                log_p.clamp(f64::EPSILON.ln(), (1. - f64::EPSILON).ln())
            }),
            Self::NegBrierScore => Scorer::Row(|mut scores, truth| {
                // The logit gradient is p - one_hot(truth). Its squared
                // norm gives the Brier loss. Binary models store only the
                // positive-class residual, so the half scaling is implicit.
                let residuals = scores.as_slice_mut().unwrap();
                likelihood(residuals, truth);
                -residuals.iter().map(|v| v * v).sum::<f64>()
            }),
            Self::Accuracy => Scorer::Row(|scores, truth| {
                let pred = if scores.len() == 1 {
                    usize::from(scores[0] > 0.)
                } else {
                    argmax(scores.view())
                };
                f64::from(pred == truth)
            }),
            _ if outputs != 1 => return Err("ranking scores require a binary logistic model"),
            Self::AveragePrecision => Scorer::Rank(|y, z, w| match w {
                Some(w) => average_precision_score_with_sample_weight(y, z, w),
                None => average_precision_score(y, z),
            }),
            Self::RocAuc => Scorer::Rank(|y, z, w| match w {
                Some(w) => roc_auc_score_with_sample_weight(y, z, w),
                None => roc_auc_score(y, z),
            }),
        })
    }
}

impl LogisticModel {
    /// Weighted accuracy, negative probability loss or binary ranking score.
    /// Both rankings treat the larger fitted class as positive.
    pub fn score<'a>(
        &self,
        x: impl Into<Features<'a>>,
        y: &Labels,
        weights: Option<&Vector>,
        scoring: LogisticScore,
    ) -> Result<f64> {
        let scorer = scoring.scorer(self.coef.nrows())?;
        let mut logits = self.decision_function(x)?;
        if y.len() != logits.nrows() {
            return Err("expected one label per row");
        }
        let code = |label| {
            self.classes
                .binary_search(&label)
                .map_err(|_| "unknown class in score")
        };
        let metric = match scorer {
            Scorer::Rank(rank) => {
                let truth = y.iter().copied().map(code).collect::<Result<Vec<_>>>()?;
                let margins = logits.index_axis_move(Axis(1), 0);
                return rank(&truth.into(), &margins, weights);
            }
            Scorer::Row(metric) => metric,
        };
        let mass = sample_weight::check(weights, y.len(), Rules::FINITE_MASS)?;
        let mut mean = RowMean::default();
        for (i, row) in logits.rows_mut().into_iter().enumerate() {
            let truth = code(y[i])?;
            let w = weights.map_or(1., |w| w[i]);
            if w > 0. {
                mean.add(w, mass, metric(row, truth));
            }
        }
        mean.value()
    }
}

#[derive(Clone, Debug)]
pub struct LogisticRegressionCV {
    pub alphas: Vec<f64>,
    pub l1_ratios: Vec<f64>,
    pub cv: usize,
    pub scoring: LogisticScore,
    pub fit_intercept: bool,
    pub balanced: bool,
    pub max_iter: usize,
    pub tol: f64,
    /// Fit the winning parameters on all rows. If false, average the
    /// individual fold winners instead.
    pub refit: bool,
    /// Retaining every coefficient costs folds × candidates × parameters.
    pub store_paths: bool,
    /// Limit simultaneous training workspaces independently of Rayon.
    pub parallel_folds: usize,
}

impl Default for LogisticRegressionCV {
    fn default() -> Self {
        Self {
            alphas: Self::grid(10),
            l1_ratios: vec![0.],
            cv: 5,
            scoring: LogisticScore::Accuracy,
            fit_intercept: true,
            balanced: false,
            max_iter: 100,
            tol: 1e-4,
            refit: true,
            store_paths: false,
            parallel_folds: 2,
        }
    }
}

#[derive(Debug)]
pub struct LogisticSelection {
    pub model: LogisticModel,
    pub alpha: f64,
    pub l1_ratio: f64,
    /// Folds × mixing ratios × penalties. Larger is better.
    pub scores: Array3<f64>,
    pub n_iter: Array3<usize>,
    /// The last two axes hold classes (one for binary) and slopes, with
    /// a final intercept column when fitted.
    pub coefs_paths: Option<Array5<f64>>,
    pub converged: bool,
}

impl std::ops::Deref for LogisticSelection {
    type Target = LogisticModel;
    fn deref(&self) -> &LogisticModel {
        &self.model
    }
}

struct Fold {
    scores: Matrix,
    iterations: Array2<usize>,
    paths: Option<Array4<f64>>,
    winner: Vec<f64>,
    best: (usize, usize),
    converged: bool,
}

impl LogisticRegressionCV {
    /// Logarithmically spaced from 10⁴ down to 10⁻⁴.
    /// Returns an empty grid if the allocation fails. Use [`Self::try_grid`]
    /// to distinguish an allocation error from a request for zero penalties.
    pub fn grid(count: usize) -> Vec<f64> {
        Self::try_grid(count).unwrap_or_default()
    }

    /// Build the same penalty grid as [`Self::grid`], reporting size errors.
    pub fn try_grid(count: usize) -> Result<Vec<f64>> {
        let mut grid = Vec::new();
        grid.try_reserve_exact(count)
            .map_err(|_| "logistic penalty grid is too large")?;
        let steps = count.saturating_sub(1).max(1) as f64;
        grid.extend((0..count).map(|i| 10_f64.powf(4. - 8. * i as f64 / steps)));
        Ok(grid)
    }

    pub fn new(alphas: impl Into<Vec<f64>>) -> Self {
        Self {
            alphas: alphas.into(),
            ..Self::default()
        }
    }
    pub fn fit<'a>(&self, x: impl Into<Features<'a>>, y: &Labels) -> Result<LogisticSelection> {
        self.train(x.into(), y, None, None)
    }
    pub fn fit_with_sample_weight<'a>(
        &self,
        x: impl Into<Features<'a>>,
        y: &Labels,
        w: &Vector,
    ) -> Result<LogisticSelection> {
        self.train(x.into(), y, Some(w), None)
    }

    /// Replace stratification with ordered training and test rows for each path.
    pub fn fit_with_splits<'a>(
        &self,
        x: impl Into<Features<'a>>,
        y: &Labels,
        splits: &[Split],
        w: Option<&Vector>,
    ) -> Result<LogisticSelection> {
        self.train(x.into(), y, w, Some(splits))
    }

    fn fold(&self, obj: &Objective<'_>, rows: Option<&[usize]>, test: &[usize]) -> Result<Fold> {
        let scorer = self.scoring.scorer(obj.outputs)?;
        let mut masked;
        let weights = if rows.is_some() {
            &obj.weights
        } else {
            masked = obj.weights.clone();
            for &i in test {
                masked[i] = 0.;
            }
            &masked
        };
        let training = Training { weights, rows };
        let mut seen = vec![false; obj.classes.len()];
        for k in 0..training.len() {
            let i = rows.map_or(k, |ids| ids[k]);
            seen[obj.codes[i]] |= weights[i] > 0.;
        }
        if seen.contains(&false) {
            return Err("each training fold needs weight in every class");
        }
        match scorer {
            Scorer::Row(metric) => {
                let mass: f64 = test.iter().map(|&i| obj.weights[i]).sum();
                if mass <= 0. || !mass.is_finite() {
                    return Err("invalid logistic validation mass or score");
                }
                let mut scores = Vector::zeros(obj.outputs);
                self.path(obj, training, |params| {
                    let mut mean = RowMean::default();
                    for &i in test {
                        let w = obj.weights[i];
                        if w == 0. {
                            continue;
                        }
                        obj.logits(params, i, scores.as_slice_mut().unwrap());
                        if scores.iter().any(|v| !v.is_finite()) {
                            return Err("nonfinite logistic validation margin");
                        }
                        mean.add(w, mass, metric(scores.view_mut(), obj.codes[i]));
                    }
                    mean.value()
                })
            }
            Scorer::Rank(rank) => {
                // Reuse one margin buffer per active fold. Score with the
                // original weights, not the mask used for training.
                let truth = Labels::from_iter(test.iter().map(|&i| obj.codes[i]));
                let weights = test
                    .iter()
                    .any(|&i| obj.weights[i] != 1.)
                    .then(|| obj.weights.select(Axis(0), test));
                let mut margins = Vector::zeros(test.len());
                self.path(obj, training, |params| {
                    for (&i, z) in test.iter().zip(&mut margins) {
                        obj.logits(params, i, std::slice::from_mut(z));
                    }
                    rank(&truth, &margins, weights.as_ref())
                })
            }
        }
    }

    fn path(
        &self,
        obj: &Objective<'_>,
        training: Training<'_>,
        mut validate: impl FnMut(&[f64]) -> Result<f64>,
    ) -> Result<Fold> {
        let (nr, na) = (self.l1_ratios.len(), self.alphas.len());
        let (c, d) = (obj.outputs, obj.parameters / obj.outputs);
        let mut fold = Fold {
            scores: Matrix::zeros((nr, na)),
            iterations: Array2::zeros((nr, na)),
            paths: self.store_paths.then(|| Array4::zeros((nr, na, c, d))),
            winner: Vec::new(),
            best: (0, 0),
            converged: true,
        };
        let mut high = f64::NEG_INFINITY;
        for (r, &ratio) in self.l1_ratios.iter().enumerate() {
            let mut params = vec![0.; obj.parameters];
            for (a, &alpha) in self.alphas.iter().enumerate() {
                let fit = obj.solve(training, alpha, ratio, params, self.max_iter)?;
                params = fit.params;
                let score = validate(&params)?;
                fold.scores[[r, a]] = score;
                fold.iterations[[r, a]] = fit.iterations;
                fold.converged &= fit.gradient_norm <= self.tol;
                if let Some(paths) = &mut fold.paths {
                    for ((k, j), v) in paths.slice_mut(s![r, a, .., ..]).indexed_iter_mut() {
                        *v = params[j * c + k];
                    }
                }
                if !self.refit && (score > high || (score == high && (a, r) < fold.best)) {
                    high = score;
                    fold.best = (a, r);
                    fold.winner.clone_from(&params);
                }
            }
        }
        Ok(fold)
    }

    fn train(
        &self,
        x: Features<'_>,
        y: &Labels,
        w: Option<&Vector>,
        splits: Option<&[Split]>,
    ) -> Result<LogisticSelection> {
        let invalid = "need nonnegative penalties, ratios in [0,1] and positive parallel_folds";
        let width = NonZeroUsize::new(self.parallel_folds).ok_or(invalid)?;
        if self.alphas.is_empty()
            || self.l1_ratios.is_empty()
            || self.alphas.iter().any(|&a| a < 0. || !a.is_finite())
            || self.l1_ratios.iter().any(|r| !(0.0..=1.).contains(r))
        {
            return Err(invalid);
        }
        let opts = LogisticRegression {
            alpha: 0.,
            fit_intercept: self.fit_intercept,
            max_iter: self.max_iter,
            tol: self.tol,
            balanced: self.balanced,
        };
        let obj = opts.prepare(x, y, w)?;
        let plan = Plan::new(y.len(), self.cv, splits)?;
        let (nr, na) = (self.l1_ratios.len(), self.alphas.len());
        // Scores and iteration counts need one entry per fit. A retained
        // path needs all coefficients and intercepts for every actual split.
        let entries = if self.store_paths { obj.parameters } else { 1 };
        if na > isize::MAX as usize / size_of::<f64>() / plan.count / nr / entries {
            return Err("logistic validation grid is too large");
        }
        let folds = plan.tests(Some(y))?;
        let (c, d) = (obj.outputs, obj.parameters / obj.outputs);
        let mut scores = Array3::zeros((plan.count, nr, na));
        let mut n_iter = Array3::zeros(scores.dim());
        let mut paths = self
            .store_paths
            .then(|| Array5::zeros((plan.count, nr, na, c, d)));
        let mut init = vec![0.; obj.parameters];
        let (mut alpha, mut ratio, mut converged) = (0., 0., true);
        let fraction = 1. / plan.count as f64;
        try_map_bounded(
            plan.count,
            width,
            |i| {
                let (train, test) = folds.rows(i);
                self.fold(&obj, train, test)
            },
            |i, fold| {
                scores.index_axis_mut(Axis(0), i).assign(&fold.scores);
                n_iter.index_axis_mut(Axis(0), i).assign(&fold.iterations);
                if let (Some(out), Some(path)) = (&mut paths, fold.paths) {
                    out.index_axis_mut(Axis(0), i).assign(&path);
                }
                converged &= fold.converged;
                if !self.refit {
                    alpha += fraction * self.alphas[fold.best.0];
                    ratio += fraction * self.l1_ratios[fold.best.1];
                    for (v, b) in init.iter_mut().zip(fold.winner) {
                        *v += fraction * b;
                    }
                }
            },
        )?;
        if self.refit {
            let sums = scores.sum_axis(Axis(0));
            let (mut a, mut r) = (0, 0);
            // In a tie, prefer the first penalty, then the first ratio.
            for j in 0..na {
                for i in 0..nr {
                    if sums[[i, j]] > sums[[r, a]] {
                        (a, r) = (j, i);
                    }
                }
            }
            alpha = self.alphas[a];
            ratio = self.l1_ratios[r];
            if let Some(paths) = &paths {
                for ((_, k, j), &v) in paths.slice(s![.., r, a, .., ..]).indexed_iter() {
                    init[j * c + k] += fraction * v;
                }
            }
        }
        let steps = if self.refit { self.max_iter } else { 0 };
        let solution = obj.solve(
            Training {
                weights: &obj.weights,
                rows: None,
            },
            alpha,
            ratio.clamp(0., 1.),
            init,
            steps,
        )?;
        let model = obj.model(solution, steps);
        converged &= !self.refit || model.converged;
        Ok(LogisticSelection {
            model,
            alpha,
            l1_ratio: ratio,
            scores,
            n_iter,
            coefs_paths: paths,
            converged,
        })
    }
}
