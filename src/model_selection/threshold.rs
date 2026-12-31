use super::{CandidateResult, Direction, Split, best_candidate, cross_fit, weighted_fold_mean};
use crate::{Labels, Matrix, Result, Vector, check, classes};
use std::fmt;

/// Binary classification with an inclusive cutoff. Defaults to 0.5 and the
/// larger label as positive. Set `threshold` to zero for a signed margin.
/// The response callback must score the chosen positive label, including when
/// `pos_label` selects the smaller label.
#[derive(Clone, Copy, Debug)]
pub struct FixedThresholdClassifier {
    pub threshold: f64,
    pub pos_label: Option<usize>,
}

impl Default for FixedThresholdClassifier {
    fn default() -> Self {
        Self::new(0.5)
    }
}

/// A fitted binary estimator with its response callback and decision rule.
pub struct FittedThresholdClassifier<F, R> {
    pub estimator: F,
    response: R,
    labels: [usize; 2],
    threshold: f64,
    width: usize,
}

/// Nominal classifications and whether each score interval allows both labels.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ThresholdIntervalReport {
    /// The ordinary fitted decision at each nominal score.
    pub labels: Labels,
    /// True where the same interval contains a negative and a positive score.
    pub can_flip: Vec<bool>,
}

/// Invalid caller-supplied score intervals. Row indices are zero-based.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ThresholdIntervalError {
    LengthMismatch { scores: usize, intervals: usize },
    InvalidBounds { row: usize },
    ScoreOutsideBounds { row: usize },
}

impl fmt::Display for ThresholdIntervalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LengthMismatch { scores, intervals } => {
                write!(f, "expected {scores} score intervals, got {intervals}")
            }
            Self::InvalidBounds { row } => write!(f, "expected finite ordered bounds at row {row}"),
            Self::ScoreOutsideBounds { row } => {
                write!(
                    f,
                    "expected a finite nominal score inside the bounds at row {row}"
                )
            }
        }
    }
}

impl std::error::Error for ThresholdIntervalError {}

fn binary_labels(x: &Matrix, y: &Labels, positive: Option<usize>) -> Result<[usize; 2]> {
    let labels = classes(x, y)?;
    let &[lo, hi] = labels.as_slice() else {
        return Err("thresholding requires two classes");
    };
    match positive.unwrap_or(hi) {
        p if p == hi => Ok([lo, hi]),
        p if p == lo => Ok([hi, lo]),
        _ => Err("positive label is not a training class"),
    }
}

fn validate_scores(scores: &Vector, n: usize) -> Result<()> {
    if scores.len() != n || scores.iter().any(|s| !s.is_finite()) {
        return Err("expected one finite positive-class response per row");
    }
    Ok(())
}

fn classify(scores: &Vector, threshold: f64, labels: [usize; 2]) -> Labels {
    scores.mapv(|s| labels[usize::from(s >= threshold)])
}

impl FixedThresholdClassifier {
    pub fn new(threshold: f64) -> Self {
        Self {
            threshold,
            pos_label: None,
        }
    }

    /// Fit on finite dense rows with one integer label each. `response` returns
    /// one finite probability or decision score per row; no range is inferred.
    pub fn fit<F, R>(
        &self,
        x: &Matrix,
        y: &Labels,
        fit: impl Fn(&Matrix, &Labels) -> Result<F>,
        response: R,
    ) -> Result<FittedThresholdClassifier<F, R>>
    where
        R: Fn(&F, &Matrix) -> Result<Vector>,
    {
        if !self.threshold.is_finite() {
            return Err("threshold must be finite");
        }
        let labels = binary_labels(x, y, self.pos_label)?;
        Ok(FittedThresholdClassifier {
            estimator: fit(x, y)?,
            response,
            labels,
            threshold: self.threshold,
            width: x.ncols(),
        })
    }
}

impl<F, R: Fn(&F, &Matrix) -> Result<Vector>> FittedThresholdClassifier<F, R> {
    pub fn threshold(&self) -> f64 {
        self.threshold
    }

    pub fn predict(&self, x: &Matrix) -> Result<Labels> {
        check(x, self.width)?;
        let scores = (self.response)(&self.estimator, x)?;
        validate_scores(&scores, x.nrows())?;
        Ok(classify(&scores, self.threshold, self.labels))
    }

    /// Apply the ordinary fitted decision to caller-supplied scores and
    /// flag intervals that span both labels. The bounds must contain the
    /// finite nominal score. For the inclusive threshold `t`, both labels
    /// are possible exactly when `lo < t && hi >= t`.
    ///
    /// This uses the fitted label order and does not call the estimator or
    /// adjust its threshold. The caller supplies the uncertainty bounds.
    ///
    /// ```
    /// use sklearn_rust::{array, model_selection::FixedThresholdClassifier};
    /// let x = array![[0.25], [0.75]];
    /// let fit = FixedThresholdClassifier::new(0.5).fit(
    ///     &x, &array![4, 9], |_, _| Ok(()), |_, x| Ok(x.column(0).to_owned()),
    /// )?;
    /// let report = fit.assess_intervals(&array![0.499, 0.5], &[(0.499, 0.5), (0.5, 0.501)])?;
    /// assert_eq!(report.labels, array![4, 9]);
    /// assert_eq!(report.can_flip, [true, false]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn assess_intervals(
        &self,
        scores: &Vector,
        intervals: &[(f64, f64)],
    ) -> std::result::Result<ThresholdIntervalReport, ThresholdIntervalError> {
        if scores.len() != intervals.len() {
            return Err(ThresholdIntervalError::LengthMismatch {
                scores: scores.len(),
                intervals: intervals.len(),
            });
        }
        let mut can_flip = Vec::with_capacity(scores.len());
        for (row, (&score, &(lo, hi))) in scores.iter().zip(intervals).enumerate() {
            if !lo.is_finite() || !hi.is_finite() || lo > hi {
                return Err(ThresholdIntervalError::InvalidBounds { row });
            }
            if !(lo..=hi).contains(&score) {
                return Err(ThresholdIntervalError::ScoreOutsideBounds { row });
            }
            can_flip.push(lo < self.threshold && hi >= self.threshold);
        }
        Ok(ThresholdIntervalReport {
            labels: classify(scores, self.threshold, self.labels),
            can_flip,
        })
    }
}

/// Tune a binary cutoff over an explicit grid and at least two supplied splits.
/// Uses the same positive-label and response conventions as [`FixedThresholdClassifier`].
/// The grid, scorer and direction are required; no threshold interpolation or
/// implicit score negation is applied. For shuffled folds use [`super::stratified_k_fold`]
/// with a fixed seed, and separately seed any randomized base estimator.
pub struct TunedThresholdClassifierCV {
    pub thresholds: Vec<f64>,
    pub pos_label: Option<usize>,
    pub direction: Direction,
    pub splits: Vec<Split>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ThresholdAveraging {
    #[default]
    EqualFolds,
    /// Weight each fold's score by the number of validation appearances.
    ValidationSize,
}

/// Fold scores in supplied threshold order, and the all-row refit.
pub struct TunedThresholdResult<F, R> {
    /// The `mean_score` in each candidate always remains the unweighted mean.
    pub candidates: Vec<CandidateResult>,
    pub validation_counts: Vec<usize>,
    pub averaging: ThresholdAveraging,
    pub selection_scores: Vec<f64>,
    pub best_index: usize,
    pub best_estimator: FittedThresholdClassifier<F, R>,
}

impl<F, R: Fn(&F, &Matrix) -> Result<Vector>> TunedThresholdResult<F, R> {
    pub fn best_score(&self) -> f64 {
        self.selection_scores[self.best_index]
    }

    pub fn best_threshold(&self) -> f64 {
        self.best_estimator.threshold()
    }

    pub fn predict(&self, x: &Matrix) -> Result<Labels> {
        self.best_estimator.predict(x)
    }

    /// Assess score intervals with the selected cutoff and the fitted label order.
    pub fn assess_intervals(
        &self,
        scores: &Vector,
        intervals: &[(f64, f64)],
    ) -> std::result::Result<ThresholdIntervalReport, ThresholdIntervalError> {
        self.best_estimator.assess_intervals(scores, intervals)
    }
}

impl TunedThresholdClassifierCV {
    pub fn new(thresholds: Vec<f64>, direction: Direction, splits: Vec<Split>) -> Self {
        Self {
            thresholds,
            pos_label: None,
            direction,
            splits,
        }
    }

    /// Fit a fresh model and preprocessing once per training fold. Score all
    /// cutoffs on that fold's held-out responses using the original labels.
    /// Each fold has equal weight; exact ties favor the first supplied cutoff.
    pub fn fit<F, R>(
        &self,
        x: &Matrix,
        y: &Labels,
        fit: impl Fn(&Matrix, &Labels) -> Result<F>,
        response: R,
        score: impl Fn(&Labels, &Labels) -> Result<f64>,
    ) -> Result<TunedThresholdResult<F, R>>
    where
        R: Fn(&F, &Matrix) -> Result<Vector>,
    {
        self.fit_with_averaging(x, y, fit, response, score, ThresholdAveraging::EqualFolds)
    }

    /// Reuse each fold's responses across all thresholds. Validation-size
    /// weighting gives pooled accuracy over row appearances: repeated rows
    /// count each time, omitted rows never count. For nonlinear metrics
    /// such as F1 this is a weighted mean, which can differ from pooled F1.
    pub fn fit_with_averaging<F, R>(
        &self,
        x: &Matrix,
        y: &Labels,
        fit: impl Fn(&Matrix, &Labels) -> Result<F>,
        response: R,
        score: impl Fn(&Labels, &Labels) -> Result<f64>,
        averaging: ThresholdAveraging,
    ) -> Result<TunedThresholdResult<F, R>>
    where
        R: Fn(&F, &Matrix) -> Result<Vector>,
    {
        let labels = binary_labels(x, y, self.pos_label)?;
        if self.thresholds.is_empty() || self.thresholds.iter().any(|t| !t.is_finite()) {
            return Err("expected a nonempty finite threshold grid");
        }
        let mut candidates: Vec<_> = self
            .thresholds
            .iter()
            .map(|_| CandidateResult::new(self.splits.len()))
            .collect();
        cross_fit(x, y, &self.splits, 2, &fit, |model, test, actual, _| {
            let scores = response(&model, test)?;
            validate_scores(&scores, test.nrows())?;
            for (&threshold, candidate) in self.thresholds.iter().zip(&mut candidates) {
                let predicted = classify(&scores, threshold, labels);
                candidate.record(score(actual, &predicted)?)?;
            }
            Ok(())
        })?;
        let mut best_index = best_candidate(&mut candidates, self.direction)?;
        let validation_counts: Vec<_> = self.splits.iter().map(|s| s.test.len()).collect();
        let mut selection_scores: Vec<_> = candidates.iter().map(|c| c.mean_score).collect();
        if averaging == ThresholdAveraging::ValidationSize
            && !validation_counts.windows(2).all(|w| w[0] == w[1])
        {
            best_index = 0;
            for (i, candidate) in candidates.iter().enumerate() {
                let value = weighted_fold_mean(&candidate.fold_scores, Some(&validation_counts));
                if !value.is_finite() {
                    return Err("size-weighted score must be finite");
                }
                selection_scores[i] = value;
                let best = selection_scores[best_index];
                if match self.direction {
                    Direction::Minimize => value < best,
                    Direction::Maximize => value > best,
                } {
                    best_index = i;
                }
            }
        }
        Ok(TunedThresholdResult {
            candidates,
            averaging,
            selection_scores,
            validation_counts,
            best_index,
            best_estimator: FittedThresholdClassifier {
                estimator: fit(x, y)?,
                response,
                labels,
                threshold: self.thresholds[best_index],
                width: x.ncols(),
            },
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{array, metrics::native::accuracy_score};
    use std::cell::Cell;

    #[test]
    fn inclusive_margin_for_smaller_positive_label() -> Result<()> {
        let x = array![[-1.], [0.], [2.]];
        let y = array![42, 7, 7];
        let mut config = FixedThresholdClassifier::new(0.);
        config.pos_label = Some(7);
        let model = config.fit(&x, &y, |_, _| Ok(()), |_, x| Ok(x.column(0).to_owned()))?;
        assert_eq!(model.predict(&x)?, y);
        config.pos_label = Some(1);
        assert!(
            config
                .fit(&x, &y, |_, _| Ok(()), |_, _| Ok(array![]))
                .is_err()
        );
        Ok(())
    }

    #[test]
    fn one_fit_per_fold_equal_weight_and_first_tie() -> Result<()> {
        let x = array![[0.1], [0.8], [0.2], [0.4], [0.6], [0.9]];
        let y = array![5, 9, 5, 9, 5, 9];
        let mut config = TunedThresholdClassifierCV::new(
            vec![0.8, 0.3, 0.1, 0.5],
            Direction::Maximize,
            vec![
                Split {
                    train: vec![2, 3, 4, 5],
                    test: vec![0, 1],
                },
                Split {
                    train: vec![0, 1],
                    test: vec![2, 3, 4, 5],
                },
            ],
        );
        let calls = Cell::new(0);
        let fit = |train: &Matrix, _: &Labels| {
            calls.set(calls.get() + 1);
            Ok(train.column(0).to_vec())
        };
        let response = |train: &Vec<f64>, test: &Matrix| {
            if train.len() < y.len() {
                assert!(test.iter().all(|v| !train.contains(v)));
            }
            Ok(test.column(0).to_owned())
        };
        let model = config.fit(&x, &y, fit, response, accuracy_score)?;
        assert_eq!(calls.get(), 3);
        assert_eq!(model.best_estimator.estimator.len(), 6);
        assert_eq!(model.candidates[0].fold_scores, [1., 0.75]);
        assert_eq!(model.candidates[1].mean_score, 0.875);
        assert_eq!(model.best_threshold(), 0.8);
        assert_eq!(model.predict(&x)?, array![5, 9, 5, 5, 5, 9]);
        config.direction = Direction::Minimize;
        let worst = config.fit(&x, &y, fit, response, accuracy_score)?;
        assert_eq!(worst.best_threshold(), 0.1);
        assert!(
            config
                .fit(&x, &y, fit, response, |_, _| Ok(f64::NAN))
                .is_err()
        );
        config.splits[0].train.push(1);
        assert!(config.fit(&x, &y, fit, response, accuracy_score).is_err());
        Ok(())
    }
}
