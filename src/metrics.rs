//! Pairwise kernels, classification and regression scores. Native scores and
//! streaming summaries have the same signatures with or without `full`.
//! Select `metrics::backend` for FerroLearn's averaging and scoring options.
mod area;
mod auc_transitions;
mod average_precision;
mod average_precision_bootstrap;
mod balanced_bootstrap;
mod batch_errors;
mod binary_calibration;
mod binary_log_loss;
mod binary_loss_bootstrap;
mod binary_ranking;
mod class_scores;
mod classification_stats;
mod cluster_bootstrap;
mod decision_cost;
pub(crate) mod deviance;
mod error_tail;
mod group_auc;
mod group_reweighting;
mod grouped_shares;
mod kappa;
mod log_error;
mod loss_omissions;
mod matthews;
mod paired_rate_bootstrap;
pub mod pairwise;
mod prediction_transitions;
mod probability;
mod regression_bootstrap;
mod regression_stats;
mod rolling_error_rank;
mod sign_flip;
mod top_k;
mod weighted_ranking;
#[cfg(feature = "full")]
pub use ferrolearn_metrics::{
    self as backend, classification, clustering, ranking, regression, scorer,
};
pub use native::*;

pub mod native {
    pub use super::area::auc;
    pub use super::auc_transitions::{AucTransitions, roc_auc_transitions};
    pub use super::average_precision::average_precision_score;
    pub use super::average_precision_bootstrap::{
        AveragePrecisionBootstrapReport, PairedAveragePrecisionBootstrap,
    };
    pub use super::balanced_bootstrap::{
        BalancedAccuracyBootstrapReport, MacroF1BootstrapReport, PairedBalancedAccuracyBootstrap,
        PairedMacroF1Bootstrap,
    };
    use super::batch_errors::Loss;
    pub use super::binary_calibration::{
        BinaryCalibration, BrierDecomposition, CalibrationBins, ReliabilityBin, brier_score_loss,
        expected_calibration_error,
    };
    pub use super::binary_log_loss::{BinaryLogLoss, binary_log_loss};
    pub use super::binary_loss_bootstrap::{
        BinaryLossBootstrapReport, BinaryLossChange, PairedBinaryLossBootstrap,
    };
    pub use super::binary_ranking::{BinaryThreshold, DiscreteBinaryRanking};
    pub use super::class_scores::{ClassScore, precision_recall_fscore_support};
    pub use super::classification_stats::ClassificationStats;
    pub use super::cluster_bootstrap::{
        AucBootstrapReport, AucDrawTable, AucGroupPair, AucMixTable, AucPairPartition,
        PairedAucBootstrap, PairedAucDecomposition, group_bootstrap_draws,
    };
    pub use super::decision_cost::{
        DecisionCostCutoff, DecisionCostReport, DecisionScoreOrder, ranked_decision_costs,
    };
    pub use super::deviance::{
        d2_tweedie_score, d2_tweedie_score_with_sample_weight, mean_gamma_deviance,
        mean_poisson_deviance, mean_tweedie_deviance, mean_tweedie_deviance_with_sample_weight,
    };
    pub use super::error_tail::{ErrorTail, TailComparison, squared_error_tail};
    pub use super::group_auc::{
        AucComparison, AucOmission, GroupAuc, LeaveOneGroupOutAuc, WithinGroupAuc,
        leave_one_group_out_roc_auc, within_group_roc_auc,
    };
    pub use super::group_reweighting::{GroupMeanBounds, GroupMeanEndpoint, group_mean_bounds};
    pub use super::grouped_shares::{
        GroupedPredictionShares, PredictionShares, grouped_prediction_shares,
    };
    pub use super::kappa::{KappaWeight, cohen_kappa_score};
    pub use super::log_error::{
        LogErrorStats, mean_squared_log_error, root_mean_squared_log_error,
    };
    pub use super::loss_omissions::{
        LeaveOneGroupOutLoss, LossOmission, MeanLossComparison, leave_one_group_out_loss,
    };
    pub use super::matthews::matthews_corrcoef;
    pub use super::paired_rate_bootstrap::{
        PairedStratifiedRateBootstrap, StratifiedRateBootstrapReport,
    };
    pub use super::prediction_transitions::{
        PredictionTransitions, TransitionCounts, prediction_transitions,
    };
    pub use super::probability::{ProbabilityLoss, probability_loss};
    pub use super::regression_bootstrap::{
        CrossedAxisOmission, CrossedIntersectionOmission, CrossedPairedRegressionBootstrap,
        PairedRegressionBootstrap, PartitionLosses, R2BootstrapReport, RegressionBootstrapReport,
        RegressionChange, RegressionPartition,
    };
    pub use super::regression_stats::{
        RegressionMetric, RegressionStats, explained_variance_score,
        mean_absolute_percentage_error, mean_pinball_loss, r2_score,
    };
    pub use super::rolling_error_rank::RollingErrorRank;
    pub use super::sign_flip::SignFlipReport;
    pub use super::top_k::top_k_accuracy_score;
    pub use super::weighted_ranking::{
        BinaryConfusionCounts, BinaryThresholdCounts, average_precision_score_with_sample_weight,
        binary_confusion_at_thresholds, binary_threshold_counts, partial_roc_auc_score,
        roc_auc_score_with_sample_weight,
    };
    use crate::{Labels, Result, Vector};
    use std::collections::BTreeMap;

    fn validate<T>(a: &crate::Array1<T>, b: &crate::Array1<T>) -> Result<()> {
        if a.is_empty() || a.len() != b.len() {
            return Err("expected two nonempty vectors of equal length");
        }
        Ok(())
    }

    pub fn accuracy_score(actual: &Labels, predicted: &Labels) -> Result<f64> {
        validate(actual, predicted)?;
        let hits = actual.iter().zip(predicted).filter(|(a, b)| a == b).count();
        Ok(hits as f64 / actual.len() as f64)
    }

    /// Fraction of the evaluation weight on correctly classified rows.
    /// Zero-weight rows contribute to neither sum. Require finite, nonnegative
    /// weights with finite, positive total mass.
    pub fn accuracy_score_with_sample_weight(
        actual: &Labels,
        predicted: &Labels,
        weights: &Vector,
    ) -> Result<f64> {
        validate(actual, predicted)?;
        weighted_matches(actual.iter().zip(predicted).map(|(a, b)| a == b), weights)
    }

    /// Accumulate row matches directly, including sparse multilabel comparisons.
    pub(crate) fn weighted_matches(
        matches: impl ExactSizeIterator<Item = bool>,
        weights: &Vector,
    ) -> Result<f64> {
        use crate::sample_weight::{self, Rules};
        sample_weight::check(Some(weights), matches.len(), Rules::POSITIVE)?;
        let mut mass = [0.; 2];
        for (correct, w) in matches.zip(weights) {
            mass[usize::from(correct)] += w;
        }
        let total = mass[0] + mass[1];
        if !total.is_finite() {
            return Err("sample weight overflow");
        }
        Ok(mass[1] / total)
    }

    /// Unweighted mean of recall over classes present in the actual labels.
    pub fn balanced_accuracy_score(actual: &Labels, predicted: &Labels) -> Result<f64> {
        validate(actual, predicted)?;
        let mut counts = BTreeMap::new();
        for (&a, &p) in actual.iter().zip(predicted) {
            let (hits, n) = counts.entry(a).or_insert((0usize, 0usize));
            *hits += usize::from(a == p);
            *n += 1;
        }
        Ok(counts
            .values()
            .map(|&(hits, n)| hits as f64 / n as f64)
            .sum::<f64>()
            / counts.len() as f64)
    }

    /// Binary F1 for the chosen positive class; returns zero for no positives.
    pub fn f1_score(actual: &Labels, predicted: &Labels, positive: usize) -> Result<f64> {
        validate(actual, predicted)?;
        let (mut tp, mut denom) = (0usize, 0usize);
        for (&a, &p) in actual.iter().zip(predicted) {
            denom += usize::from(a == positive) + usize::from(p == positive);
            tp += usize::from(a == positive && p == positive);
        }
        Ok(2. * tp as f64 / denom.max(1) as f64)
    }

    /// Binary ROC AUC for scores of the larger of two labels. A tie receives
    /// half credit. Both classes must be present and scores must be finite.
    /// Sorting costs O(n log n) time and O(n) space.
    pub fn roc_auc_score(actual: &Labels, scores: &Vector) -> Result<f64> {
        let hi = super::binary_ranking::auc_positive(actual, scores)?;
        let mut ranked: Vec<_> = scores.iter().copied().zip(actual.iter().copied()).collect();
        ranked.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        let groups = ranked.chunk_by(|a, b| a.0 == b.0).map(|group| {
            let positives = group.iter().filter(|(_, y)| *y == hi).count();
            [group.len() - positives, positives]
        });
        super::binary_ranking::roc_auc_from_counts(actual.len(), groups)
    }

    /// Mean absolute residual. Returns an error if the mean overflows `f64`.
    pub fn mean_absolute_error(actual: &Vector, predicted: &Vector) -> Result<f64> {
        validate(actual, predicted)?;
        Loss::Mae.score(actual, predicted)
    }

    /// Mean squared residual. The mean can round to zero or return an overflow
    /// error even when [`root_mean_squared_error`] is finite and nonzero.
    pub fn mean_squared_error(actual: &Vector, predicted: &Vector) -> Result<f64> {
        validate(actual, predicted)?;
        Loss::Mse.score(actual, predicted)
    }

    /// Root mean squared residual. Only the root needs to fit in `f64`.
    pub fn root_mean_squared_error(actual: &Vector, predicted: &Vector) -> Result<f64> {
        validate(actual, predicted)?;
        Loss::Rmse.score(actual, predicted)
    }
}
