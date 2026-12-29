//! Weighted thresholds. Keep the integer reductions for unweighted rankings.
use crate::{
    Labels, Result, Vector,
    sample_weight::{self, Rules},
};

/// Cumulative counts for predicting class 1 at or above each observed score.
/// The final entries are the negative and positive class totals, respectively.
#[derive(Clone, Debug, PartialEq)]
pub struct BinaryThresholdCounts {
    /// Distinct scores in descending order, excluding zero-weight rows.
    pub thresholds: Vector,
    pub false_positives: Vector,
    pub true_positives: Vector,
}

/// Confusion counts at all observed cutoffs. `selected` contains the
/// thresholds, false positives and true positives in descending score order.
#[derive(Clone, Debug, PartialEq)]
pub struct BinaryConfusionCounts {
    pub selected: BinaryThresholdCounts,
    pub true_negatives: Vector,
    pub false_negatives: Vector,
}

/// Count the rows on both sides of each binary threshold, with the input
/// rules of [`binary_threshold_counts`]. Accumulating the rejected rows in
/// reverse order preserves a small miss even when two large selected masses
/// round to the same value. This requires one sort and O(n) space.
///
/// ```
/// use sklearn_rust::{array, metrics::binary_confusion_at_thresholds};
/// let counts = binary_confusion_at_thresholds(
///     &array![0, 1, 1], &array![1., 3., 2.], Some(&array![1., 2f64.powi(53), 1.]),
/// )?;
/// assert_eq!(counts.selected.thresholds, array![3., 2., 1.]);
/// assert_eq!(counts.false_negatives, array![1., 0., 0.]);
/// # Ok::<_, sklearn_rust::Error>(())
/// ```
pub fn binary_confusion_at_thresholds(
    actual: &Labels,
    scores: &Vector,
    weights: Option<&Vector>,
) -> Result<BinaryConfusionCounts> {
    let (selected, order) = sweep(actual, scores, weights)?;
    let n = selected.thresholds.len();
    let mut tn = Vector::zeros(n);
    let mut misses = Vector::zeros(n);
    let mut count = [0.; 2];
    let groups = order.chunk_by(|&i, &j| scores[i] == scores[j]);
    for (j, group) in (0..n).rev().zip(groups.rev()) {
        // At this cutoff the entire tie is selected, so copy first.
        tn[j] = count[0];
        misses[j] = count[1];
        for &i in group {
            count[actual[i]] += weights.map_or(1., |w| w[i]);
        }
    }
    if tn.iter().chain(&misses).any(|v| !v.is_finite()) {
        return Err("threshold count overflow");
    }
    Ok(BinaryConfusionCounts {
        selected,
        true_negatives: tn,
        false_negatives: misses,
    })
}

/// Sweep finite scores for 0/1 labels in O(n log n) time and O(n) space.
/// Weights must be nonnegative with positive, finite total mass. Unlike
/// ROC AUC, the counts are defined even if only one class has mass.
pub fn binary_threshold_counts(
    actual: &Labels,
    scores: &Vector,
    weights: Option<&Vector>,
) -> Result<BinaryThresholdCounts> {
    Ok(sweep(actual, scores, weights)?.0)
}

fn sweep(
    actual: &Labels,
    scores: &Vector,
    weights: Option<&Vector>,
) -> Result<(BinaryThresholdCounts, Vec<usize>)> {
    super::average_precision::validate(actual, scores)?;
    sample_weight::check(weights, actual.len(), Rules::FINITE_MASS)?;
    let weight = |i: usize| weights.map_or(1., |w| w[i]);
    let mut order: Vec<_> = (0..actual.len()).filter(|&i| weight(i) > 0.).collect();
    // Preserve input order within ties, including +/-0. Rounding in weighted
    // cumulative sums can affect which points lie on a straight segment.
    order.sort_by(|&i, &j| scores[j].partial_cmp(&scores[i]).unwrap());
    let (mut thresholds, mut fp, mut tp) = (Vec::new(), Vec::new(), Vec::new());
    let mut count = [0.; 2];
    for group in order.chunk_by(|&i, &j| scores[i] == scores[j]) {
        for &i in group {
            count[actual[i]] += weight(i);
        }
        thresholds.push(scores[group[group.len() - 1]]);
        fp.push(count[0]);
        tp.push(count[1]);
    }
    if !count[0].is_finite() || !count[1].is_finite() {
        return Err("threshold count overflow");
    }
    let selected = BinaryThresholdCounts {
        thresholds: thresholds.into(),
        false_positives: fp.into(),
        true_positives: tp.into(),
    };
    Ok((selected, order))
}

struct Ranking {
    rows: Vec<(f64, usize, f64)>,
    scale: [f64; 2],
}

impl Ranking {
    fn new(
        actual: &Labels,
        scores: &Vector,
        weights: Option<&Vector>,
        positive: usize,
    ) -> Result<Self> {
        sample_weight::check(weights, actual.len(), Rules::POSITIVE)?;
        let mut rows = Vec::with_capacity(actual.len());
        let mut scale = [0_f64; 2];
        for (i, (&label, &score)) in actual.iter().zip(scores).enumerate() {
            let weight = weights.map_or(1., |w| w[i]);
            if weight > 0. {
                let class = usize::from(label == positive);
                scale[class] = scale[class].max(weight);
                rows.push((score, class, weight));
            }
        }
        rows.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
        Ok(Self { rows, scale })
    }

    fn thresholds(&self) -> impl Iterator<Item = &[(f64, usize, f64)]> {
        // Signed zeros sort next to each other and belong to the same tie.
        self.rows.chunk_by(|a, b| a.0 == b.0)
    }

    fn for_auc(actual: &Labels, scores: &Vector, weights: Option<&Vector>) -> Result<Self> {
        let positive = super::binary_ranking::auc_positive(actual, scores)?;
        let ranking = Self::new(actual, scores, weights, positive)?;
        if ranking.scale.contains(&0.) {
            return Err("ROC AUC requires positive weight in both classes");
        }
        Ok(ranking)
    }

    // Class-wise scaling cancels in the rates and avoids overflowing a
    // total or losing every member of a much lighter class.
    fn roc_steps(&self) -> impl Iterator<Item = [f64; 2]> {
        self.thresholds().map(|group| {
            let mut mass = [0.; 2];
            for &(_, class, weight) in group {
                mass[class] += weight / self.scale[class];
            }
            mass
        })
    }
}

/// Non-interpolated average precision for 0/1 labels and finite scores.
/// Weights must be finite, nonnegative and not all zero. Returns zero
/// when label 1 has no mass. Ties enter together, including signed zeros.
pub fn average_precision_score_with_sample_weight(
    actual: &Labels,
    scores: &Vector,
    weights: &Vector,
) -> Result<f64> {
    super::average_precision::validate(actual, scores)?;
    let ranking = Ranking::new(actual, scores, Some(weights), 1)?;
    if ranking.scale[1] == 0. {
        return Ok(0.);
    }
    let (mut weighted, mut positives) = (0., 0.);
    let mut selected = [0.; 2];
    let mut scale = 0.;
    for group in ranking.thresholds() {
        let mut added = 0.;
        for &(_, class, weight) in group {
            // Precision needs a common scale, but only for the rows seen
            // so far: a huge low-scoring negative cannot erase an early hit.
            if weight > scale {
                selected = selected.map(|v| v * (scale / weight));
                scale = weight;
            }
            selected[class] += weight / scale;
            if class == 1 {
                added += weight / ranking.scale[1];
            }
        }
        positives += added;
        weighted += added * (selected[1] / (selected[0] + selected[1]));
    }
    Ok(weighted / positives)
}

/// Probability that a draw from the higher label outranks a draw from
/// the lower one, with half credit for ties. Both classes require positive
/// mass. Individual weights must be finite and nonnegative.
pub fn roc_auc_score_with_sample_weight(
    actual: &Labels,
    scores: &Vector,
    weights: &Vector,
) -> Result<f64> {
    let ranking = Ranking::for_auc(actual, scores, Some(weights))?;
    let (mut wins, mut negatives, mut positives) = (0., 0., 0.);
    for [fp, tp] in ranking.roc_steps() {
        wins += fp * (positives + 0.5 * tp);
        positives += tp;
        negatives += fp;
    }
    Ok((wins / (positives * negatives)).min(1.))
}

/// Standardized binary ROC area through `max_fpr` in (0, 1]. The larger
/// label is positive. A diagonal ROC scores 0.5 and a perfect one scores 1.
/// A boundary inside a tie group interpolates between its two endpoints.
pub fn partial_roc_auc_score(
    actual: &Labels,
    scores: &Vector,
    weights: Option<&Vector>,
    max_fpr: f64,
) -> Result<f64> {
    if !(max_fpr > 0. && max_fpr <= 1.) {
        return Err("max_fpr must be in (0, 1]");
    }
    if max_fpr == 1. {
        return match weights {
            Some(w) => roc_auc_score_with_sample_weight(actual, scores, w),
            None => super::native::roc_auc_score(actual, scores),
        };
    }
    let ranking = Ranking::for_auc(actual, scores, weights)?;
    let [negatives, positives] = ranking
        .roc_steps()
        .fold([0.; 2], |[n, p], [fp, tp]| [n + fp, p + tp]);
    // Integrate on a unit-width axis. Even the smallest positive budget
    // survives because each class has at least one unit of scaled mass.
    let limit = negatives * max_fpr;
    let (mut fp, mut tp, mut area) = (0., 0., 0.);
    for [dx, dy] in ranking.roc_steps() {
        if dx > 0. {
            let end = (fp + dx).min(limit);
            let fraction = ((limit - fp) / dx).min(1.);
            area += (end / limit - fp / limit) * ((tp + 0.5 * fraction * dy) / positives);
            if end == limit {
                break;
            }
            fp = end;
        }
        tp += dy;
    }
    // McClish correction after dividing both areas by max_fpr.
    let chance = 0.5 * max_fpr;
    Ok(0.5 * (1. + (area.min(1.) - chance) / (1. - chance)))
}
