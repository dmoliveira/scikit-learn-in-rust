//! Single-label classification. Store the three margins needed for each
//! one-vs-rest score, independent of the largest class ID.
use crate::{
    Labels, Result, Vector,
    sample_weight::{self, Rules},
};
use libm::{frexp, scalbn};
use std::collections::BTreeMap;

/// Undefined ratios are NaN. Support is the actual mass of the selected class.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClassScore {
    pub precision: f64,
    pub recall: f64,
    pub f_score: f64,
    pub support: f64,
}

#[derive(Clone, Copy, Default)]
struct Mass {
    actual: f64,
    predicted: f64,
    correct: f64,
}

impl Mass {
    fn score(self, beta: f64) -> ClassScore {
        let precision = self.correct / self.predicted;
        let recall = self.correct / self.actual;
        let f_score = if beta == 0. {
            precision
        } else if beta.is_infinite() {
            recall
        } else if self.correct == 0. {
            // With a miss but no hit the F-score is zero, even if one of
            // precision and recall is undefined.
            if self.actual == 0. && self.predicted == 0. {
                f64::NAN
            } else {
                0.
            }
        } else if self.correct == self.predicted && self.correct == self.actual {
            1.
        } else {
            // Keep both multipliers <= 1, even for a very large beta.
            let (a, b, r) = if beta <= 1. {
                (self.predicted, self.actual, beta)
            } else {
                (self.actual, self.predicted, 1. / beta)
            };
            // Multiply b first: r² can underflow while r² b is substantial.
            let weighted = r * (r * b);
            let factor = 1. + r * r;
            let denom = a + weighted;
            if self.correct.is_subnormal() || denom.is_infinite() {
                // Form a + r² b in common binary units. Even r * b can
                // round to zero for a rare class. Scale the quotient last
                // so that a tiny numerator survives a large denominator.
                let (m, i) = frexp(r);
                let (n, j) = frexp(b);
                let (hits, k) = frexp(self.correct);
                let exponent = frexp(a).1.max(j + 2 * i);
                let total = scalbn(a, -exponent) + scalbn(m * m * n, j + 2 * i - exponent);
                scalbn(factor * hits / total, k - exponent)
            } else {
                (factor * self.correct) / denom
            }
        };
        ClassScore {
            precision,
            recall,
            f_score,
            support: self.actual,
        }
    }
}

/// Precision, recall, F-beta and support in the supplied label order.
/// All observations count, including false positives or negatives whose
/// other label is outside `labels`. Micro mode pools the selected counts
/// before division and returns a single result. Beta may range from zero
/// (precision) to positive infinity (recall).
///
/// Weights must be finite and nonnegative with finite total mass. A missing
/// label or one with zero mass has zero support. Undefined ratios are NaN
/// so callers can choose whether to omit, warn about or replace them.
pub fn precision_recall_fscore_support(
    actual: &Labels,
    predicted: &Labels,
    labels: &Labels,
    weights: Option<&Vector>,
    beta: f64,
    micro: bool,
) -> Result<Vec<ClassScore>> {
    if actual.is_empty() || actual.len() != predicted.len() {
        return Err("expected two nonempty vectors of equal length");
    }
    if beta.is_nan() || beta < 0. {
        return Err("beta must be nonnegative");
    }
    sample_weight::check(
        weights,
        actual.len(),
        Rules {
            zero_mass: true,
            ..Rules::FINITE_MASS
        },
    )?;
    let mut counts = BTreeMap::<usize, Mass>::new();
    for (i, (&a, &p)) in actual.iter().zip(predicted).enumerate() {
        let w = weights.map_or(1., |v| v[i]);
        let m = counts.entry(a).or_default();
        m.actual += w;
        if a == p {
            m.correct += w;
            m.predicted += w;
        } else {
            counts.entry(p).or_default().predicted += w;
        }
    }
    let selected = labels
        .iter()
        .map(|k| counts.get(k).copied().unwrap_or_default());
    if !micro {
        return Ok(selected.map(|m| m.score(beta)).collect());
    }
    let mut total = Mass::default();
    for m in selected {
        total.actual += m.actual;
        total.predicted += m.predicted;
        total.correct += m.correct;
    }
    if !total.actual.is_finite() || !total.predicted.is_finite() {
        return Err("selected class mass overflow");
    }
    Ok(vec![total.score(beta)])
}
