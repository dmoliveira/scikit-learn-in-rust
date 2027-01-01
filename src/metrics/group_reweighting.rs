use crate::{
    Result,
    binary_units::{common_unit, integer, rounded_ratio},
};
use num_bigint::BigInt;
use std::cmp::Ordering;

/// An attainable weighted mean and the weights that produce it.
#[derive(Clone, Debug, PartialEq)]
pub struct GroupMeanEndpoint {
    pub mean: f64,
    /// In input order, before normalization. Each entry is one or the ratio limit.
    pub weights: Vec<f64>,
}

/// Sensitivity of a mean paired score difference to relative group weights.
#[derive(Clone, Debug, PartialEq)]
pub struct GroupMeanBounds {
    pub equal_mean: f64,
    pub minimum: GroupMeanEndpoint,
    pub maximum: GroupMeanEndpoint,
}

/// Bound a weighted average of fixed, signed group differences.
///
/// Supply one finite candidate-minus-reference score per group. Positive
/// differences favor the candidate for higher-is-better scores; reverse the
/// subtraction for losses to keep that interpretation. Each weight may vary
/// independently in `[1, max_ratio]`, with finite `max_ratio >= 1`.
///
/// This describes sensitivity to the group mix. It does not bound a pooled
/// metric such as pooled AUC, account for sampling uncertainty, or refit a model.
/// Sorting takes O(n log n) time and the calculation uses O(n) space. Means
/// are rounded only after choosing the weights. Groups exactly at an endpoint
/// receive weight one.
///
/// ```
/// use sklearn_rust::metrics::group_mean_bounds;
/// let bounds = group_mean_bounds(&[-3., 1., 3.], 2.)?;
/// assert_eq!(bounds.equal_mean, 1. / 3.);
/// // Giving the first group twice the weight reverses the comparison.
/// assert_eq!(bounds.minimum.mean, -0.5);
/// assert_eq!(bounds.minimum.weights, [2., 1., 1.]);
/// assert_eq!(bounds.maximum.mean, 1.);
/// assert_eq!(bounds.maximum.weights, [1., 1., 2.]);
/// # Ok::<_, sklearn_rust::Error>(())
/// ```
pub fn group_mean_bounds(changes: &[f64], max_ratio: f64) -> Result<GroupMeanBounds> {
    if changes.is_empty() || !max_ratio.is_finite() || max_ratio < 1. {
        return Err("expected at least one group and a finite weight ratio >= 1");
    }
    let unit = common_unit(changes.iter().copied()).ok_or("expected finite score differences")?;
    let sum: BigInt = changes.iter().map(|&v| integer(v, unit)).sum();
    let equal_mean =
        rounded_ratio(sum.clone(), changes.len().into(), unit).ok_or("invalid equal group mean")?;
    let mut order = Vec::new();
    if max_ratio > 1. {
        order.extend(0..changes.len());
        order.sort_unstable_by(|&i, &j| changes[i].total_cmp(&changes[j]));
    }

    // Use a common integer scale for both weights. Products, accumulated
    // masses and threshold comparisons then stay exact even at f64::MAX.
    let weight_unit = common_unit([1., max_ratio]).unwrap();
    let one = integer(1., weight_unit);
    let extra = integer(max_ratio, weight_unit) - &one;
    let endpoint = |order: &[usize], improve: Ordering| -> Result<GroupMeanEndpoint> {
        let mut total = &sum * &one;
        let mut mass = &one * changes.len();
        let mut weights = vec![1.; changes.len()];
        // Adding mass moves the mean strictly toward this score. Once the
        // next score cannot improve it, neither can any later score. All
        // earlier scores are still on the improving side, at maximum weight.
        for &i in order {
            let score = integer(changes[i], unit);
            let comparison = (&score * &mass).cmp(&total);
            if comparison != improve {
                break;
            }
            weights[i] = max_ratio;
            total += score * &extra;
            mass += &extra;
        }
        let mean = rounded_ratio(total, mass, unit).ok_or("invalid weighted group mean")?;
        Ok(GroupMeanEndpoint { mean, weights })
    };
    let minimum = endpoint(&order, Ordering::Less)?;
    order.reverse();
    let maximum = endpoint(&order, Ordering::Greater)?;
    Ok(GroupMeanBounds {
        equal_mean,
        minimum,
        maximum,
    })
}
