use crate::{
    Labels, Matrix, Result, Vector, finite_matrix,
    sample_weight::{self, Rules},
};

/// Fraction of rows whose true class is in the top `k`, or the sum of
/// their nonnegative weights if `normalize` is false. Labels index columns.
///
/// For three or more classes a higher column index wins a tie. A binary
/// input has one column, for class 1: predict it strictly above 0.5 if all
/// scores are in `[0, 1]`, or strictly above zero otherwise. The threshold
/// applies to the entire matrix, including rows with zero weight.
///
/// All scores and the total weight must be finite. A zero total is allowed
/// only for unnormalized counts. Uses constant auxiliary space.
pub fn top_k_accuracy_score(
    actual: &Labels,
    scores: &Matrix,
    k: usize,
    normalize: bool,
    weights: Option<&Vector>,
) -> Result<f64> {
    let (n, p) = scores.dim();
    if scores.is_empty() || actual.len() != n || p == 2 {
        return Err("expected one score per binary label or at least three class columns");
    }
    if k == 0 || actual.iter().any(|&c| c >= p.max(2)) {
        return Err("expected positive k and a valid class index per row");
    }
    if !finite_matrix(scores.view()) {
        return Err("expected finite class scores");
    }
    sample_weight::check(
        weights,
        n,
        Rules {
            zero_mass: !normalize,
            ..Rules::FINITE_MASS
        },
    )?;
    let threshold = if p == 1 && scores.iter().all(|s| (0.0..=1.).contains(s)) {
        0.5
    } else {
        0.
    };
    let mut mass = [0.; 2];
    for (i, (&class, row)) in actual.iter().zip(scores.rows()).enumerate() {
        let hit = if k >= p.max(2) {
            true
        } else if p == 1 {
            class == usize::from(row[0] > threshold)
        } else {
            // Only the rank of the observed class matters. Once k other
            // columns precede it, no later score can put it in the list.
            let target = row[class];
            let mut ahead = 0;
            for (j, &v) in row.iter().enumerate() {
                if v > target || (v == target && j > class) {
                    ahead += 1;
                    if ahead == k {
                        break;
                    }
                }
            }
            ahead < k
        };
        mass[usize::from(hit)] += weights.map_or(1., |w| w[i]);
    }
    let total = mass[0] + mass[1];
    if !total.is_finite() {
        return Err("sample weight overflow");
    }
    Ok(if normalize { mass[1] / total } else { mass[1] })
}
