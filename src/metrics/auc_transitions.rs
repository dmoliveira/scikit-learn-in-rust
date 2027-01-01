use super::binary_ranking::auc_positive_view;
use crate::Result;

/// Joint ranking outcomes for all positive-negative pairs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AucTransitions {
    pub positives: usize,
    pub negatives: usize,
    /// Reference rows and candidate columns, each ordered wrong, tied, correct.
    pub counts: [[u128; 3]; 3],
}

// One-based Fenwick tree of negative rows already visited in reference order.
fn prefix(tree: &[usize], mut end: usize) -> usize {
    let mut sum = 0;
    while end > 0 {
        sum += tree[end];
        end &= end - 1;
    }
    sum
}

/// Compare two rankings on the same observations. The larger of exactly two
/// labels is positive. Both score slices must be finite. Signed zeros tie.
///
/// Each correct ranking earns one point, each tie half a point. Sum by row
/// or column and divide the resulting credit by the number of pairs to
/// recover reference or candidate AUC. These are descriptive counts: pairs
/// sharing observations are dependent, so this is not a significance test.
///
/// Uses O(n log n) time and O(n) scratch space, without storing the pairs.
///
/// ```
/// use sklearn_rust::metrics::roc_auc_transitions;
/// let changes = roc_auc_transitions(&[1, 1, 0, 0], &[1., 3., 0., 2.], &[3., 1., 0., 2.])?;
/// // Both AUCs are 0.75: one correction offsets one loss.
/// assert_eq!(changes.counts, [[0, 0, 1], [0, 0, 0], [1, 0, 2]]);
/// # Ok::<_, sklearn_rust::Error>(())
/// ```
pub fn roc_auc_transitions(
    actual: &[usize],
    reference: &[f64],
    candidate: &[f64],
) -> Result<AucTransitions> {
    let positive = auc_positive_view(actual.into(), reference.into())?;
    if candidate.len() != actual.len() {
        return Err("expected one score per nonempty observation");
    }
    if candidate.iter().any(|v| !v.is_finite()) {
        return Err("ROC AUC requires finite scores");
    }
    let mut negatives: Vec<_> = candidate
        .iter()
        .zip(actual)
        .filter_map(|(&s, &y)| (y != positive).then_some(s))
        .collect();
    negatives.sort_unstable_by(f64::total_cmp);
    let n = negatives.len();
    let mut tree = vec![0usize; n + 1];
    let mut order: Vec<_> = (0..actual.len()).collect();
    // Within a reference tie put negatives first, sorted by candidate score.
    // Numeric comparison keeps the two signed zeros in one block.
    order.sort_unstable_by(|&i, &j| {
        reference[i]
            .partial_cmp(&reference[j])
            .expect("finite reference scores")
            .then_with(|| actual[i].cmp(&actual[j]))
            .then_with(|| candidate[i].total_cmp(&candidate[j]))
    });
    let mut seen = 0;
    let mut counts = [[0u128; 3]; 3];
    for block in order.chunk_by(|&i, &j| reference[i] == reference[j]) {
        let (ties, positives) = block.split_at(block.partition_point(|&i| actual[i] != positive));
        for &i in positives {
            let score = candidate[i];
            let lo = negatives.partition_point(|&s| s < score);
            let hi = negatives.partition_point(|&s| s <= score);
            let less = prefix(&tree, lo);
            let through = prefix(&tree, hi);
            let tie_lo = ties.partition_point(|&j| candidate[j] < score);
            let tie_hi = ties.partition_point(|&j| candidate[j] <= score);
            let all = [n - hi, hi - lo, lo];
            let equal = [ties.len() - tie_hi, tie_hi - tie_lo, tie_lo];
            let below = [seen - through, through - less, less];
            // Each partial sum is bounded by positives * negatives, which
            // fits in u128 for any two usize counts on 32- and 64-bit targets.
            for j in 0..3 {
                counts[0][j] += (all[j] - below[j] - equal[j]) as u128;
                counts[1][j] += equal[j] as u128;
                counts[2][j] += below[j] as u128;
            }
        }
        // Delay insertion until all tied positives have been counted.
        for &i in ties {
            let mut j = 1 + negatives.partition_point(|&s| s < candidate[i]);
            while j <= n {
                tree[j] += 1;
                j += 1usize << j.trailing_zeros();
            }
        }
        seen += ties.len();
    }
    Ok(AucTransitions {
        positives: actual.len() - n,
        negatives: n,
        counts,
    })
}
