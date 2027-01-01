use sklearn_rust::{
    Result,
    metrics::{TransitionCounts, prediction_transitions},
};

#[test]
fn identical_confusion_matrices_can_hide_four_changes() -> Result<()> {
    let y = [0, 0, 1, 1, 2, 2];
    let a = [0, 1, 1, 2, 0, 1];
    let b = [1, 0, 1, 2, 1, 0];
    let confusion = |pred: [usize; 6]| {
        let mut pairs = y.into_iter().zip(pred).collect::<Vec<_>>();
        pairs.sort_unstable();
        pairs
    };
    assert_eq!(confusion(a), confusion(b));
    let report = prediction_transitions(&y, &a, &b)?;
    assert_eq!(
        report.overall,
        TransitionCounts {
            kept_correct: 1,
            same_error: 1,
            fixed: 1,
            broken: 1,
            new_error_label: 2,
        }
    );
    assert_eq!(report.by_true_label[&0].fixed, 1);
    assert_eq!(report.by_true_label[&0].broken, 1);
    assert_eq!(report.by_true_label[&1].same_error, 1);
    assert_eq!(report.by_true_label[&1].kept_correct, 1);
    assert_eq!(report.by_true_label[&2].new_error_label, 2);
    assert_eq!(report.accuracy_change, 0.);
    assert_eq!(report.balanced_accuracy_change, 0.);
    let reorder = |v: [usize; 6]| [5, 1, 3, 0, 4, 2].map(|i| v[i]);
    assert_eq!(
        prediction_transitions(&reorder(y), &reorder(a), &reorder(b))?,
        report
    );
    Ok(())
}

#[test]
fn imbalance_sparse_ids_and_swapped_estimators() -> Result<()> {
    let rare = usize::MAX;
    let y = [0, 0, 0, rare];
    let a = [7, 7, 0, rare];
    let b = [0; 4];
    let report = prediction_transitions(&y, &a, &b)?;
    assert_eq!(report.by_true_label.len(), 2);
    assert_eq!(report.by_true_label[&0].support(), 3);
    assert_eq!(report.by_true_label[&rare].support(), 1);
    assert_eq!(report.accuracy_change, 0.25);
    assert!((report.balanced_accuracy_change + 1. / 6.).abs() < 1e-15);
    let swapped = prediction_transitions(&y, &b, &a)?;
    assert_eq!(swapped.accuracy_change, -report.accuracy_change);
    assert_eq!(
        swapped.balanced_accuracy_change,
        -report.balanced_accuracy_change
    );
    for (label, counts) in report.by_true_label {
        let other = swapped.by_true_label[&label];
        assert_eq!(other.fixed, counts.broken);
        assert_eq!(other.broken, counts.fixed);
    }
    Ok(())
}

#[test]
fn all_wrong_and_unchanged_outputs() -> Result<()> {
    let y = [3; 4];
    let a = [1, 2, 1, 2];
    for (b, same) in [(a, 4), ([2, 2, 1, 1], 2)] {
        let report = prediction_transitions(&y, &a, &b)?;
        assert_eq!(report.overall.same_error, same);
        assert_eq!(report.overall.new_error_label, 4 - same);
        assert_eq!(report.overall.support(), 4);
        assert_eq!(report.overall, report.by_true_label[&3]);
        assert_eq!(report.balanced_accuracy_change, 0.);
    }
    Ok(())
}

#[test]
fn rejects_empty_and_unaligned_inputs() {
    assert!(prediction_transitions(&[], &[], &[]).is_err());
    assert!(prediction_transitions(&[], &[0], &[0]).is_err());
    assert!(prediction_transitions(&[0], &[], &[0]).is_err());
    assert!(prediction_transitions(&[0], &[0], &[0, 1]).is_err());
}
