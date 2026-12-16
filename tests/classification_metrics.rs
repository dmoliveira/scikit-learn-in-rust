use sklearn_rust::{
    Labels, Vector, array,
    metrics::native::{self, ClassificationStats},
};

#[test]
fn weighted_accuracy_counts_evaluation_mass_and_rejects_invalid_denominators() {
    use native::accuracy_score_with_sample_weight as score;
    let actual = array![17, 3, 17, 42];
    let predicted = array![17, 17, 17, 3];
    // Reverse a strided view to put mass 3 on a miss and zero on the last row.
    let mut weights = array![0., 0.5, 3., 1.5];
    weights.invert_axis(sklearn_rust::Axis(0));
    assert_eq!(score(&actual, &predicted, &weights), Ok(2. / 5.));
    assert_eq!(score(&actual, &actual, &weights), Ok(1.));
    for bad in [
        array![1., 2.],
        array![0., 0., 0., 0.],
        array![0., 3., -1., 1.],
        array![f64::NAN, 1., 1., 1.],
        array![f64::MAX, f64::MAX, 0., 0.],
    ] {
        assert!(score(&actual, &predicted, &bad).is_err());
    }
}

#[test]
fn uneven_chunks_and_shards_match_whole_vector_scores() {
    let actual = array![9, 1, 1, 9, 9, 2, 2];
    let predicted = array![9, 1, 9, 9, 1, 2, usize::MAX];
    let mut stats = ClassificationStats::from_batch(&array![9, 1], &array![9, 1]).unwrap();
    stats
        .partial_fit(&array![1, 9, 9, 2], &array![9, 9, 1, 2])
        .unwrap();
    stats
        .merge(&ClassificationStats::from_batch(&array![2], &array![usize::MAX]).unwrap())
        .unwrap();
    assert_eq!(stats.count(), 7);
    assert_eq!(stats.support(9), 3);
    assert_eq!(stats.support(usize::MAX), 0);
    assert_eq!(
        stats.accuracy(),
        native::accuracy_score(&actual, &predicted)
    );
    assert_eq!(
        stats.balanced_accuracy(),
        native::balanced_accuracy_score(&actual, &predicted)
    );
    for label in [1, 2, 9, 11, usize::MAX] {
        assert_eq!(
            stats.f1(label),
            native::f1_score(&actual, &predicted, label)
        );
    }
}

#[test]
fn auc_matches_all_pairs_including_ties_signed_zeros_and_reversed_rankings() {
    let labels = array![3, 8, 8, 3, 8, 3, 3];
    let scores = array![0., -0., 0.5, 0.5, 2., 1., -1.];
    let mut wins = 0.;
    for (&a, &x) in labels.iter().zip(&scores) {
        for (&b, &y) in labels.iter().zip(&scores) {
            if a > b {
                wins += f64::from(x > y) + 0.5 * f64::from(x == y);
            }
        }
    }
    let auc = native::roc_auc_score(&labels, &scores).unwrap();
    assert_eq!(auc, wins / 12.);
    assert_eq!(
        auc + native::roc_auc_score(&labels, &(-&scores)).unwrap(),
        1.
    );
    assert_eq!(native::roc_auc_score(&labels, &Vector::zeros(7)), Ok(0.5));
    assert!(native::roc_auc_score(&Labels::zeros(7), &scores).is_err());
    assert!(native::roc_auc_score(&array![0, 1, 2], &array![0., 1., 2.]).is_err());
    assert!(native::roc_auc_score(&array![0, 1], &array![f64::NAN, 0.]).is_err());
}

#[test]
fn failed_updates_leave_counts_intact() {
    let mut stats = ClassificationStats::default();
    assert!(stats.accuracy().is_err());
    stats.partial_fit(&array![7], &array![7]).unwrap();
    assert!(stats.partial_fit(&array![1], &array![2, 3]).is_err());
    for _ in 1..usize::BITS {
        stats.merge(&stats.clone()).unwrap();
    }
    let n = stats.count();
    assert!(stats.merge(&stats.clone()).is_err());
    assert_eq!(stats.count(), n);
    assert_eq!(stats.f1(7), Ok(1.));
}
