use sklearn_rust::{
    Labels, Vector, array,
    metrics::native::{self, ClassificationStats},
};

#[test]
fn top_k_prefers_later_tied_columns_but_uses_strict_binary_thresholds() {
    use native::top_k_accuracy_score as score;
    let labels = array![0, 1, 2];
    let scores = array![[0., -0., 0.], [1., 1., 1.], [5., 6., 5.]];
    let w = array![4., 2., 1.];
    assert_eq!(score(&labels, &scores, 2, true, Some(&w)), Ok(3. / 7.));
    assert_eq!(score(&labels, &scores, 2, false, Some(&w)), Ok(3.));
    assert_eq!(score(&labels, &scores, 1, false, None), Ok(0.));
    let y = array![0, 1, 0];
    let mut binary = array![[0.5], [0.6], [0.]];
    assert_eq!(score(&y, &binary, 1, true, None), Ok(1.));
    binary[[2, 0]] = -1.;
    let weights = array![1., 1., 0.];
    assert_eq!(score(&y, &binary, 1, true, Some(&weights)), Ok(0.5));
}

#[test]
fn top_k_validates_even_perfect_shortlists_and_zero_weight_rows() {
    use native::top_k_accuracy_score as score;
    let y = array![0, 1];
    let mut scores = array![[1., 2., 3.], [3., 2., 1.]];
    let zero = Vector::zeros(2);
    assert_eq!(score(&y, &scores, 5, false, Some(&zero)), Ok(0.));
    assert!(score(&y, &scores, 5, true, Some(&zero)).is_err());
    assert!(score(&y, &scores, 0, true, None).is_err());
    assert!(score(&array![0, 3], &scores, 4, true, None).is_err());
    scores[[1, 2]] = f64::NAN;
    assert!(score(&y, &scores, 5, false, Some(&array![1., 0.])).is_err());
}

#[test]
fn kappa_uses_ordered_label_distances_and_excludes_both_sides_of_a_miss() {
    use native::{KappaWeight::*, cohen_kappa_score as kappa};
    let a = array![8, 8, 5, usize::MAX, 11, 8];
    let b = array![8, 5, usize::MAX, usize::MAX, 8, 11];
    let ids = array![5, 6, 8, usize::MAX];
    let w = array![1., 3., 2., 0., 100., 200.];
    // Retained ranks (2,2), (2,0), (0,3). The unused 6 still has a rank.
    for (mode, expected) in [(Nominal, -2. / 13.), (Linear, -0.5), (Quadratic, -0.8)] {
        let value = kappa(&a, &b, &ids, mode, Some(&w)).unwrap();
        assert!((value - expected).abs() < 1e-14);
        assert_eq!(kappa(&b, &a, &ids, mode, Some(&w)), Ok(value));
    }
    assert!(kappa(&a, &b, &array![11], Linear, None).unwrap().is_nan());
    assert!(kappa(&a, &b, &array![6], Nominal, None).is_err());
    assert!(kappa(&a, &b, &ids, Linear, Some(&array![1.])).is_err());
}

#[test]
fn kappa_keeps_rare_disagreement_when_the_dominant_rating_is_unanimous() {
    use native::{KappaWeight::*, cohen_kappa_score as kappa};
    let a = array![0, 1, 2];
    let b = array![0, 2, 1];
    let tiny = f64::from_bits(1);
    let w = array![f64::MAX, tiny, tiny];
    for (mode, expected) in [(Nominal, 0.5), (Linear, 2. / 3.), (Quadratic, 0.8)] {
        let value = kappa(&a, &b, &a, mode, Some(&w)).unwrap();
        assert!((value - expected).abs() < 1e-15);
        assert_eq!(kappa(&a, &a, &a, mode, Some(&w)), Ok(1.));
    }
}

#[test]
fn matthews_uses_all_class_margins_and_handles_constant_predictions() {
    use native::matthews_corrcoef as mcc;
    let y = array![4, 4, 4, usize::MAX, usize::MAX, 9];
    let pred = array![4, 4, 9, usize::MAX, 9, 9];
    // Four hits; actual counts 3,2,1 and predicted counts 2,1,3.
    assert_eq!(mcc(&y, &pred, None), Ok(13. / 22.));
    assert_eq!(mcc(&y, &Labels::zeros(6), None), Ok(0.));
    let w = array![1., 3., 1., 0.];
    let y = array![0, 1, 1, 0];
    let pred = array![0, 1, 0, 0];
    assert!((mcc(&y, &pred, Some(&w)).unwrap() - (3_f64 / 8.).sqrt()).abs() < 1e-15);
    assert!(mcc(&pred, &Labels::zeros(3), None).is_err());
    assert!(mcc(&y, &pred, Some(&Vector::zeros(4))).is_err());
}

#[test]
fn matthews_keeps_rare_classes_when_squares_round_away_or_overflow() {
    use native::matthews_corrcoef as mcc;
    let y = array![0, 1];
    for w in [
        array![1., 1e-200],
        array![f64::MAX, f64::MAX],
        array![f64::from_bits(1), f64::MAX],
    ] {
        assert_eq!(mcc(&y, &y, Some(&w)), Ok(1.));
        assert_eq!(mcc(&y, &array![1, 0], Some(&w)), Ok(-1.));
    }
    // Nearly all mass belongs to class 0. Swapping the other two
    // observations loses half of the limiting correlation.
    let w = array![1., 1e-20, 1e-20];
    assert_eq!(mcc(&array![0, 1, 2], &array![0, 2, 1], Some(&w)), Ok(0.5));
}

#[test]
fn selected_classes_include_cross_boundary_errors_and_pool_before_dividing() {
    use native::precision_recall_fscore_support as scores;
    let y = array![usize::MAX, 4, 4, 7, 7, 8];
    let pred = array![4, 4, 7, 7, 8, 7];
    let labels = array![7, 4, 99, usize::MAX];
    let mut w = array![0., 5., 4., 3., 2., 1.];
    w.invert_axis(sklearn_rust::Axis(0));
    let by_class = scores(&y, &pred, &labels, Some(&w), 2., false).unwrap();
    assert_eq!(by_class[0].support, 9.);
    assert_eq!(by_class[0].precision, 4. / 7.);
    assert_eq!(by_class[0].recall, 4. / 9.);
    assert_eq!(by_class[0].f_score, 20. / 43.);
    assert_eq!(by_class[1].f_score, 10. / 23.);
    assert!(by_class[2].f_score.is_nan());
    assert!(by_class[3].precision.is_nan());
    assert_eq!(by_class[3].f_score, 0.);
    let pooled = scores(&y, &pred, &array![7, 4], Some(&w), 1., true).unwrap();
    assert_eq!(pooled.len(), 1);
    assert_eq!(pooled[0].precision, 6. / 10.);
    assert_eq!(pooled[0].recall, 6. / 14.);
    assert_eq!(pooled[0].f_score, 0.5);
}

#[test]
fn fractional_beta_keeps_subnormal_class_counts_in_proportion() {
    use native::precision_recall_fscore_support as scores;
    let y = array![0, 1, 1];
    for units in [1, 2, 3, 7, 31, 1 << 51] {
        let w = f64::from_bits(units);
        for beta in [0., 0.125, 0.5, 0.9, 1., 1.5, 2., 8., f64::INFINITY] {
            for micro in [false, true] {
                let score = |p, z| {
                    scores(&y, p, &array![1], Some(&array![1., w, z]), beta, micro).unwrap()[0]
                };
                let perfect = score(&y, 0.);
                assert_eq!(perfect.support, w);
                assert!((perfect.f_score - 1.).abs() <= 2e-15);
                let missed = score(&array![0, 1, 0], w);
                let expected = if beta.is_infinite() {
                    0.5
                } else {
                    (1. + beta * beta) / (1. + 2. * beta * beta)
                };
                assert!((missed.f_score - expected).abs() <= 2e-15);
                for s in [missed, perfect] {
                    assert!((0.0..=1.).contains(&s.f_score));
                }
            }
        }
    }
}

#[test]
fn class_ratios_allow_empty_support_and_extreme_weights() {
    use native::precision_recall_fscore_support as scores;
    let y = array![2, 2, 3];
    let pred = array![2, 3, 3];
    let labels = array![2, 3];
    for beta in [0., 1., f64::MAX, f64::INFINITY] {
        for weight in [f64::from_bits(1), f64::MAX] {
            let rows = scores(
                &y,
                &pred,
                &labels,
                Some(&array![weight, 0., 0.]),
                beta,
                false,
            )
            .unwrap();
            assert_eq!(rows[0].f_score, 1.);
            assert!(rows[1].precision.is_nan() && rows[1].recall.is_nan());
        }
    }
    assert_eq!(
        scores(&y, &pred, &labels, None, 0., false).unwrap()[0].f_score,
        1.
    );
    assert_eq!(
        scores(&y, &pred, &labels, None, f64::INFINITY, false).unwrap()[0].f_score,
        0.5
    );
    let w = array![1e-200, 1e200, 0.];
    let rows = scores(&y, &pred, &labels, Some(&w), 1e-200, false).unwrap();
    assert_eq!(rows[0].f_score, 0.5);
    for bad in [array![1.], array![1., 2., f64::NAN], array![0., 0., -1.]] {
        assert!(scores(&y, &pred, &labels, Some(&bad), 1., false).is_err());
    }
}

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
fn trapezoidal_area_keeps_signed_contrasts_in_either_direction() {
    use native::auc;
    for step in [1., -1.] {
        let x = array![0., 1., 1., 2., 2., 3.] * step;
        for large in [2f64.powi(54), 2f64.powi(600), f64::MAX] {
            for value in [1., -1., 0., 2f64.powi(-500)] {
                let mut y = array![large, large, -large, -large, value, value];
                assert_eq!(auc(&x, &y), Ok(value));
                y.invert_axis(sklearn_rust::Axis(0));
                assert_eq!(auc(&x, &y), Ok(value));
            }
        }
    }
    let tiny = f64::from_bits(1);
    assert_eq!(auc(&array![0., 2.], &array![tiny, 0.]), Ok(tiny));
    assert_eq!(auc(&array![0., 1., 2.], &array![0., 1., 1.]), Ok(1.5));
    assert!(auc(&array![0., 1., 0.], &Vector::ones(3)).is_err());
    assert!(auc(&array![1.], &array![1.]).is_err());
    assert!(auc(&array![0., 1.], &array![1., f64::NAN]).is_err());
    assert!(auc(&array![0., 1.], &array![1.]).is_err());
}

#[test]
fn threshold_tails_keep_small_misses_and_true_negatives() {
    use native::{binary_confusion_at_thresholds, binary_threshold_counts};
    for class in [0, 1] {
        for power in [52, 53, 64] {
            for reverse in [false, true] {
                let mut y = array![1 - class, class, class, class, class];
                let mut scores = array![1., 3., 2., 2., 4.];
                let mut w = array![1., 2f64.powi(power), 0.25, 0.75, 0.];
                if reverse {
                    y.invert_axis(sklearn_rust::Axis(0));
                    scores.invert_axis(sklearn_rust::Axis(0));
                    w.invert_axis(sklearn_rust::Axis(0));
                }
                let counts = binary_confusion_at_thresholds(&y, &scores, Some(&w)).unwrap();
                assert_eq!(
                    counts.selected,
                    binary_threshold_counts(&y, &scores, Some(&w)).unwrap()
                );
                assert_eq!(counts.selected.thresholds, array![3., 2., 1.]);
                for (i, &cut) in counts.selected.thresholds.iter().enumerate() {
                    let mass = |label, selected| {
                        (0..y.len())
                            .filter(|&j| y[j] == label && (scores[j] >= cut) == selected)
                            .map(|j| w[j])
                            .sum::<f64>()
                    };
                    assert_eq!(counts.true_negatives[i], mass(0, false));
                    assert_eq!(counts.false_negatives[i], mass(1, false));
                    assert_eq!(counts.selected.false_positives[i], mass(0, true));
                    assert_eq!(counts.selected.true_positives[i], mass(1, true));
                }
            }
        }
    }
    let y = array![0, 1, 1];
    let scores = array![0., -0., 3.];
    let counts = binary_confusion_at_thresholds(&y, &scores, None).unwrap();
    assert_eq!(counts.true_negatives, array![1., 0.]);
    assert_eq!(counts.false_negatives, array![1., 0.]);
    assert!(binary_confusion_at_thresholds(&y, &scores, Some(&Vector::zeros(3))).is_err());
}

#[test]
fn threshold_counts_match_direct_decisions_including_ties_and_zero_mass() {
    use native::binary_threshold_counts;
    let y = array![1, 0, 0, 1, 1, 0, 0];
    let scores = array![0., 2., -1., 2., 10., -0., -1.];
    let w = array![2., 1.5, 0., 3., 0., 0.5, 4.];
    for weights in [None, Some(&w)] {
        let curve = binary_threshold_counts(&y, &scores, weights).unwrap();
        let expected = if weights.is_some() {
            array![2., 0., -1.]
        } else {
            array![10., 2., 0., -1.]
        };
        assert_eq!(curve.thresholds, expected);
        for (i, &cut) in expected.iter().enumerate() {
            let mass = |class| {
                (0..y.len())
                    .filter(|&j| y[j] == class && scores[j] >= cut)
                    .map(|j| weights.map_or(1., |v| v[j]))
                    .sum::<f64>()
            };
            assert_eq!(curve.false_positives[i], mass(0));
            assert_eq!(curve.true_positives[i], mass(1));
        }
    }
    let only = binary_threshold_counts(&Labels::ones(7), &scores, Some(&w)).unwrap();
    assert_eq!(only.true_positives, array![4.5, 7., 11.]);
    assert_eq!(only.false_positives, Vector::zeros(3));
    for bad in [
        Vector::zeros(7),
        Vector::ones(6),
        Vector::from_elem(7, f64::MAX),
    ] {
        assert!(binary_threshold_counts(&y, &scores, Some(&bad)).is_err());
    }
    let mut invalid = scores;
    invalid[4] = f64::NAN;
    assert!(binary_threshold_counts(&y, &invalid, Some(&w)).is_err());
}

#[test]
fn weighted_rankings_match_replication_with_ties_and_ignored_rows() {
    use native::{
        average_precision_score_with_sample_weight as ap, roc_auc_score_with_sample_weight as auc,
    };
    let y = array![0, 1, 1, 0, 1, 0];
    let scores = array![2., 1., -0., 0., 0., -3.];
    let labels = y.mapv(|v| if v == 0 { 7 } else { usize::MAX });
    for mut pattern in 1..3_usize.pow(6) {
        let w = Vector::from_shape_fn(6, |_| {
            let count = [0., 1., 3.][pattern % 3];
            pattern /= 3;
            count
        });
        let ids: Vec<_> = (0..6)
            .flat_map(|i| std::iter::repeat_n(i, w[i] as usize))
            .collect();
        let expanded = Labels::from_iter(ids.iter().map(|&i| y[i]));
        let ranked = Vector::from_iter(ids.iter().map(|&i| scores[i]));
        let expected = native::average_precision_score(&expanded, &ranked).unwrap();
        assert!((ap(&y, &scores, &w).unwrap() - expected).abs() < 1e-15);
        let actual = auc(&labels, &scores, &w);
        if let Ok(expected) = native::roc_auc_score(&expanded, &ranked) {
            assert!((actual.unwrap() - expected).abs() < 1e-15);
        } else {
            assert!(actual.is_err());
        }
    }
}

#[test]
fn partial_roc_interpolates_a_tie_and_preserves_full_area() {
    use native::partial_roc_auc_score as partial;
    let y = array![99, 99, 4, 4];
    let scores = array![2., -0., 0., -1.];
    // ROC vertices: (0, 0), (0, 1/2), (1/2, 1), (1, 1).
    let tiny = f64::from_bits(1);
    let extreme = array![tiny, tiny, f64::MAX, f64::MAX];
    for w in [None, Some(&extreme)] {
        for (limit, expected) in [(0.25, 11. / 14.), (0.5, 5. / 6.), (0.75, 13. / 15.)] {
            assert!((partial(&y, &scores, w, limit).unwrap() - expected).abs() < 1e-15);
        }
        assert_eq!(
            partial(&y, &scores, w, 1.),
            native::roc_auc_score(&y, &scores)
        );
        assert_eq!(partial(&y, &Vector::zeros(4), w, 0.3), Ok(0.5));
        assert_eq!(partial(&y, &array![1., 1., 0., 0.], w, tiny), Ok(1.));
    }
    for limit in [0., -1., 1.01, f64::INFINITY, f64::NAN] {
        assert!(partial(&y, &scores, None, limit).is_err());
    }
    assert!(partial(&y, &scores, Some(&array![0., 0., 1., 2.]), 0.1).is_err());
}

#[test]
fn extreme_weights_preserve_early_precision_and_cross_class_pairs() {
    use native::{
        average_precision_score_with_sample_weight as ap, roc_auc_score_with_sample_weight as auc,
    };
    let labels = array![1, 0, 1, 0];
    let scores = array![2., 1., 1., 0.];
    let tiny = f64::from_bits(1);
    let huge = f64::MAX;
    for w in [
        array![tiny, tiny, tiny, tiny],
        array![huge, huge, huge, huge],
        array![tiny, tiny, tiny, huge],
    ] {
        assert!((ap(&labels, &scores, &w).unwrap() - 5. / 6.).abs() < 1e-15);
    }
    for w in [
        array![tiny, huge, tiny, huge],
        array![huge, tiny, huge, tiny],
    ] {
        assert_eq!(auc(&labels, &scores, &w), Ok(0.875));
    }
    for w in [
        Vector::zeros(4),
        Vector::ones(3),
        array![1., -1., 1., 1.],
        array![1., f64::NAN, 1., 1.],
        array![1., 1., 1., f64::INFINITY],
    ] {
        assert!(ap(&labels, &scores, &w).is_err());
        assert!(auc(&labels, &scores, &w).is_err());
    }
    let w = array![1., 0., 1., 1.];
    let bad = array![2., f64::NAN, 1., 0.];
    assert!(ap(&labels, &bad, &w).is_err());
    assert!(auc(&labels, &bad, &w).is_err());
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
