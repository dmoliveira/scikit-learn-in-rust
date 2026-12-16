use sklearn_rust::{
    Axis, Labels, Matrix, Result, Vector, array,
    feature_selection::{RFE, RFECV, SelectFromModel, SequentialFeatureSelector},
};

#[test]
fn elimination_ranking_ties_and_transform() -> Result<()> {
    let x = array![[1., 2., 3., 4.], [5., 6., 7., 8.]];
    let y = array![0., 1.];
    let fit = |x: &Matrix, _: &Vector| Ok(Vector::ones(x.ncols()));
    let importance = |m: &Vector| Ok(m.clone());
    let r = RFE {
        n_features: Some(2),
        step: 1,
    }
    .fit(&x, &y, fit, importance)?;
    assert_eq!(r.indices, [2, 3]);
    assert_eq!(r.ranking, [3, 2, 1, 1]);
    assert_eq!(r.transform(&x)?, array![[3., 4.], [7., 8.]]);
    assert!(r.transform(&array![[1., 2.]]).is_err());
    let model = SelectFromModel { threshold: 1. }.fit(&x, &y, fit, importance)?;
    assert_eq!(model.indices, [0, 1, 2, 3]);
    let model = SelectFromModel { threshold: 2. }.fit(
        &x,
        &y,
        |_: &Matrix, _: &Vector| Ok(array![-3., 1., 2., 0.]),
        importance,
    )?;
    assert_eq!(model.indices, [0, 2]);
    assert_eq!(model.transform(&x)?, array![[1., 3.], [5., 7.]]);
    let stepped = RFE {
        n_features: Some(1),
        step: 2,
    }
    .fit(&x, &y, fit, importance)?;
    assert_eq!(stepped.ranking, [3, 3, 2, 1]);
    assert!(
        RFE {
            n_features: Some(1),
            step: 0
        }
        .fit(&x, &y, fit, importance)
        .is_err()
    );
    Ok(())
}

#[test]
fn repeated_elimination_matches_pairwise_counts_and_removal_dates() -> Result<()> {
    // A column is discarded if fewer than `drop` others precede it.
    // Date its removal once instead of incrementing a mutable rank array.
    let x = Matrix::from_shape_fn((2, 5), |(i, j)| (10 * i + j) as f64);
    let query = array![[17., -3., 12., 0., 41.]];
    let y = array![0., 1.];
    for code in 0..3_usize.pow(5) {
        // All three-level assignments, with a new order at each width.
        let level =
            |j: usize, width: usize| (code / 3_usize.pow(j as u32) + (5 - width) * (j + 1)) % 3;
        for target in 1..=5_usize {
            for step in [1, 2, 3, 4, 5, usize::MAX] {
                let rounds = (5 - target).div_ceil(step);
                let mut expected = vec![1; 5];
                let mut ids: Vec<_> = (0..5).collect();
                let mut path = Vec::new();
                for round in 0..rounds {
                    path.push(ids.clone());
                    let width = ids.len();
                    let key = |j| (level(j, width), j);
                    for &j in &ids {
                        let before = ids.iter().filter(|&&i| key(i) < key(j)).count();
                        if before < step.min(width - target) {
                            expected[j] = rounds - round + 1;
                        }
                    }
                    ids.retain(|&j| expected[j] == 1);
                }
                let calls = std::cell::Cell::new(0);
                let result = RFE {
                    n_features: Some(target),
                    step,
                }
                .fit(
                    &x,
                    &y,
                    |subset, _| {
                        let round = calls.get();
                        calls.set(round + 1);
                        assert_eq!(subset, &x.select(Axis(1), &path[round]));
                        // A local slot may denote a different original column
                        // on every round. Include signed zeros and extremes.
                        Ok(subset.row(0).mapv(|v| {
                            let j = v as usize;
                            let value = [0., f64::from_bits(1), f64::MAX][level(j, subset.ncols())];
                            if j.is_multiple_of(2) { value } else { -value }
                        }))
                    },
                    |m| Ok(m.clone()),
                )?;
                assert_eq!(calls.get(), rounds);
                assert_eq!(result.ranking, expected);
                assert_eq!(result.indices, ids);
                assert_eq!(result.transform(&query)?, query.select(Axis(1), &ids));
            }
        }
    }
    Ok(())
}

#[test]
fn rfecv_scores_fold_specific_paths_then_restarts_on_all_rows() -> Result<()> {
    let x = Matrix::from_shape_fn((6, 6), |(i, j)| (10 * i + j) as f64);
    let y = Vector::from_iter((0..6).map(f64::from));
    // Each fold has its own cyclic priority. On all rows the first
    // column to remove differs from the first removal in every fold.
    let priority = |start: usize, j: usize| (6 + j - start) % 6;
    let support = |start, width| {
        (0..6)
            .filter(|&j| priority(start, j) >= 6 - width)
            .collect::<Vec<_>>()
    };
    for step in [1, 2, 3, 4, 5, usize::MAX] {
        for min_features in 1..=6_usize {
            let widths: Vec<_> = (min_features..=6)
                .filter(|&w| w == min_features || (6 - w).is_multiple_of(step))
                .collect();
            for goal in 1..=6 {
                let winner = *widths.iter().min_by_key(|&&w| w.abs_diff(goal)).unwrap();
                let calls = std::cell::RefCell::new(Vec::new());
                let result = RFECV {
                    min_features,
                    step,
                    folds: 3,
                }
                .fit(
                    &x,
                    &y,
                    |train, targets| {
                        let start = if targets.len() == 6 {
                            5
                        } else {
                            (0..3)
                                .find(|&fold| !targets.iter().any(|&v| v == (2 * fold) as f64))
                                .unwrap()
                        };
                        let ids = support(start, train.ncols());
                        for (row, &i) in train.outer_iter().zip(targets) {
                            assert_eq!(row, x.row(i as usize).select(Axis(0), &ids));
                        }
                        calls.borrow_mut().push((start, ids.len()));
                        Ok((start, ids))
                    },
                    |(start, ids)| {
                        Ok(Vector::from_iter(
                            ids.iter().map(|&j| priority(*start, j) as f64),
                        ))
                    },
                    |(start, ids), test, held| {
                        assert_eq!(held, &array![(2 * start) as f64, (2 * start + 1) as f64]);
                        assert_eq!(
                            test,
                            &x.select(Axis(0), &[2 * start, 2 * start + 1])
                                .select(Axis(1), ids)
                        );
                        Ok(-(ids.len().abs_diff(goal) as f64))
                    },
                )?;
                let mut expected = Vec::new();
                for start in 0..3 {
                    expected.extend(widths.iter().rev().map(|&w| (start, w)));
                }
                expected.extend(
                    widths
                        .iter()
                        .rev()
                        .filter(|&&w| w > winner)
                        .map(|&w| (5, w)),
                );
                assert_eq!(calls.into_inner(), expected);
                assert_eq!(result.indices, support(5, winner));
                assert_eq!(
                    result.cv_scores,
                    widths
                        .iter()
                        .map(|w| -(w.abs_diff(goal) as f64))
                        .collect::<Vec<_>>()
                );
            }
        }
    }
    Ok(())
}

#[test]
fn cv_is_deterministic_and_fits_only_training_rows() -> Result<()> {
    let x = array![
        [0., 10., 1.],
        [1., 11., 1.],
        [2., 12., 1.],
        [3., 13., 1.],
        [4., 14., 1.],
        [5., 15., 1.]
    ];
    let y = array![0., 1., 2., 3., 4., 5.];
    let fit = |x: &Matrix, y: &Vector| {
        assert_eq!(x.nrows(), y.len());
        Ok(y.clone())
    };
    let importance = |_: &Vector| Ok(array![1., 1., 1.]);
    let score = |trained: &Vector, _: &Matrix, test: &Vector| {
        assert!(test.iter().all(|v| !trained.iter().any(|t| t == v)));
        Ok(1.)
    };
    let s = SequentialFeatureSelector {
        n_features: Some(2),
        backward: false,
        folds: 3,
    };
    assert_eq!(s.fit(&x, &y, fit, score)?.indices, [0, 1]);
    assert_eq!(s.fit(&x, &y, fit, score)?.indices, [0, 1]);
    let backward = SequentialFeatureSelector {
        backward: true,
        ..s
    };
    assert_eq!(backward.fit(&x, &y, fit, score)?.indices, [1, 2]);
    // Use a width-aware importance callback; the final full-data refit is not scored.
    let fit_width = |x: &Matrix, y: &Vector| Ok((x.ncols(), y.clone()));
    let importance_width = |m: &(usize, Vector)| Ok(Vector::ones(m.0));
    let score_width = |m: &(usize, Vector), _: &Matrix, test: &Vector| {
        assert!(test.iter().all(|v| !m.1.iter().any(|t| t == v)));
        Ok(1.)
    };
    let r = RFECV {
        min_features: 1,
        step: 1,
        folds: 3,
    }
    .fit(&x, &y, fit_width, importance_width, score_width)?;
    assert_eq!(r.indices, [2]);
    assert_eq!(r.cv_scores, [1., 1., 1.]);
    assert!(RFE::default().fit(&x, &y, fit, importance).is_err());
    Ok(())
}

#[test]
fn projections_before_and_after_splitting_keep_features_and_targets_aligned() -> Result<()> {
    use ndarray::s;
    use std::cell::Cell;

    for n in 2..=17 {
        // Encode the source row and column in every entry, with reversed
        // strides on both axes. No candidate has to retain a special ID column.
        let x = Matrix::from_shape_fn((5, n * 2), |(j, i)| (16 * (n - 1 - i / 2) + 4 - j) as f64)
            .slice_move(s![..;-1, ..;-2])
            .reversed_axes();
        let y = Vector::from_iter((0..n).rev().map(|i| i as f64 + 0.25)).slice_move(s![..;-1]);
        let columns = |features: &Matrix, targets: &Vector| {
            let cols: Vec<_> = features.row(0).iter().map(|&v| v as usize % 16).collect();
            assert!(cols.windows(2).all(|w| w[0] < w[1]));
            assert_eq!(features.nrows(), targets.len());
            for (row, &value) in features.rows().into_iter().zip(targets) {
                let i = value as usize;
                assert_eq!(value, i as f64 + 0.25);
                assert!(
                    row.iter()
                        .copied()
                        .eq(cols.iter().map(|&j| (16 * i + j) as f64))
                );
            }
            cols
        };
        let fit =
            |train: &Matrix, targets: &Vector| Ok((columns(train, targets), targets.to_vec()));
        for folds in 2..=n {
            let mut start = 0;
            let blocks: Vec<_> = (1..=folds)
                .rev()
                .map(|left| {
                    let end = start + (n - start).div_ceil(left);
                    let block = start..end;
                    start = end;
                    block
                })
                .collect();
            let calls = Cell::new(0);
            let score = |(cols, train): &(Vec<usize>, Vec<f64>), test: &Matrix, held: &Vector| {
                let call = calls.get();
                calls.set(call + 1);
                // RFECV visits all widths in a fold; sequential selection
                // visits all folds for each trial column set.
                let f = if call < 3 * folds {
                    call / 3
                } else {
                    call % folds
                };
                let block = &blocks[f];
                assert_eq!(&columns(test, held), cols);
                assert!(held.iter().copied().eq(block.clone().map(|i| y[i])));
                assert!(
                    train
                        .iter()
                        .copied()
                        .eq((0..n).filter(|i| !block.contains(i)).map(|i| y[i]))
                );
                Ok(cols.iter().map(|&j| [-3., 2., -7., 4., 1.][j]).sum())
            };
            let result = RFECV {
                min_features: 1,
                step: 2,
                folds,
            }
            .fit(
                &x,
                &y,
                fit,
                |(cols, _)| Ok(Vector::from_iter(cols.iter().map(|&j| j as f64))),
                score,
            )?;
            assert_eq!(result.cv_scores, [1., -2., -3.]);
            assert_eq!(result.indices, [4]);
            assert_eq!(calls.get(), 3 * folds);
            for backward in [false, true] {
                let selected = SequentialFeatureSelector {
                    n_features: Some(2),
                    backward,
                    folds,
                }
                .fit(&x, &y, fit, score)?;
                assert_eq!(selected.indices, [1, 3]);
            }
            // Three widths, 5+4 forward trials, 5+4+3 backward trials.
            assert_eq!(calls.get(), 24 * folds);
        }
    }
    Ok(())
}

#[test]
fn stratified_selection_preserves_labels_and_row_order_for_every_candidate() -> Result<()> {
    // The first two IDs would coincide if routed through f64. The singleton
    // class lands in the last fold, balancing the two extra rows of class A.
    let (a, b) = (usize::MAX, usize::MAX - 1);
    let y = array![a, a, a, a, a, b, b, b, 3];
    let x = Matrix::from_shape_fn((9, 4), |(i, j)| (10 * i + j) as f64);
    let rows = |x: &Matrix, labels: &Labels| {
        let ids: Vec<_> = x.column(0).iter().map(|&v| v as usize / 10).collect();
        assert_eq!(*labels, y.select(Axis(0), &ids));
        ids
    };
    let fit = |x: &Matrix, labels: &Labels| Ok((rows(x, labels), x.ncols()));
    let score = |(train, width): &(Vec<usize>, usize), test: &Matrix, labels: &Labels| {
        let held = rows(test, labels);
        assert!(matches!(held.as_slice(), [0, 1, 5] | [2, 3, 6] | [4, 7, 8]));
        assert!(
            train
                .iter()
                .copied()
                .eq((0..9).filter(|i| !held.contains(i)))
        );
        assert_eq!(*width, test.ncols());
        Ok(1.)
    };
    let r = RFECV {
        min_features: 1,
        step: 2,
        folds: 3,
    }
    .fit_classification(&x, &y, fit, |m| Ok(Vector::ones(m.1)), score)?;
    assert_eq!(r.cv_scores, [1.; 3]); // widths 1, 2, 4
    assert_eq!(r.indices, [3]);
    for backward in [false, true] {
        let s = SequentialFeatureSelector {
            n_features: Some(2),
            backward,
            folds: 3,
        }
        .fit_classification(&x, &y, fit, score)?;
        assert_eq!(s.cv_scores, [1.; 2]);
        assert_eq!(s.indices, if backward { [2, 3] } else { [0, 1] });
    }
    Ok(())
}

#[test]
fn invalid_classification_folds_fail_before_fitting() {
    let fit = |_: &Matrix, _: &Labels| -> Result<()> { panic!("invalid data reached fit") };
    let score = |_: &(), _: &Matrix, _: &Labels| Ok(0.);
    let mut x = Matrix::zeros((6, 2));
    let invalid = |x: &Matrix, y: &Labels| {
        assert!(
            RFECV::default()
                .fit_classification(x, y, fit, |_| Ok(Vector::ones(2)), score)
                .is_err()
        );
        assert!(
            SequentialFeatureSelector::default()
                .fit_classification(x, y, fit, score)
                .is_err()
        );
    };
    invalid(&x, &Labels::zeros(5));
    invalid(&x, &array![0, 0, 0, 1, 1, 1]);
    x[[5, 1]] = f64::NAN;
    invalid(&x, &array![0, 0, 0, 0, 0, 1]);
}

#[test]
fn equal_total_accuracy_prefers_the_narrower_path() -> Result<()> {
    // Both widths score six correct out of twenty. Dividing each fold by
    // five before summing rounds the second path up by one ulp.
    let x = Matrix::from_shape_fn((20, 2), |(i, _)| i as f64);
    let y = Labels::from_shape_fn(20, |i| i / 10);
    let selection = RFECV::default().fit_classification(
        &x,
        &y,
        |train, _| Ok(train.ncols()),
        |&width| Ok(Vector::ones(width)),
        |&width, test, _| {
            let bonus = if width == 1 { 0. } else { 8. };
            Ok(if test[[0, 0]] == bonus { 0.5 } else { 0.25 })
        },
    )?;
    assert_eq!(selection.indices, [1]);
    assert_eq!(selection.cv_scores, [0.3, 0.3]);
    Ok(())
}

#[test]
fn classification_selection_propagates_failed_callbacks() {
    let x = Matrix::zeros((10, 3));
    let y = Labels::from_shape_fn(10, |i| i % 2);
    let failed = RFECV::default().fit_classification(
        &x,
        &y,
        |_, _| Ok(()),
        |_| Err("no importances"),
        |_, _, _| Ok(1.),
    );
    assert!(matches!(failed, Err("no importances")));
    let failed = SequentialFeatureSelector::default().fit_classification(
        &x,
        &y,
        |_, _| Ok(()),
        |_, _, _| Ok(f64::NAN),
    );
    assert!(matches!(failed, Err("validation score must be finite")));
    let overflow = RFECV::default().fit_classification(
        &x,
        &y,
        |train, _| Ok(train.ncols()),
        |&width| Ok(Vector::ones(width)),
        |_, _, _| Ok(f64::MAX),
    );
    assert!(matches!(overflow, Err("validation score must be finite")));
}
