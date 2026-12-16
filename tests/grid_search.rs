use sklearn_rust::{
    Array2, Vector, array,
    compose::{Column, ColumnTransformer, MixedData, Output},
    impute::Strategy,
    linear_model::Ridge,
    model_selection::{
        Direction, GridSearchCV, SelectRows, Split, TunedThresholdClassifierCV, group_k_fold,
        k_fold, stratified_k_fold, time_series_split, walk_forward,
    },
    pipeline::Pipeline,
};
use std::cell::RefCell;

fn mse(y: &Vector, pred: &Vector) -> sklearn_rust::Result<f64> {
    Ok(y.iter()
        .zip(pred)
        .map(|(a, b)| (a - b).powi(2))
        .sum::<f64>()
        / y.len() as f64)
}

#[test]
fn unshuffled_folds_are_ordered_replayable_and_unequal() {
    let folds = k_fold(11, 3).unwrap();
    let mut iter = folds.clone();
    let first = iter.next().unwrap();
    let last = iter.next_back().unwrap();
    assert_eq!(first.test, [0, 1, 2, 3]);
    assert_eq!(last.test, [8, 9, 10]);
    assert_eq!(iter.len(), 1);
    let middle = iter.next().unwrap();
    assert_eq!(middle.train, [0, 1, 2, 3, 8, 9, 10]);
    assert_eq!(middle.test, [4, 5, 6, 7]);
    assert_eq!(folds.collect::<Vec<_>>(), [first, middle, last]);
    for (rows, count) in [(0, 2), (3, 1), (3, 4), (usize::MAX, 2)] {
        assert!(k_fold(rows, count).is_err());
    }
}

#[test]
fn leave_one_out_plan_can_skip_to_the_last_split() {
    // Materializing all pairs here would take 80 GB on a 64-bit host.
    let n = 100_000;
    let last = k_fold(n, n).unwrap().nth(n - 1).unwrap();
    assert_eq!(last.test, [n - 1]);
    assert!(last.train.into_iter().eq(0..n - 1));
}

#[test]
fn scores_selection_ties_and_refit() {
    // Constant estimator: training means [3.5, 1.5], hence test MSE
    // [4.25, 4.25]. Adding one gives [9.25, 1.25].
    let x = array![[0.], [1.], [2.], [3.]];
    let y = array![1., 2., 3., 4.];
    let splits = vec![
        Split {
            train: vec![2, 3],
            test: vec![0, 1],
        },
        Split {
            train: vec![0, 1],
            test: vec![2, 3],
        },
    ];
    let calls = RefCell::new(Vec::new());
    let fit = |offset: &f64, x: &Array2<f64>, y: &Vector| {
        calls.borrow_mut().push(x.nrows());
        Ok(y.sum() / y.len() as f64 + offset)
    };
    let predict = |value: &f64, x: &Array2<f64>| Ok(Vector::from_elem(x.nrows(), *value));
    let result = GridSearchCV::new(vec![0., 1., 0.], Direction::Minimize, splits.clone())
        .fit(&x, &y, fit, predict, mse)
        .unwrap();
    assert_eq!(result.candidates[0].fold_scores, vec![4.25, 4.25]);
    assert_eq!(result.candidates[1].fold_scores, vec![9.25, 1.25]);
    assert_eq!(result.best_index, 0);
    assert_eq!(
        predict(&result.best_estimator, &array![[9.], [10.]]).unwrap(),
        array![2.5, 2.5]
    );
    assert_eq!(*calls.borrow(), vec![2, 2, 2, 2, 2, 2, 4]);
    let max = GridSearchCV::new(vec![0., 1.], Direction::Maximize, splits)
        .fit(&x, &y, fit, predict, mse)
        .unwrap();
    assert_eq!(max.best_index, 1);
}

const ORDERS: [[usize; 3]; 6] = [
    [0, 1, 2],
    [0, 2, 1],
    [1, 0, 2],
    [1, 2, 0],
    [2, 0, 1],
    [2, 1, 0],
];

fn leave_one_out(order: &[usize]) -> Vec<Split> {
    order
        .iter()
        .map(|&i| Split {
            train: (0..order.len()).filter(|&j| i != j).collect(),
            test: vec![i],
        })
        .collect()
}

#[test]
fn permuting_cutoffs_preserves_the_unique_winner_and_moves_the_first_tie() {
    // Both holdouts have the same two responses. A cutoff of 0.25 predicts
    // both positive, 0.75 gets both right, and 1.0 predicts both negative.
    let x = array![[0.25], [0.75], [0.25], [0.75]];
    let y = array![9, 2, 9, 2];
    let splits = vec![
        Split {
            train: vec![0, 1],
            test: vec![2, 3],
        },
        Split {
            train: vec![2, 3],
            test: vec![0, 1],
        },
    ];
    for order in ORDERS {
        let grid = order.map(|i| [0.25, 0.75, 1.][i]);
        let first_tied = if grid[0] == 0.75 { grid[1] } else { grid[0] };
        for (direction, expected) in [
            (Direction::Maximize, 0.75),
            (Direction::Minimize, first_tied),
        ] {
            let mut search =
                TunedThresholdClassifierCV::new(grid.to_vec(), direction, splits.clone());
            search.pos_label = Some(2);
            let result = search
                .fit(
                    &x,
                    &y,
                    |_, _| Ok(()),
                    |_, test| Ok(test.column(0).to_owned()),
                    sklearn_rust::metrics::native::accuracy_score,
                )
                .unwrap();
            assert_eq!(result.best_threshold(), expected);
            assert_eq!(grid[result.best_index], expected);
            assert_eq!(result.candidates.len(), grid.len());
            for (candidate, i) in result.candidates.iter().zip(order) {
                assert_eq!(candidate.mean_score, [0.5, 1., 0.5][i]);
            }
        }
    }
}

#[test]
fn cancellation_cannot_flip_the_refit_when_folds_move() {
    let x = array![0usize, 1, 2];
    let y = array![0., 0., 0.];
    let scores = [1e16, 1., -1e16];
    for order in ORDERS {
        for (direction, winner) in [(Direction::Maximize, 1), (Direction::Minimize, 0)] {
            let grid = GridSearchCV::new(
                vec![scores, [0.4; 3], [0.4; 3]],
                direction,
                leave_one_out(&order),
            );
            let result = grid
                .fit(
                    &x,
                    &y,
                    |c, train, _| Ok((*c, train.len())),
                    |(c, _), test| Ok(c[test[0]]),
                    |_, score| Ok(*score),
                )
                .unwrap();
            assert_eq!(result.best_index, winner);
            assert_eq!(result.best_estimator, (grid.candidates[winner], 3));
            assert_eq!(result.candidates[0].fold_scores, order.map(|i| scores[i]));
            assert_eq!(result.candidates[0].mean_score, 1. / 3.);
            assert_eq!(result.candidates[1].mean_score, 0.4);
        }
    }
}

#[test]
fn cutoff_search_uses_the_same_fold_mean() {
    // The three validation pairs have 0, 1 and 2 positives respectively.
    // A constant response lets the scorer distinguish the two decision rules.
    let x = Array2::from_elem((6, 1), 0.5);
    let y = array![0, 0, 0, 1, 1, 1];
    let scores = [1e16, 1., -1e16];
    for order in ORDERS {
        let splits = order
            .iter()
            .map(|&i| Split {
                train: (0..6).filter(|&j| j / 2 != i).collect(),
                test: vec![2 * i, 2 * i + 1],
            })
            .collect();
        let search = TunedThresholdClassifierCV::new(vec![0.25, 0.75], Direction::Maximize, splits);
        let result = search
            .fit(
                &x,
                &y,
                |train, _| Ok(train.nrows()),
                |_, test| Ok(test.column(0).to_owned()),
                |truth, pred| {
                    Ok(if pred[0] == 1 {
                        scores[truth.sum()]
                    } else {
                        0.4
                    })
                },
            )
            .unwrap();
        assert_eq!(result.best_threshold(), 0.75);
        assert_eq!(result.best_estimator.estimator, 6);
        assert_eq!(result.candidates[0].fold_scores, order.map(|i| scores[i]));
        assert_eq!(result.candidates[0].mean_score, 1. / 3.);
    }
}

#[test]
fn finite_scores_can_have_an_unrepresentable_sum() {
    let x = array![0usize, 1, 2, 3, 4];
    let y = Vector::zeros(5);
    let run = |scores: [f64; 5]| {
        GridSearchCV::new(
            vec![scores],
            Direction::Maximize,
            leave_one_out(&[0, 1, 2, 3, 4]),
        )
        .fit(
            &x,
            &y,
            |c, _, _| Ok(*c),
            |c, test| Ok(c[test[0]]),
            |_, score| Ok(*score),
        )
        .map(|r| r.candidates[0].mean_score)
    };
    for value in [f64::MAX, -f64::MAX, f64::from_bits(1)] {
        assert_eq!(run([value; 5]), Ok(value));
    }
    let m = f64::MAX;
    assert_eq!(run([m, m, -m, -m, 1.]), Ok(0.2));
    for invalid in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(run([0., 0., invalid, 0., 0.]).is_err());
    }
}

#[test]
fn seeded_split_invariants_and_invalid_inputs() {
    let labels = array![0, 0, 0, 0, 1, 1, 1, 1];
    let folds = stratified_k_fold(&labels, 2, 42).unwrap();
    assert_eq!(folds, stratified_k_fold(&labels, 2, 42).unwrap());
    for fold in &folds {
        assert_eq!(fold.test.iter().filter(|&&i| labels[i] == 0).count(), 2);
        assert_eq!(fold.test.iter().filter(|&&i| labels[i] == 1).count(), 2);
    }
    let groups = [0, 0, 1, 1, 2, 2, 3, 3];
    let grouped = group_k_fold(&groups, 2, 9).unwrap();
    assert_eq!(grouped, group_k_fold(&groups, 2, 9).unwrap());
    for fold in &grouped {
        assert!(
            fold.train
                .iter()
                .all(|&a| fold.test.iter().all(|&b| groups[a] != groups[b]))
        );
    }
    let time = time_series_split(&[0., 1., 2., 3., 4., 5., 6., 7.], 2, 1).unwrap();
    assert_eq!(
        time[0],
        Split {
            train: vec![0, 1, 2],
            test: vec![4, 5]
        }
    );
    assert_eq!(
        time[1],
        Split {
            train: vec![0, 1, 2, 3, 4],
            test: vec![6, 7]
        }
    );
    assert!(time_series_split(&[0., 1., 1., 2.], 2, 0).is_err());
    assert!(time_series_split(&[0., 1., 2., 3.], 2, 2).is_err());
    assert!(group_k_fold(&[0, 0, 1], 3, 0).is_err());
    assert!(stratified_k_fold(&array![0, 1], 2, 0).is_err());
    assert!(array![1, 2].select_rows(&[2]).is_err());
    let x = array![[1.], [2.], [3.]];
    let y = array![1., 2., 3.];
    let bad = vec![
        Split {
            train: vec![0, 1],
            test: vec![1, 2]
        };
        2
    ];
    assert!(
        GridSearchCV::new(vec![0.], Direction::Minimize, bad)
            .fit(
                &x,
                &y,
                |_: &f64, _: &Array2<f64>, _: &Vector| Ok(()),
                |_: &(), _: &Array2<f64>| Ok(()),
                |_: &Vector, _: &()| Ok(0.)
            )
            .is_err()
    );
}

#[test]
fn group_folds_hold_out_each_whole_group_once() {
    let labels = [0, 7, usize::MAX];
    for mut code in 0..labels.len().pow(6) {
        let groups: [usize; 6] = std::array::from_fn(|_| {
            let label = labels[code % labels.len()];
            code /= labels.len();
            label
        });
        let sizes = labels.map(|g| groups.iter().filter(|&&x| x == g).count());
        let distinct = sizes.iter().filter(|&&n| n > 0).count();
        let largest = sizes.into_iter().max().unwrap();
        for count in [2, 3] {
            for seed in [0, u32::MAX] {
                let result = group_k_fold(&groups, count, seed);
                if count > distinct {
                    assert!(result.is_err());
                    continue;
                }
                let splits = result.unwrap();
                assert_eq!(splits.len(), count);
                let mut visits = [0; 6];
                for split in &splits {
                    // Reconstruct both ordered lists from group membership alone.
                    let (test, train): (Vec<_>, Vec<_>) = (0..groups.len())
                        .partition(|&i| split.test.iter().any(|&j| groups[i] == groups[j]));
                    assert!(!test.is_empty() && !train.is_empty());
                    assert_eq!(split.test, test);
                    assert_eq!(split.train, train);
                    for i in test {
                        visits[i] += 1;
                    }
                }
                assert_eq!(visits, [1; 6]);
                let loads = splits.iter().map(|s| s.test.len());
                assert!(loads.clone().max().unwrap() - loads.min().unwrap() <= largest);
            }
        }
    }
}

#[test]
fn group_folds_break_load_ties_by_fold_index() {
    // Distinct sizes fix the processing order regardless of the shuffle.
    // After 5 + 2 and 4 + 3, the last singleton must join fold zero.
    let groups = [5, 5, 5, 5, 5, 4, 4, 4, 4, 3, 3, 3, 2, 2, 1];
    for seed in [0, u32::MAX] {
        let splits = group_k_fold(&groups, 2, seed).unwrap();
        assert_eq!(splits[0].test, [0, 1, 2, 3, 4, 12, 13, 14]);
        assert_eq!(splits[1].test, [5, 6, 7, 8, 9, 10, 11]);
    }
}

#[test]
fn fixed_windows_start_at_zero_and_keep_each_reporting_gap() {
    let times = [0., 1., 2., 3., 4., 8., 9., 10., 15., 16.];
    let windows = walk_forward(&times, 3, 1, 2, 2).unwrap();
    assert_eq!(windows.len(), 3);
    let explicit = windows.clone().map(Split::from).collect::<Vec<_>>();
    assert_eq!(
        explicit,
        [
            Split {
                train: vec![0, 1, 2],
                test: vec![4, 5]
            },
            Split {
                train: vec![2, 3, 4],
                test: vec![6, 7]
            },
            Split {
                train: vec![4, 5, 6],
                test: vec![8, 9]
            },
        ]
    );
    // Alter each delayed answer independently. It cannot affect the
    // corresponding forecast, even when another origin uses that row.
    let y = Vector::from_iter(times);
    for window in windows {
        let forecast = |values: &Vector| {
            let train = values.slice(ndarray::s![window.train.clone()]);
            let test = values.slice(ndarray::s![window.test.clone()]);
            (train.mean().unwrap() - test.mean().unwrap()).abs()
        };
        let mut altered = y.clone();
        altered[window.train.end] = 1e6;
        assert_eq!(forecast(&y), forecast(&altered));
    }
}

#[test]
fn stride_controls_repeated_and_omitted_test_rows_without_a_partial_tail() {
    let times = [0., 1., 2., 3., 4., 5., 6., 7., 8.];
    let tests = |stride| {
        walk_forward(&times, 3, 0, 2, stride)
            .unwrap()
            .flat_map(|w| w.test)
            .collect::<Vec<_>>()
    };
    assert_eq!(tests(1), [3, 4, 4, 5, 5, 6, 6, 7, 7, 8]);
    assert_eq!(tests(3), [3, 4, 6, 7]);
    assert_eq!(tests(usize::MAX), [3, 4]);
    assert_eq!(walk_forward(&times, 2, 3, 4, 1).unwrap().len(), 1);
}

#[test]
fn fixed_windows_reject_invalid_times_and_impossible_dimensions() {
    let times = [0., 1., 2., 3., 4.];
    for (train, gap, test, stride) in [
        (0, 0, 1, 1),
        (1, 0, 0, 1),
        (1, 0, 1, 0),
        (2, 2, 2, 1),
        (usize::MAX, 1, 1, 1),
        (1, usize::MAX, 1, 1),
        (1, 0, usize::MAX, 1),
    ] {
        assert!(walk_forward(&times, train, gap, test, stride).is_err());
    }
    for last in [f64::NEG_INFINITY, f64::INFINITY, f64::NAN, 1., 0.] {
        // Validate even the unused tail, before yielding the first window.
        assert!(walk_forward(&[0., 1., last], 1, 0, 1, 2).is_err());
    }
}

#[test]
fn mixed_pipeline_fits_only_training_rows() {
    // Held-out missing value must be imputed with its training fold's mean.
    // With y=x on the two training rows, the missing test row predicts the
    // training intercept 2 (not the full-data mean), yielding error 64.
    let x = MixedData {
        numerical: array![[1.], [3.], [f64::NAN], [100.]],
        categorical: array![["a"], ["a"], ["unseen"], ["a"]],
    };
    let y = array![1., 3., 10., 100.];
    let splits = vec![
        Split {
            train: vec![0, 1],
            test: vec![2],
        },
        Split {
            train: vec![0, 1],
            test: vec![3],
        },
    ];
    let make = || {
        ColumnTransformer::new(
            vec![
                Column::Numerical {
                    columns: vec![0],
                    impute: Some(Strategy::Mean),
                    scale: false,
                },
                Column::Categorical {
                    columns: vec![0],
                    drop: sklearn_rust::preprocessing::DropCategory::None,
                    ignore_unknown: true,
                },
            ],
            Output::Dense,
        )
    };
    let result = GridSearchCV::new(vec![1.], Direction::Minimize, splits.clone())
        .fit(
            &x,
            &y,
            |alpha, x, y| Pipeline::new(make(), Ridge::new(*alpha)).fit(x, y),
            |model, x| model.predict(x),
            mse,
        )
        .unwrap();
    // Ridge(alpha=1) predicts the intercept 2 for the missing row.
    assert!((result.candidates[0].fold_scores[0] - 64.).abs() < 1e-9);
    let pred = result.best_estimator.predict(&x).unwrap();
    assert_eq!(pred.len(), 4);
    assert!(pred.iter().all(|v| v.is_finite()));
    // The rare-category centered column is orthogonal to the imputed numeric
    // column. Two complementary one-hot columns share the ridge penalty,
    // making their coefficient difference -18.5 / (0.75 + 0.5).
    let category_coef = -14.8;
    assert!((pred[2] - (28.5 + 0.75 * category_coef)).abs() < 1e-9);
    let slope = 19214. / 19217.;
    // Both one-hot columns are fitted, so their coefficients share the effect.
    assert!((pred[3] - (28.5 + slope * (100. - 104. / 3.) - 0.25 * category_coef)).abs() < 1e-9);

    let strict = || {
        ColumnTransformer::new(
            vec![Column::Categorical {
                columns: vec![0],
                drop: sklearn_rust::preprocessing::DropCategory::None,
                ignore_unknown: false,
            }],
            Output::Dense,
        )
    };
    assert!(
        GridSearchCV::new(vec![1.], Direction::Minimize, splits)
            .fit(
                &x,
                &y,
                |alpha, x, y| Pipeline::new(strict(), Ridge::new(*alpha)).fit(x, y),
                |model, x| model.predict(x),
                mse
            )
            .is_err()
    );
}
