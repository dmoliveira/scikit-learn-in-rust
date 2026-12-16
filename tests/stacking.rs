use sklearn_rust::{
    Labels, Matrix, Result, Vector, array,
    ensemble::{Predictor, StackingClassifier, StackingRegressor, SyncTrainer, Trainer},
};
use std::{cell::RefCell, num::NonZeroUsize, rc::Rc};

fn cap(width: usize) -> NonZeroUsize {
    NonZeroUsize::new(width).unwrap()
}

// Mark a prediction with the rows the learner actually saw, including
// duplicate rows if a split accidentally supplies one twice.
fn tagged(offset: f64) -> SyncTrainer<f64> {
    Box::new(move |x, y| {
        assert_eq!(x.column(0), y.view());
        let value = y.sum() + offset;
        Ok(Box::new(move |q| Ok(Vector::from_elem(q.nrows(), value))))
    })
}

#[test]
fn unequal_folds_exclude_held_out_rows_then_refit_on_every_row() -> Result<()> {
    let x = array![[1.], [2.], [4.], [8.], [16.], [32.], [64.]];
    let y = x.column(0).to_owned();
    // The three test blocks have sizes 3, 2, 2.
    let sums = [120., 120., 120., 103., 103., 31., 31.];
    let base = [tagged(0.), tagged(1000.), tagged(2000.)];
    let observed = Rc::new(RefCell::new(Matrix::zeros((0, 0))));
    let capture = observed.clone();
    let meta: Trainer<f64> = Box::new(move |z, y| {
        assert_eq!(y.to_vec(), [1., 2., 4., 8., 16., 32., 64.]);
        *capture.borrow_mut() = z.clone();
        Ok(Box::new(|q| Ok(&q.column(1) - &q.column(0))))
    });
    let query = array![[7.], [9.]];
    for width in [1, 2, 4, usize::MAX] {
        let fit = StackingRegressor::fit_bounded(3, &base, &meta, cap(width), &x, &y)?;
        assert_eq!(
            *observed.borrow(),
            Matrix::from_shape_fn((7, 3), |(i, j)| sums[i] + 1000. * j as f64)
        );
        assert_eq!(
            fit.transform(&query)?,
            array![[127., 1127., 2127.], [127., 1127., 2127.]]
        );
        assert_eq!(fit.predict(&query)?, array![1000., 1000.]);
        assert_eq!(
            fit.transform_bounded(&query, cap(width))?,
            fit.transform(&query)?
        );
        assert_eq!(
            fit.predict_bounded(&query, cap(width))?,
            fit.predict(&query)?
        );
        assert!(fit.transform(&Matrix::ones((2, 2))).is_err());
    }
    Ok(())
}

#[test]
fn serial_trainers_keep_local_state_and_member_first_call_order() -> Result<()> {
    let calls = Rc::new(RefCell::new(vec![]));
    let base = (0..2)
        .map(|j| {
            let log = calls.clone();
            let train: Trainer<f64> = Box::new(move |x, y| {
                log.borrow_mut().push((j, y.len()));
                tagged(j as f64)(x, y)
            });
            train
        })
        .collect();
    let model = StackingRegressor {
        folds: 2,
        base,
        final_estimator: Box::new(|_, _| Ok(Box::new(|q| Ok(q.column(0).to_owned())))),
    };
    let x = array![[1.], [2.], [4.]];
    let fit = model.fit(&x, &x.column(0).to_owned())?;
    assert_eq!(
        *calls.borrow(),
        [(0, 1), (0, 2), (0, 3), (1, 1), (1, 2), (1, 3)]
    );
    assert_eq!(fit.transform(&array![[8.]])?, array![[7., 8.]]);
    Ok(())
}

#[test]
fn strided_inputs_match_independent_splits_for_every_remainder() -> Result<()> {
    for n in 2..=17 {
        let x = Matrix::from_shape_fn((3, n), |(j, i)| (100 * j + i) as f64).reversed_axes();
        let y = Vector::from_iter((0..n).map(|i| i as f64)).slice_move(ndarray::s![..;-1]);
        for folds in 2..=n {
            let remaining = std::cell::Cell::new((n, folds));
            let model = StackingRegressor {
                folds,
                base: vec![Box::new(move |train, targets| {
                    let (rows_left, splits_left) = remaining.get();
                    let test = if splits_left == 0 {
                        0..0 // Full-data refit.
                    } else {
                        let size = rows_left.div_ceil(splits_left);
                        remaining.set((rows_left - size, splits_left - 1));
                        n - rows_left..n - rows_left + size
                    };
                    let rows: Vec<_> = (0..n).filter(|i| !test.contains(i)).collect();
                    assert_eq!(train.nrows(), rows.len());
                    for (j, &i) in rows.iter().enumerate() {
                        assert_eq!(
                            train.row(j),
                            array![i as f64, (100 + i) as f64, (200 + i) as f64]
                        );
                        assert_eq!(targets[j], (n - 1 - i) as f64);
                    }
                    Ok(Box::new(move |q| {
                        let held = test.clone().map(|i| i as f64);
                        assert_eq!(q.column(0), Vector::from_iter(held));
                        Ok(q.column(0).to_owned())
                    }))
                })],
                final_estimator: Box::new(move |z, _| {
                    assert_eq!(z.column(0), Vector::from_iter((0..n).map(|i| i as f64)));
                    Ok(Box::new(|q| Ok(q.column(0).to_owned())))
                }),
            };
            model.fit(&x, &y)?;
        }
    }
    Ok(())
}

#[test]
fn hard_votes_use_one_block_per_member_in_sorted_class_order() -> Result<()> {
    let x = array![[5.], [0.], [4.], [1.], [2.], [3.]];
    let y = array![40, 7, 40, 7, 12, 12];
    let always = |label| -> SyncTrainer<usize> {
        Box::new(move |x, y| {
            match x.nrows() {
                3 => {
                    assert!(x.column(0) == array![4., 1., 3.] || x.column(0) == array![5., 0., 2.])
                }
                6 => assert_eq!(x.column(0), array![5., 0., 4., 1., 2., 3.]),
                _ => panic!("unexpected training shape"),
            }
            assert_eq!(x.column(0).mapv(|r| [7, 12, 40][r as usize / 2]), *y);
            Ok(Box::new(move |q| Ok(Labels::from_elem(q.nrows(), label))))
        })
    };
    let meta: Trainer<usize> = Box::new(|z, y| {
        assert_eq!(y.to_vec(), [40, 7, 40, 7, 12, 12]);
        assert_eq!(z.dim(), (6, 6));
        for row in z.rows() {
            assert_eq!(row, array![0., 0., 1., 1., 0., 0.]);
        }
        Ok(Box::new(|q| Ok(Labels::from_elem(q.nrows(), 12))))
    });
    let fit = StackingClassifier::fit_bounded(2, &[always(40), always(7)], &meta, cap(2), &x, &y)?;
    let q = array![[2.5]];
    assert_eq!(fit.transform(&q)?, array![[0., 0., 1., 1., 0., 0.]]);
    assert_eq!(fit.predict(&q)?, array![12]);
    assert_eq!(fit.transform_bounded(&q, cap(2))?, fit.transform(&q)?);
    assert_eq!(fit.predict_bounded(&q, cap(2))?, fit.predict(&q)?);
    assert_eq!(
        StackingClassifier::fit_bounded(2, &[always(8)], &meta, cap(1), &x, &y).err(),
        Some("unknown class prediction")
    );
    Ok(())
}

const CLASSES: [usize; 3] = [2, 13, 47];

// Encode the training set (six bits) and query index (three bits) in
// six hard votes. Six base-three digits distinguish all 512 codes.
fn digit_voter(place: usize, targets: [usize; 6]) -> SyncTrainer<usize> {
    Box::new(move |x, y| {
        let mut mask = 0;
        for (&id, &label) in x.column(0).iter().zip(y) {
            let i = id as usize;
            assert_eq!(label, targets[i]);
            assert_eq!(mask & (1 << i), 0);
            mask |= 1 << i;
        }
        Ok(Box::new(move |q| {
            Ok(q.column(0).mapv(|id| {
                let code = 8 * mask + id as usize;
                CLASSES[code / place % 3]
            }))
        }))
    })
}

// Independently deal the class groups round-robin in first-seen order.
// Within each class, assign the resulting fold numbers in ascending order.
fn dealt_folds(y: &[usize; 6], k: usize) -> [usize; 6] {
    let mut next = (0..k).cycle();
    let mut ids = [0; 6];
    for (i, label) in y.iter().enumerate() {
        if y[..i].contains(label) {
            continue;
        }
        let rows: Vec<_> = (i..6).filter(|&j| y[j] == *label).collect();
        let mut dealt: Vec<_> = next.by_ref().take(rows.len()).collect();
        dealt.sort_unstable();
        for (j, fold) in rows.into_iter().zip(dealt) {
            ids[j] = fold;
        }
    }
    ids
}

#[test]
fn every_stratified_vote_identifies_its_training_rows_and_original_query() -> Result<()> {
    let x = Matrix::from_shape_fn((2, 6), |(j, i)| (10 * j + i) as f64).reversed_axes();
    let mut plans = 0;
    for code in 0..3_usize.pow(6) {
        let targets = std::array::from_fn(|i| CLASSES[code / 3_usize.pow(i as u32) % 3]);
        if !CLASSES.iter().all(|label| targets.contains(label)) {
            continue;
        }
        let y = Labels::from_vec(targets.to_vec());
        let largest = CLASSES
            .iter()
            .map(|c| y.iter().filter(|&v| v == c).count())
            .max()
            .unwrap();
        for folds in 2..=largest {
            let ids = dealt_folds(&targets, folds);
            let check: Trainer<usize> = Box::new(move |z, y| {
                assert_eq!(y.to_vec(), targets);
                assert_eq!(z.dim(), (6, 18));
                for (i, row) in z.rows().into_iter().enumerate() {
                    let mut tag = 0;
                    for (j, block) in row.exact_chunks(3).into_iter().enumerate() {
                        let digit = block.iter().position(|&v| v == 1.).unwrap();
                        assert_eq!(block.sum(), 1.);
                        tag += 3_usize.pow(j as u32) * digit;
                    }
                    assert_eq!(tag % 8, i);
                    for h in 0..6 {
                        assert_eq!(
                            tag & (8 << h) != 0,
                            ids[h] != ids[i],
                            "{targets:?} k={folds}"
                        );
                    }
                }
                Ok(Box::new(|_| panic!("only checking training features")))
            });
            let voters = || [1, 3, 9, 27, 81, 243].map(|p| digit_voter(p, targets));
            StackingClassifier::fit_bounded(folds, &voters(), &check, cap(4), &x, &y)?;
            StackingClassifier {
                folds,
                base: voters()
                    .into_iter()
                    .map(|v| -> Trainer<usize> { v })
                    .collect(),
                final_estimator: check,
            }
            .fit(&x, &y)?;
            plans += 1;
        }
    }
    assert_eq!(plans, 1080);
    Ok(())
}

#[test]
fn changing_one_answer_affects_only_folds_that_trained_on_it() -> Result<()> {
    let x = Matrix::from_shape_fn((7, 1), |(i, _)| i as f64);
    let train = || -> SyncTrainer<f64> {
        Box::new(|_, y| {
            let sum = y.sum();
            Ok(Box::new(move |q| Ok(&q.column(0) + sum)))
        })
    };
    let features = Rc::new(RefCell::new(Vector::zeros(0)));
    let observed = features.clone();
    let meta: Trainer<f64> = Box::new(move |z, _| {
        *observed.borrow_mut() = z.column(0).to_owned();
        Ok(Box::new(|q| Ok(q.column(0).to_owned())))
    });
    let y = array![1., 2., 4., 8., 16., 32., 64.];
    let fit = StackingRegressor {
        folds: 3,
        base: vec![train()],
        final_estimator: meta,
    };
    let refit = fit.fit(&x, &y)?.predict(&x)?;
    let baseline = features.borrow().clone();
    let ids = [0, 0, 0, 1, 1, 2, 2];
    for i in 0..7 {
        let mut changed = y.clone();
        changed[i] += 128.;
        let model = StackingRegressor::fit_bounded(
            3,
            &[train()],
            &fit.final_estimator,
            cap(2),
            &x,
            &changed,
        )?;
        let delta = Vector::from_shape_fn(7, |r| if ids[r] == ids[i] { 0. } else { 128. });
        assert_eq!(*features.borrow(), &baseline + delta);
        assert_eq!(model.predict(&x)?, &refit + 128.);
    }
    Ok(())
}

#[test]
fn invalid_splits_and_earliest_member_error_stop_before_the_final_fit() {
    let x = array![[1.], [2.], [3.]];
    let y = array![1., 2., 3.];
    let meta: Trainer<f64> = Box::new(|_, _| panic!("unexpected meta fit"));
    let fit = |k, base: &[SyncTrainer<f64>]| {
        StackingRegressor::fit_bounded(k, base, &meta, cap(2), &x, &y).err()
    };
    let never = || -> SyncTrainer<f64> { Box::new(|_, _| panic!("unexpected fit")) };
    assert_eq!(fit(2, &[]), Some("empty ensemble"));
    for folds in [0, 1, 4] {
        assert_eq!(
            fit(folds, &[never()]),
            Some("require 2 <= folds <= n_samples")
        );
    }
    let fail: SyncTrainer<f64> = Box::new(|_, _| Err("second"));
    let short: SyncTrainer<f64> = Box::new(|_, _| Ok(Box::new(|_| Ok(Vector::zeros(0)))));
    assert_eq!(
        fit(2, &[short, fail, never()]),
        Some("base estimator returned wrong row count")
    );
}

#[test]
fn refit_and_final_prediction_lengths_are_checked_at_inference() -> Result<()> {
    let x = array![[1.], [2.], [3.]];
    let y = array![1., 2., 3.];
    let short = || -> Predictor<f64> { Box::new(|_| Ok(Vector::zeros(0))) };
    let malformed: SyncTrainer<f64> = Box::new(move |x, y| {
        if x.nrows() == 3 {
            Ok(short())
        } else {
            tagged(0.)(x, y)
        }
    });
    let meta: Trainer<f64> = Box::new(move |_, _| Ok(short()));
    let fit = StackingRegressor::fit_bounded(2, &[malformed], &meta, cap(1), &x, &y)?;
    assert!(fit.transform(&x).is_err());
    let fit = StackingRegressor::fit_bounded(2, &[tagged(0.)], &meta, cap(1), &x, &y)?;
    assert!(fit.predict(&x).is_err());
    Ok(())
}

#[test]
fn final_class_predictions_use_the_original_keys_at_every_width() -> Result<()> {
    let x = array![[0.], [1.], [2.], [3.], [4.], [5.]];
    let y = array![7, usize::MAX, 11, 7, 11, usize::MAX];
    let base = || -> SyncTrainer<usize> {
        Box::new(|_, _| Ok(Box::new(|q| Ok(Labels::from_elem(q.nrows(), 11)))))
    };
    let meta = || -> Trainer<usize> {
        Box::new(|_, _| {
            Ok(Box::new(|q| {
                let mut labels = Labels::from_elem(q.nrows(), usize::MAX);
                // A position and an interior gap are both unknown labels.
                labels[0] = [7, 1, 9, 11][q.nrows() - 1];
                Ok(labels)
            }))
        })
    };
    let serial = StackingClassifier {
        folds: 2,
        base: vec![base(), base(), base()],
        final_estimator: meta(),
    }
    .fit(&x, &y)?;
    let bounded =
        StackingClassifier::fit_bounded(2, &[base(), base(), base()], &meta(), cap(2), &x, &y)?;
    for fit in [serial, bounded] {
        for width in [1, 2, usize::MAX] {
            let predict = |n| fit.predict_bounded(&Matrix::zeros((n, 1)), cap(width));
            assert_eq!(predict(1)?, array![7]);
            assert_eq!(predict(2), Err("unknown class prediction"));
            assert_eq!(predict(3), Err("unknown class prediction"));
            assert_eq!(predict(4)?, array![11, usize::MAX, usize::MAX, usize::MAX]);
        }
    }
    Ok(())
}

#[test]
fn invalid_regression_outputs_stop_before_the_next_stage() -> Result<()> {
    let x = array![[1.], [2.], [3.], [4.]];
    let y = x.column(0).to_owned();
    let never: Trainer<f64> = Box::new(|_, _| panic!("invalid held-out features reached meta fit"));
    for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let invalid = move || -> Predictor<f64> {
            Box::new(move |q| {
                let mut pred = Vector::zeros(q.nrows());
                pred[q.nrows() - 1] = value;
                Ok(pred)
            })
        };
        let bad: SyncTrainer<f64> = Box::new(move |_, _| Ok(invalid()));
        assert_eq!(
            StackingRegressor::fit_bounded(2, &[tagged(0.), bad], &never, cap(2), &x, &y).err(),
            Some("non-finite regression prediction")
        );
        let refit: SyncTrainer<f64> = Box::new(move |x, y| {
            if x.nrows() == 4 {
                Ok(invalid())
            } else {
                tagged(0.)(x, y)
            }
        });
        let guard: Trainer<f64> = Box::new(|_, _| {
            Ok(Box::new(|_| {
                panic!("invalid refit reached meta prediction")
            }))
        });
        let base = StackingRegressor::fit_bounded(2, &[refit], &guard, cap(2), &x, &y)?;
        let final_fit = StackingRegressor {
            folds: 2,
            base: vec![tagged(0.)],
            final_estimator: Box::new(move |_, _| Ok(invalid())),
        }
        .fit(&x, &y)?;
        for width in [1, 2, usize::MAX] {
            for fit in [&base, &final_fit] {
                assert_eq!(
                    fit.predict_bounded(&x, cap(width)),
                    Err("non-finite regression prediction")
                );
            }
        }
    }
    Ok(())
}

#[test]
fn inference_returns_the_first_error_and_skips_later_batches() -> Result<()> {
    let x = array![[1.], [2.], [3.]];
    let y = array![1., 2., 3.];
    let base = (0..3)
        .map(|j| -> Trainer<f64> {
            Box::new(move |x, y| {
                if x.nrows() < 3 {
                    return tagged(0.)(x, y);
                }
                Ok(Box::new(move |_| match j {
                    0 => Err("first"),
                    1 => Err("second"),
                    _ => panic!("later member should not run"),
                }))
            })
        })
        .collect();
    let fit = StackingRegressor {
        folds: 2,
        base,
        final_estimator: Box::new(|_, _| Ok(Box::new(|_| panic!("no valid features")))),
    }
    .fit(&x, &y)?;
    assert_eq!(fit.predict_bounded(&x, cap(2)), Err("first"));
    Ok(())
}
