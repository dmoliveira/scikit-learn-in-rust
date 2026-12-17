use sklearn_rust::{
    Axis, Labels, Matrix, Result, Vector, array,
    csr::Features,
    linear_model::{
        AlphaGrid, LarsCV, LarsOptions, LassoCV, LassoLarsCV, LogisticRegression,
        LogisticRegressionCV, LogisticScore, MultiTaskLassoCV, OrthogonalMatchingPursuitCV,
        PathOptions, RidgeCV, RidgeClassifierCV,
    },
    model_selection::{Split, time_series_split},
};

// The held-out residuals have finite squares, but summing eight copies
// overflows for every candidate. Repeating a split must preserve its winner.
fn repeated_holdout() -> (Matrix, Vector, Vec<Split>) {
    let x = array![[1., 0.], [0., 1.], [1., 1.]];
    let y = array![2e153, 1e153, 1e154];
    let split = Split {
        train: vec![0, 1],
        test: vec![2],
    };
    (x, y, vec![split; 8])
}

#[test]
fn coordinate_paths_keep_the_better_penalty_when_finite_losses_overflow_a_sum() -> Result<()> {
    let (x, y, folds) = repeated_holdout();
    let targets = Matrix::from_shape_fn((3, 2), |(i, j)| y[i] * [1., 0.25][j]);
    let options = PathOptions {
        fit_intercept: false,
        alphas: AlphaGrid::Fixed(vec![1e153, 2.5e152]),
        ..Default::default()
    };
    let single = LassoCV {
        options: options.clone(),
        ..Default::default()
    };
    let joint = MultiTaskLassoCV { options };
    let csr = Features::from(&x).to_csr()?;
    for design in [Features::from(&x), Features::from(&csr)] {
        // The larger penalty erases both slopes; the smaller one leaves
        // a validation residual of 8e153 instead of 1e154.
        let fit = single.fit_with_splits(design, &y, &folds, None)?;
        assert_eq!(fit.alpha, 2.5e152);
        assert!(fit.paths[0].mse.row(1).iter().all(|&v| v == 8e153 * 8e153));
        let many = joint.fit_with_splits(design, &targets, &folds, None)?;
        assert_eq!(many.alpha, 2.5e152);
        assert!(many.paths[0].mse.iter().all(|v| v.is_finite()));
    }
    Ok(())
}

#[test]
fn only_the_selected_rows_set_coordinate_weight_scales() -> Result<()> {
    let x = array![[-1.], [1.], [1.], [1.], [0.]];
    let y = array![-1., 1., 0., 0.75, 0.];
    let sparse = Features::from(&x).to_csr()?;
    let split = [Split {
        train: vec![1, 0],
        test: vec![3, 2],
    }];
    let cfg = LassoCV {
        options: PathOptions {
            fit_intercept: false,
            alphas: AlphaGrid::Fixed(vec![0.5, 0.625]),
            ..Default::default()
        },
        ..Default::default()
    };
    // Equal training weights give slope 1-alpha. Validation targets 0
    // and 3/4 prefer slope 3/8; an unused row used to reverse that choice.
    for input in [Features::from(&x), Features::from(&sparse)] {
        for (train, test) in [(1., 3e-16), (1e-300, 1.), (1., f64::from_bits(1))] {
            let w = array![train, train, test, test, 1e308];
            let fit = cfg.fit_with_splits(input, &y, &split, Some(&w))?;
            assert_eq!(fit.paths[0].mse, array![[9. / 64.], [10. / 64.]]);
            assert_eq!(fit.alpha, 0.625);
            assert_eq!(fit.coef, array![0.]); // The refit sees all five rows.
        }
    }
    Ok(())
}

#[test]
fn coordinate_loss_divides_by_each_fold_mass_and_target_count_before_overflow() -> Result<()> {
    let scale = 2_f64.powi(500);
    let x = array![[-1.], [1.], [4096.], [4096.]];
    let y = array![-scale, scale, 0., 0.];
    let joint = Matrix::from_shape_fn((4, 2), |(i, t)| if t == 0 { y[i] } else { 0. });
    let split = [Split {
        train: vec![1, 0],
        test: vec![2, 3],
    }];
    let options = PathOptions {
        fit_intercept: false,
        alphas: AlphaGrid::Fixed(vec![0.5 * scale, 0.25 * scale]),
        ..Default::default()
    };
    let single = LassoCV {
        options: options.clone(),
        ..Default::default()
    };
    let many = MultiTaskLassoCV { options };
    // The larger residual has a finite square, but two copies overflow.
    let expected = array![[(2048. * scale).powi(2)], [(3072. * scale).powi(2)]];
    assert_eq!(
        single.fit_with_splits(&x, &y, &split, None)?.paths[0].mse,
        expected
    );
    // Even the first response's squared error alone can exceed MAX.
    let mut x = x;
    x.column_mut(0).slice_mut(ndarray::s![2..]).fill(6144.);
    let fit = many.fit_with_splits(&x, &joint, &split, None)?;
    assert_eq!(fit.alpha, 0.5 * scale);
    assert_eq!(fit.paths[0].mse, expected * 1.125);
    assert!(single.fit_with_splits(&x, &y, &split, None).is_err());
    Ok(())
}

#[test]
fn tiny_validation_weight_still_counts_against_a_large_prediction() -> Result<()> {
    let cfg = LassoCV {
        options: PathOptions {
            fit_intercept: false,
            alphas: AlphaGrid::Fixed(vec![1.5, 1.]),
            ..Default::default()
        },
        ..Default::default()
    };
    let split = [Split {
        train: vec![0, 1],
        test: vec![2, 3, 4],
    }];
    // At slope b the weighted MSE rounds to (b-1)^2 + b^2. The tiny
    // weight on row 3 can vanish under division by the largest weight.
    let y = array![-2., 2., 1., 0., f64::MAX];
    for power in [500, 512, 600, 900, 1022] {
        let hi = 2_f64.powi(power);
        let x = array![[-1.], [1.], [1.], [hi], [-f64::MAX]];
        let w = array![1., 1., hi, hi.recip(), 0.];
        let sparse = Features::from(&x).to_csr()?;
        for input in [Features::from(&x), Features::from(&sparse)] {
            let fit = cfg.fit_with_splits(input, &y, &split, Some(&w))?;
            assert_eq!(fit.paths[0].mse, array![[0.5], [1.]]);
            assert_eq!(fit.alpha, 1.5);
        }
    }
    Ok(())
}

#[test]
fn lars_keeps_the_winning_knot_and_interpolated_penalty_on_repeated_folds() -> Result<()> {
    let (x, y, folds) = repeated_holdout();
    let opts = LarsOptions {
        fit_intercept: false,
        ..Default::default()
    };
    let auto = LarsCV::default().select_with_splits(&x, &y, &folds, opts, 100)?;
    assert_eq!(auto.alpha, 0.);
    let grid = LassoLarsCV {
        alphas: vec![1e153, 2.5e152],
        ..Default::default()
    };
    let fixed = grid.select_with_splits(&x, &y, &folds, opts, 100)?;
    assert_eq!(fixed.alpha, 2.5e152);
    Ok(())
}

#[test]
fn pursuit_never_substitutes_an_empty_path_for_a_finite_validation_winner() -> Result<()> {
    let (x, y, folds) = repeated_holdout();
    let fit = OrthogonalMatchingPursuitCV::default().select_with_splits(
        &x,
        &y,
        &folds,
        Some(2),
        false,
    )?;
    assert_eq!(fit.mse_path.dim(), (2, folds.len()));
    for errors in fit.mse_path.columns() {
        assert!(errors[1] < errors[0] && errors[0].is_finite());
    }
    assert_eq!(fit.n_nonzero_coefs, 2);
    Ok(())
}

#[test]
fn ridge_fold_keeps_a_target_whose_weight_share_rounds_to_zero() -> Result<()> {
    // Slope = 1/(1+alpha). Only the light row has an error, and its
    // weight occurs in both the loss and the target scatter.
    let x = array![[1.], [0.], [0.], [1.]];
    let y = x.column(0).to_owned();
    let w = array![1., 1., 2_f64.powi(800), 2_f64.powi(-300)];
    let cfg = RidgeCV {
        fit_intercept: false,
        ..RidgeCV::new([3., 1.])
    };
    for test in [vec![2, 3], vec![3, 2]] {
        let split = Split {
            train: vec![0, 1],
            test,
        };
        let fit = cfg.fit_with_splits(&x, &y, &[split], Some(&w))?;
        assert_eq!(fit.alpha, array![1.]);
        assert!((fit.scores[[0, 0]] - 7. / 16.).abs() < 1e-14);
        assert!((fit.scores[[1, 0]] - 0.75).abs() < 1e-14);
        assert!((fit.coef[0] - 0.5).abs() < 1e-14);
    }
    Ok(())
}

#[test]
fn repeating_a_response_cannot_overflow_a_finite_ridge_fold_score() -> Result<()> {
    let x = array![[1.], [0.], [0.], [1.]];
    let y = array![1e154, 0., 0., 1.];
    let split = [Split {
        train: vec![0, 1],
        test: vec![2, 3],
    }];
    let cfg = RidgeCV {
        fit_intercept: false,
        ..RidgeCV::new([0.125, 0.25])
    };
    // At penalty 1/4 the validation residual is approximately -8e153,
    // with target scatter 1/2. Two copies of the score already overflow.
    let single = cfg.fit_with_splits(&x, &y, &split, None)?;
    assert_eq!(single.alpha, array![0.25]);
    assert!((single.best_score[0] / -1.28e308 - 1.).abs() < 1e-14);
    for width in [2, 5, 19] {
        let repeated = Matrix::from_shape_fn((4, width), |(i, _)| y[i]);
        let fit = cfg.solve_with_splits(&x, repeated.view(), &split, None)?;
        assert_eq!(fit.scores, single.scores);
        assert_eq!(fit.alpha, single.alpha);
    }
    Ok(())
}

#[test]
fn perfect_ridge_folds_have_unit_mean_at_every_repetition() -> Result<()> {
    let x = array![[-1.], [1.], [-1.], [1.]];
    let y = array![7, 11, 7, 11];
    let splits = vec![
        Split {
            train: vec![0, 1],
            test: vec![2, 3],
        };
        11
    ];
    for n in [3, 7, 9, 11] {
        let cls = RidgeClassifierCV::new([2., 1.]).fit_with_splits(&x, &y, &splits[..n], None)?;
        assert_eq!(cls.best_score, array![1.]);
        assert_eq!(cls.alpha, array![2.]);
        let reg =
            RidgeCV::new([0.]).fit_with_splits(&x, &x.column(0).to_owned(), &splits[..n], None)?;
        assert_eq!(reg.best_score, array![1.]);
    }
    Ok(())
}

#[test]
fn gap_and_future_rows_change_the_full_refit_but_not_the_window() -> Result<()> {
    let times: Vec<_> = (0..12).map(f64::from).collect();
    let splits = time_series_split(&times, 2, 1)?;
    let x = Matrix::from_shape_fn((12, 2), |(i, j)| (i % (j + 3)) as f64);
    let y = Vector::from_shape_fn(12, |i| 1. + 2. * x[[i, 0]] - x[[i, 1]]);
    let cfg = LassoCV {
        options: PathOptions {
            alphas: AlphaGrid::Fixed(vec![0.5, 0.05]),
            ..Default::default()
        },
        ..Default::default()
    };
    let mut changed = y.clone();
    changed[3] += 500.; // gap
    changed[11] -= 200.; // after the first test
    let sparse = Features::from(&x).to_csr()?;
    for design in [Features::from(&x), Features::from(&sparse)] {
        let a = cfg.fit_with_splits(design, &y, &splits[..1], None)?;
        let b = cfg.fit_with_splits(design, &changed, &splits, None)?;
        assert_eq!(a.paths[0].mse.dim(), (2, 1));
        assert_eq!(a.paths[0].mse.column(0), b.paths[0].mse.column(0));
        assert_ne!(a.coef, b.coef);
    }
    Ok(())
}

#[test]
fn ordered_window_crosses_parallel_logit_shards() -> Result<()> {
    let x = Matrix::from_shape_fn((10_031, 5), |(i, j)| ((1 + i * (j + 2)) as f64).sin());
    let y = Labels::from_shape_fn(x.nrows(), |i| {
        usize::from(x[[i, 1]] + (i as f64).cos() > 0.2)
    });
    let train: Vec<_> = (0..9_500).rev().step_by(2).collect();
    let test: Vec<_> = (9_700..x.nrows()).rev().collect();
    let independent = LogisticRegression::new()
        .with_alpha(3.)
        .with_tol(1e-9)
        .fit(&x.select(Axis(0), &train), &y.select(Axis(0), &train))?;
    let score = independent.score(
        &x.select(Axis(0), &test),
        &y.select(Axis(0), &test),
        None,
        LogisticScore::NegLogLoss,
    )?;
    let cfg = LogisticRegressionCV {
        alphas: vec![3.],
        refit: false,
        scoring: LogisticScore::NegLogLoss,
        tol: 1e-9,
        ..Default::default()
    };
    let model = cfg.fit_with_splits(&x, &y, &[Split { train, test }], None)?;
    assert_eq!(model.weight_matrix(), independent.weight_matrix());
    assert_eq!(model.intercept_vec(), independent.intercept_vec());
    assert!((model.scores[[0, 0, 0]] - score).abs() < 1e-14);
    Ok(())
}

#[test]
fn explicit_ridge_reuses_holdouts_but_rejects_leaks_and_deleted_errors() -> Result<()> {
    let x = array![[0.], [1.], [2.], [3.], [4.]];
    let y = array![0., 1., 2., 3., 4.];
    let mut cfg = RidgeCV::new([0., 1.]);
    let split = Split {
        train: vec![4, 0],
        test: vec![1, 2],
    };
    let repeated = vec![split.clone(); 7];
    let fit = cfg.fit_with_splits(&x, &y, &repeated, None)?;
    assert_eq!(fit.alpha[0], 0.);
    assert!((fit.best_score[0] - 1.).abs() < 1e-12);
    assert!(cfg.fit_with_splits(&x, &y, &[], None).is_err());
    for test in [vec![], vec![2], vec![1, 1], vec![4, 3], vec![1, usize::MAX]] {
        let bad = Split {
            test,
            ..split.clone()
        };
        assert!(
            cfg.fit_with_splits(&x, &y, &[split.clone(), bad], None)
                .is_err()
        );
    }
    cfg.store_cv_results = true;
    assert!(cfg.fit_with_splits(&x, &y, &repeated, None).is_err());
    Ok(())
}
