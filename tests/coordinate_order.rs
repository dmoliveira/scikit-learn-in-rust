use sklearn_rust::{
    Matrix, Result, Vector, array,
    csr::Features,
    linear_model::{
        AlphaGrid, CoordinateOrder, ElasticNet, Lasso, LassoCV, MultiTaskElasticNetCV,
        MultiTaskLasso, PathOptions,
    },
    model_selection::Split,
};

#[test]
fn random_sweeps_can_repeat_and_skip_columns() -> Result<()> {
    let x = Matrix::eye(4);
    let csr = Features::from(&x).to_csr()?;
    let y = array![1., 2., 3., 4.];
    let cfg = Lasso::new()
        .with_alpha(1. / 16.)
        .with_fit_intercept(false)
        .with_max_iter(1);
    for rows in [Features::from(&x), Features::from(&csr)] {
        let cyclic = cfg.fit_with_order(rows, &y, None, CoordinateOrder::Cyclic)?;
        assert_eq!(cyclic.coef, array![0.75, 1.75, 2.75, 3.75]);
        assert_eq!(cyclic.coef, cfg.fit(rows, &y)?.coef);
        // Seed 0 draws [1, 2, 2, 3]. Soft thresholding subtracts 4 * alpha
        // from each visited coordinate, even if the solver revisits it.
        let first = cfg.fit_with_order(rows, &y, None, CoordinateOrder::Random(0))?;
        assert_eq!(first.coef, array![0., 1.75, 2.75, 3.75]);
        assert_eq!(first.n_iter, 1);
        assert!(!first.converged && first.dual_gap > 0.);
        // Seed 2 misses column 3 for a whole sweep. A zero update alone
        // must never certify convergence while its dual constraint fails.
        let last = array![0., 0., 0., 4.];
        let missed = cfg.fit_with_order(rows, &last, None, CoordinateOrder::Random(2))?;
        assert!(!missed.converged && missed.dual_gap > 0.);
        let second =
            cfg.with_max_iter(2)
                .fit_with_order(rows, &last, None, CoordinateOrder::Random(2))?;
        assert_eq!(second.coef, array![0., 0., 0., 3.75]);
        assert!(second.converged);
    }
    Ok(())
}

#[test]
fn independent_targets_restart_the_draws_and_joint_targets_share_blocks() -> Result<()> {
    let x = Matrix::eye(4);
    let y = array![[3., 4.], [6., 8.], [9., 12.], [12., 16.]];
    let w = array![1., 2., 1., 1.];
    let order = CoordinateOrder::Random(1); // [3, 0, 1, 3]
    let cfg = ElasticNet::new()
        .with_fit_intercept(false)
        .with_max_iter(1)
        .with_alpha(0.125);
    let csr = Features::from(&x).to_csr()?;
    for rows in [Features::from(&x), Features::from(&csr)] {
        let fit = cfg.fit_multiple_with_order(rows, &y, Some(&w), order)?;
        assert_eq!(fit.coef.column(2), array![0., 0.]);
        for (t, col) in y.columns().into_iter().enumerate() {
            let single = cfg.fit_with_order(rows, &col.to_owned(), Some(&w), order)?;
            assert_eq!(fit.coef.row(t), single.coef);
            assert_eq!(fit.dual_gap[t], single.dual_gap);
        }
        let joint = MultiTaskLasso::new()
            .with_alpha(0.25)
            .with_fit_intercept(false)
            .with_max_iter(1)
            .fit_with_order(rows, &y, None, order)?;
        // Each visited block shrinks by one along the unit vector (3,4)/5.
        let expected = array![[2.4, 5.4, 0., 11.4], [3.2, 7.2, 0., 15.2]];
        assert!((&joint.coef - &expected).mapv(f64::abs).sum() < 1e-14);
    }
    Ok(())
}

#[test]
fn each_fold_advances_seeds_down_the_path_and_restarts_for_the_refit() -> Result<()> {
    let x = Matrix::from_shape_fn((8, 4), |(i, j)| f64::from(i % 4 == j));
    let y = array![1., 2., 3., 4., 1., 2., 3., 4.];
    let mut cfg = LassoCV {
        options: PathOptions {
            cv: 2,
            alphas: AlphaGrid::Fixed(vec![0.0625, 0.125]),
            fit_intercept: false,
            max_iter: 1,
            ..Default::default()
        },
        positive: false,
    };
    let order = CoordinateOrder::Random(0);
    let fit = cfg.fit_with_order(&x, &y, None, None, order)?;
    // First [1,2,2,3] leaves errors [1, .5, .5, .5]. Then [3,3,0,0]
    // revisits the two ends, keeping the warm start in the middle.
    assert_eq!(
        fit.paths[0].mse,
        array![[0.4375, 0.4375], [0.15625, 0.15625]]
    );
    assert_eq!(fit.alpha, 0.0625);
    assert_eq!(fit.coef, array![0., 1.75, 2.75, 3.75]);
    let train = (0..4).collect::<Vec<_>>();
    let test = (4..8).collect::<Vec<_>>();
    let splits = [
        Split {
            train: train.clone(),
            test: test.clone(),
        },
        Split {
            train: test,
            test: train,
        },
    ];
    cfg.options.parallel_folds = 1;
    let csr = Features::from(&x).to_csr()?;
    let serial = cfg.fit_with_order(&csr, &y, Some(&splits), None, order)?;
    assert_eq!(serial.paths[0].mse, fit.paths[0].mse);
    assert_eq!(serial.coef, fit.coef);
    Ok(())
}

#[test]
fn joint_paths_are_independent_of_fold_scheduling_and_ratio_order() -> Result<()> {
    let x = Matrix::from_shape_fn((40, 7), |(i, j)| ((i + 3) * (j + 2) % 11) as f64);
    let y = x.dot(&Matrix::from_shape_fn((7, 2), |(i, j)| (i + j) as f64));
    let w = Vector::from_shape_fn(40, |i| (i % 5) as f64);
    let mut cfg = MultiTaskElasticNetCV {
        options: PathOptions {
            alphas: AlphaGrid::Geometric {
                count: 5,
                eps: 0.001,
            },
            parallel_folds: 1,
            max_iter: 2,
            ..Default::default()
        },
        l1_ratios: vec![0.2, 0.8],
    };
    let order = CoordinateOrder::Random(u32::MAX);
    let a = cfg.fit_with_order(&x, &y, None, Some(&w), order)?;
    cfg.options.parallel_folds = 5;
    cfg.l1_ratios.reverse();
    let b = cfg.fit_with_order(&x, &y, None, Some(&w), order)?;
    for (lhs, rhs) in a.paths.iter().zip(b.paths.iter().rev()) {
        assert_eq!(lhs.mse, rhs.mse);
    }
    assert_eq!(a.coef, b.coef);
    assert_eq!(a.alpha, b.alpha);
    Ok(())
}
