use sklearn_rust::{
    Axis, Matrix, Result, Vector, array,
    csr::{CsrMatrix, Features},
    linear_model::{
        LinearRegression, OrthogonalMatchingPursuit as Omp, OrthogonalMatchingPursuitCV as Cv,
    },
    model_selection::Split,
};

fn samples() -> (Matrix, Vector) {
    let mut x = Matrix::from_shape_fn((71, 11), |(i, j)| {
        if (i * 3 + j) % 5 < 2 {
            0.
        } else {
            (0.19 * ((i + 1) * (j + 5)) as f64).cos() + 0.5
        }
    });
    for mut r in x.rows_mut() {
        r[5] += r[0] * 0.55;
    }
    let y = &x.column(5) * 2.5 - &x.column(3) * 1.7
        + &x.column(0) * 0.81
        + Vector::from_shape_fn(x.nrows(), |i| 5. + 0.09 * (i as f64).cos());
    (x, y)
}

#[test]
fn every_step_is_least_squares_on_the_greedy_support() -> Result<()> {
    let (x, y) = samples();
    let cfg = Omp::new().with_n_nonzero_coefs(7);
    let path = cfg.path(&x, &y)?;
    let sparse = cfg.path(&Features::from(&x).to_csr()?, &y)?;
    assert_eq!(path.fit.active, sparse.fit.active);
    assert_eq!(path.fit.n_iter(), 7);
    let dense = path.coefficients();
    assert!((&dense - &sparse.coefficients()).mapv(f64::abs).sum() < 1e-11);
    let mut residual = &y - y.mean().unwrap();
    for (k, &j) in path.fit.active.iter().enumerate() {
        let corr = x.t().dot(&residual);
        assert_eq!(
            corr[j].abs(),
            corr.iter().map(|c| c.abs()).fold(0., f64::max)
        );
        let chosen = x.select(Axis(1), &path.fit.active[..=k]);
        let fit = LinearRegression.fit(&chosen, &y)?;
        let pred = x.dot(&dense.column(k)) + path.intercepts[k];
        assert!((&pred - fit.predict(&chosen)?).mapv(f64::abs).sum() < 1e-10);
        residual = &y - &pred;
        assert!(chosen.t().dot(&residual).mapv(f64::abs).sum() < 1e-10);
        assert!((residual.dot(&residual) - path.residuals[k]).abs() < 1e-10);
    }
    assert!(path.residuals.windows(2).all(|a| a[0] > a[1]));
    let tol = (path.residuals[1] + path.residuals[2]) / 2.;
    let stopped = Omp::new()
        .with_n_nonzero_coefs(1)
        .with_tol(tol)
        .fit(&x, &y)?;
    assert_eq!(stopped.n_iter(), 3);
    assert!(stopped.residual_sum_squares <= tol);
    Ok(())
}

#[test]
fn validation_projections_equal_independent_training_only_fits() -> Result<()> {
    let (x, y) = samples();
    let csr = Features::from(&x).to_csr()?;
    for intercept in [true, false] {
        let fit = Cv { cv: 4 }.select(&csr, &y, Some(6), intercept)?;
        let mut errors = Matrix::zeros((6, 4));
        for (f, test) in [0..18, 18..36, 36..54, 54..71].into_iter().enumerate() {
            let ids: Vec<_> = (0..71).filter(|i| !test.contains(i)).collect();
            let a = x.select(Axis(0), &ids);
            let b = y.select(Axis(0), &ids);
            for k in 1..=6 {
                let m = Omp::new()
                    .with_n_nonzero_coefs(k)
                    .with_fit_intercept(intercept)
                    .fit(&a, &b)?;
                let r = m.predict(&x)? - &y;
                errors[[k - 1, f]] =
                    test.clone().map(|i| r[i] * r[i]).sum::<f64>() / test.len() as f64;
            }
        }
        assert!((&errors - &fit.mse_path).mapv(f64::abs).sum() < 1e-10);
        let mse = errors.mean_axis(Axis(1)).unwrap();
        assert_eq!(
            mse[fit.n_nonzero_coefs - 1],
            mse.iter().copied().fold(f64::INFINITY, f64::min)
        );
    }
    Ok(())
}

#[test]
fn only_steps_reached_by_every_fold_can_win() -> Result<()> {
    // Orthogonal training columns enter with slopes 4, 2, 1. On the
    // held-out row the successive predictions are therefore 4, 6 and 7.
    let x = array![
        [1., 0., 0.],
        [0., 1., 0.],
        [0., 0., 1.],
        [0., 0., 0.],
        [1., 1., 1.]
    ];
    let csr = Features::from(&x).to_csr()?;
    for plan in 0..64 {
        let lengths = [plan % 4, plan / 4 % 4, plan / 16];
        let folds = lengths.map(|n| Split {
            train: (0..n).chain([3]).collect(),
            test: vec![4],
        });
        let common = *lengths.iter().min().unwrap();
        // At 5 and 6.5 the two closest predictions are equally good.
        for (target, optimum) in [(4., 1), (5., 1), (6., 2), (6.5, 2), (7., 3)] {
            let y = array![4., 2., 1., 0., target];
            for design in [Features::from(&x), Features::from(&csr)] {
                let fit = Cv::default().select_with_splits(design, &y, &folds, Some(3), false)?;
                assert_eq!(fit.n_nonzero_coefs, common.min(optimum));
                assert_eq!(fit.mse_path.dim(), (common, 3));
                for ((i, _), &v) in fit.mse_path.indexed_iter() {
                    assert_eq!(v, (target - [4., 6., 7.][i]).powi(2));
                }
            }
        }
    }
    Ok(())
}

#[test]
fn rank_deficiency_zeros_and_scale_do_not_add_spurious_atoms() -> Result<()> {
    let x = array![
        [-1., -1., 0., 1.],
        [1., 1., 0., 1.],
        [-1., -1., 0., 1.],
        [1., 1., 0., 1.]
    ];
    let y = array![-2., 4., -1., 5.];
    for scale in [1e-12, 1., 1e12] {
        let m = Omp::new().with_n_nonzero_coefs(4).fit(&(&x * scale), &y)?;
        assert_eq!(m.active, [0]);
        assert!((m.coef[0] * scale - 3.).abs() < 1e-12);
    }
    let fixed = Vector::from_elem(4, 1.2);
    let empty = Cv { cv: 2 }.select(&x, &fixed, None, true)?;
    assert!(empty.mse_path.is_empty());
    assert_eq!(empty.fit.predict(&x)?, fixed);
    assert!(Omp::new().with_tol(-1.).fit(&x, &y).is_err());
    assert!(Omp::new().with_n_nonzero_coefs(5).fit(&x, &y).is_err());
    assert!(Cv { cv: 1 }.fit(&x, &y).is_err());
    Ok(())
}

#[test]
fn near_collinear_columns_and_a_wide_sparse_dictionary() -> Result<()> {
    let x = array![
        [-1., -1.00000001],
        [-1., -0.99999999],
        [1., 0.99999999],
        [1., 1.00000001]
    ];
    let y = array![1., -1., 1., -1.];
    let fit = Omp::new().with_n_nonzero_coefs(2).fit(&x, &y)?;
    assert_eq!(fit.n_iter(), 2);
    assert!((fit.predict(&x)? - y).mapv(f64::abs).sum() < 2e-7);

    let n = 64;
    let p = 150_000;
    let x = CsrMatrix::new(
        (n, p),
        (0..=n).collect(),
        (0..n).map(|i| if i % 2 == 0 { 7 } else { p - 1 }).collect(),
        (0..n).map(|i| if i % 4 < 2 { 1. } else { -1. }).collect(),
    )?;
    let y = Vector::from_shape_fn(n, |i| [5., 0., -1., 4.][i % 4]);
    let path = Omp::new().with_tol(1e-12).path(&x, &y)?;
    assert_eq!(path.fit.active, [7, p - 1]);
    assert_eq!(path.weights.iter().map(Vec::len).sum::<usize>(), 3);
    assert!((path.fit.predict(&x)? - y).mapv(f64::abs).sum() < 1e-10);
    Ok(())
}
