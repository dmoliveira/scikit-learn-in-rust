use sklearn_rust::{
    Matrix, Result, array,
    csr::{CsrMatrix, Features},
    decomposition::{NMF, NmfInit, NmfSolver},
};

fn check_kkt(factor: &Matrix, grad: &Matrix) {
    for (&v, &g) in factor.iter().zip(grad) {
        assert!(v >= 0.);
        assert!(
            g >= -1e-6 && (v * g).abs() < 1e-6,
            "value {v}, derivative {g}"
        );
    }
}

#[test]
fn rounded_dictionaries_drive_reconstruction_and_online_updates() -> Result<()> {
    use sklearn_rust::decomposition::MiniBatchNMF;
    let x = array![[1., 2., 3.], [3., 1., 4.], [1., 5., 9.], [2., 6., 5.]];
    let round = |h: &Matrix| h.mapv(|v| f64::from(v as f32));
    let fit = NMF::new(2).fit(&x)?;
    let expected = round(fit.components());
    let fit = fit.into_f32_components()?;
    assert_eq!(fit.inverse_transform(&Matrix::eye(2))?, expected);
    let cfg = MiniBatchNMF::new(2);
    let mut online = cfg.partial_fit(&x)?.into_f32_components()?;
    let mut reference = online.clone();
    reference.partial_fit(&x)?;
    online.partial_fit_f32_with_config(&x, cfg)?;
    let next = round(reference.components());
    assert_eq!(online.inverse_transform(&Matrix::eye(2))?, next);
    let steps = online.n_steps();
    assert!(online.partial_fit_f32_with_config(&(-&x), cfg).is_err());
    assert_eq!(online.n_steps(), steps);
    assert_eq!(online.components(), &next);
    Ok(())
}

#[test]
fn reconstruction_error_includes_small_predictions_at_implicit_zeros() -> Result<()> {
    for base in [10., 1e8] {
        let x = array![[base, 0.], [base, 1.]];
        let implicit = Features::from(&x).to_csr()?;
        let explicit = CsrMatrix::new(
            (2, 2),
            vec![0, 2, 4],
            vec![0, 1, 0, 1],
            vec![base, 0., base, 1.],
        )?;
        let w = array![[1.], [1.]];
        let h = array![[base, 0.5]];
        let mut errors = Vec::new();
        for rows in [
            Features::from(&x),
            Features::from(&implicit),
            Features::from(&explicit),
        ] {
            let (fit, codes) = NMF::new(1).fit_transform_with_init(rows, Some((&w, &h)))?;
            let residual = fit.inverse_transform(&codes)? - &x;
            let direct = residual.mapv(|v| v * v).sum().sqrt();
            assert!((direct - fit.reconstruction_err).abs() < 1e-9);
            errors.push(fit.reconstruction_err);
        }
        assert!((errors[1] - errors[2]).abs() < 1e-9);
    }
    // A positive remainder can also have lost significant digits.
    let x = array![
        [4096., 0.25],
        [4096., 0.],
        [4096., 0.75],
        [4096., 0.],
        [4096., 1.25],
        [4096., 1.5],
        [4096., 0.],
    ];
    let mut cfg = NMF::new(1);
    cfg.options.max_iter = 1;
    let rows = Features::from(&x).to_csr()?;
    let (fit, codes) =
        cfg.fit_transform_with_init(&rows, Some((&Matrix::ones((7, 1)), &array![[4096., 0.5]])))?;
    let residual = fit.inverse_transform(&codes)? - &x;
    let direct = residual.mapv(|v| v * v).sum().sqrt();
    assert!((direct - fit.reconstruction_err).abs() < 1e-10);
    Ok(())
}

#[test]
fn coordinate_solution_and_held_out_codes_satisfy_nonnegative_kkt() -> Result<()> {
    let x = array![
        [2., 0., 1., 0.],
        [0., 4., 0., 3.],
        [3., 0., 1., 0.],
        [0., 1., 2., 2.],
        [0., 0., 0., 0.]
    ];
    let query = array![[1., 0., 3., 0.], [0., 1., 0., 2.], [0., 0., 0., 0.]];
    for solver in [
        NmfSolver::CoordinateDescent,
        NmfSolver::ShuffledCoordinateDescent,
    ] {
        let mut cfg = NMF::new(2);
        cfg.solver = solver;
        cfg.options.alpha_w = 0.03;
        cfg.options.alpha_h = Some(0.02);
        cfg.options.l1_ratio = 0.25;
        cfg.options.max_iter = 3000;
        cfg.options.tol = 1e-10;
        let (fit, w) = cfg.fit_transform(&x)?;
        assert!(fit.converged);
        let h = fit.components();
        let residual = fit.inverse_transform(&w)? - &x;
        assert!((residual.mapv(|v| v * v).sum().sqrt() - fit.reconstruction_err).abs() < 1e-12);
        check_kkt(&w, &(residual.dot(&h.t()) + &w * 0.09 + 0.03));
        check_kkt(h, &(w.t().dot(&residual) + h * 0.075 + 0.025));
        let z = fit.transform(&Features::from(&query).to_csr()?)?;
        check_kkt(&z, &((z.dot(h) - &query).dot(&h.t()) + &z * 0.09 + 0.03));
        assert_eq!(z.row(2).sum(), 0.);
    }
    Ok(())
}

fn divergence(x: &Matrix, y: &Matrix, beta: f64) -> f64 {
    x.iter()
        .zip(y)
        .map(|(&a, &b)| {
            if beta == 1. {
                if a == 0. { b } else { a * (a / b).ln() - a + b }
            } else if beta == 0. {
                a / b - (a / b).ln() - 1.
            } else {
                (a.powf(beta) + (beta - 1.) * b.powf(beta) - beta * a * b.powf(beta - 1.))
                    / (beta * (beta - 1.))
            }
        })
        .sum()
}

#[test]
fn beta_losses_reduce_direct_objective_and_include_implicit_zeros() -> Result<()> {
    let w = array![[1., 0.1], [0.5, 0.1], [0.6, 1.], [0.3, 1.4]];
    let h = array![[1., 0.2, 0.5], [0.4, 0.6, 1.]];
    for beta in [-0.5, 0., 0.5, 1., 1.5, 2., 3.] {
        let mut cfg = NMF {
            solver: NmfSolver::Multiplicative,
            ..Default::default()
        };
        cfg.options.beta_loss = beta;
        cfg.options.max_iter = 12;
        let mut x = array![[1., 0., 2.], [2., 1., 0.], [0., 2., 3.], [1., 2., 4.]];
        if beta <= 0. {
            x += 0.4;
        }
        let csr = Features::from(&x).to_csr()?;
        let (fit, codes) = cfg.fit_transform_with_init(&csr, Some((&w, &h)))?;
        let cost = divergence(&x, &fit.inverse_transform(&codes)?, beta);
        assert!(cost < divergence(&x, &w.dot(&h), beta));
        assert!(
            (fit.reconstruction_err.powi(2) - 2. * cost).abs() < 1e-9,
            "beta {beta}"
        );
        let dense = cfg.fit_transform_with_init(&x, Some((&w, &h)))?.0;
        assert!((fit.components() - dense.components()).mapv(f64::abs).sum() < 1e-9);
        assert!(
            (fit.transform(&x)? - fit.transform(&csr)?)
                .mapv(f64::abs)
                .sum()
                < 1e-9
        );
    }
    Ok(())
}

#[test]
fn thin_svd_in_both_orientations_and_rank_deficient_inputs() -> Result<()> {
    for (n, p) in [(5, 4), (4, 5), (53, 31), (31, 53)] {
        let x = Matrix::from_shape_fn((n, p), |(i, j)| (i + 1) as f64 * (j + 2) as f64);
        let mut cfg = NMF::new(2);
        cfg.options.init = NmfInit::Nndsvd;
        let (fit, w) = cfg.fit_transform(&Features::from(&x).to_csr()?)?;
        assert!(
            (fit.inverse_transform(&w)? - x)
                .mapv(f64::abs)
                .mean()
                .unwrap()
                < 1e-9
        );
        assert_eq!(w.column(1).sum(), 0.);
    }
    Ok(())
}

#[test]
fn wide_sparse_count_loss_avoids_dense_reconstruction() -> Result<()> {
    // The full prediction matrix would occupy 8 GB. Only one term
    // occurs in every row, so a single topic can reconstruct it exactly.
    let n = 10_000;
    let x = CsrMatrix::new((n, 100_000), (0..=n).collect(), vec![73; n], vec![2.; n])?;
    for beta in [1., 2.] {
        let mut cfg = NMF::new(1);
        cfg.solver = NmfSolver::Multiplicative;
        cfg.options.init = NmfInit::Random;
        cfg.options.beta_loss = beta;
        cfg.options.max_iter = 2;
        cfg.options.tol = 0.;
        let (fit, w) = cfg.fit_transform(&x)?;
        assert!((w[[57, 0]] * fit.components()[[0, 73]] - 2.).abs() < 1e-10);
        assert_eq!(fit.components()[[0, 71]], 0.);
        assert!(fit.reconstruction_err < 1e-4);
    }
    Ok(())
}

#[test]
fn strict_positivity_custom_shapes_and_invalid_values() -> Result<()> {
    let x = array![[0., 1.], [1., 0.]];
    let mut cfg = NMF::new(1);
    assert!(cfg.fit(&array![[-1., 0.]]).is_err());
    assert!(cfg.fit_transform_with_init(&x, Some((&x, &x))).is_err());
    assert_eq!(cfg.fit(&Matrix::zeros((2, 3)))?.reconstruction_err, 0.);
    cfg.options.beta_loss = 0.;
    assert!(cfg.fit(&Matrix::ones((2, 2))).is_err());
    cfg.solver = NmfSolver::Multiplicative;
    assert!(cfg.fit(&x).is_err());
    assert!(cfg.fit(&Features::from(&x).to_csr()?).is_err());
    assert!(
        cfg.fit(&CsrMatrix::new(
            (1, 2),
            vec![0, 2],
            vec![0, 1],
            vec![0., 1.]
        )?)
        .is_err()
    );
    assert!(cfg.fit(&Matrix::ones((2, 2)))?.transform(&x).is_err());
    Ok(())
}
