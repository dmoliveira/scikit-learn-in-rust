use sklearn_rust::{
    Matrix, Result, Vector, array,
    csr::{CsrMatrix, Features},
    linear_model::{CoordinateOrder, ElasticNet, Lasso, MultiTaskElasticNet, MultiTaskLasso},
};

#[test]
fn a_second_sweep_continues_from_slopes_and_recomputes_the_intercept() -> Result<()> {
    let x = array![[1., 1.], [1., 0.], [0., 1.], [0., 0.]];
    let y = array![4., 2., 1., 0.];
    let cfg = Lasso::new()
        .with_alpha(0.125)
        .with_fit_intercept(false)
        .with_max_iter(1);
    let first = cfg.fit(&x, &y)?;
    let csr = Features::from(&x).to_csr()?;
    let second = cfg.fit_from(&csr, &y, None, CoordinateOrder::Cyclic, Some(&first.coef))?;
    // Each column has squared norm two. Subtract 4 * alpha from the
    // partial correlation and divide by two at each step.
    assert_eq!(first.coef, array![2.75, 0.875]);
    assert_eq!(second.coef, array![2.3125, 1.09375]);
    assert_eq!(second.n_iter, 1);
    assert!(!second.converged);
    let both = cfg.with_max_iter(2).fit(&x, &y)?;
    assert_eq!(second.coef, both.coef);
    assert_eq!(second.dual_gap, both.dual_gap);

    let next = array![[3., 0.], [2., 1.], [0., 2.], [2., 0.]];
    let sparse = Features::from(&next).to_csr()?;
    let w = array![2., 0., 3., 1.];
    for rows in [Features::from(&next), Features::from(&sparse)] {
        let fit = cfg.with_alpha(0.0625).with_fit_intercept(true).fit_from(
            rows,
            &y,
            Some(&w),
            CoordinateOrder::Cyclic,
            Some(&second.coef),
        )?;
        assert!((fit.coef[0] - 1.5625).abs() < 1e-13);
        assert!((fit.coef[1] - 1.1875).abs() < 1e-13);
        assert!((fit.intercept + 1.4375).abs() < 1e-13);
    }
    Ok(())
}

#[test]
fn independent_targets_and_shared_blocks_use_their_own_initial_rows() -> Result<()> {
    let x = Matrix::eye(4);
    let csr = Features::from(&x).to_csr()?;
    let y = array![[3., 4.], [6., 8.], [9., 12.], [12., 16.]];
    let start = array![[1., -2.], [0., 4.], [2., 3.], [0., 0.]].reversed_axes();
    let cfg = ElasticNet::new()
        .with_alpha(0.25)
        .with_fit_intercept(false)
        .with_max_iter(1);
    let order = CoordinateOrder::Random(0); // 1, 2, 2, 3
    for rows in [Features::from(&x), Features::from(&csr)] {
        let fit = cfg.fit_multiple_from(rows, &y, None, order, Some(&start))?;
        assert_eq!(fit.coef.column(0), start.column(0));
        for (t, col) in y.columns().into_iter().enumerate() {
            let single = cfg.fit_from(
                rows,
                &col.to_owned(),
                None,
                order,
                Some(&start.row(t).to_owned()),
            )?;
            assert_eq!(fit.coef.row(t), single.coef);
            assert_eq!(fit.dual_gap[t], single.dual_gap);
            assert!(!fit.converged[t]);
        }
        let joint = MultiTaskLasso::new()
            .with_alpha(0.25)
            .with_fit_intercept(false)
            .with_max_iter(1)
            .fit_from(rows, &y, None, order, Some(&start))?;
        let expected = array![[1., 5.4, 8.4, 11.4], [-2., 7.2, 11.2, 15.2]];
        assert!((&joint.coef - &expected).mapv(f64::abs).sum() < 1e-13);
        assert!(!joint.converged);
        let positive =
            cfg.with_positive(true)
                .fit_multiple_from(rows, &y, None, order, Some(&start))?;
        assert_eq!(positive.coef.column(0), array![1., 0.]);
    }
    assert_eq!(start.column(0), array![1., -2.]);
    Ok(())
}

#[test]
fn a_column_that_becomes_constant_loses_its_initial_slope() -> Result<()> {
    let x = array![
        [8., 0., 2., 3.],
        [8., 3., 4., 0.],
        [8., 0., 6., 4.],
        [0., 1., 0., 2.]
    ];
    let y = array![2., 7., -1., 9.];
    let w = array![1., 2., 1., 0.];
    let cfg = Lasso::new().with_alpha(0.125).with_max_iter(1);
    let order = CoordinateOrder::Random(0);
    let expected = cfg.fit_from(&x, &y, Some(&w), order, Some(&array![0., 1., 0., 2.]))?;
    let sparse = Features::from(&x).to_csr()?;
    for rows in [Features::from(&x), Features::from(&sparse)] {
        let fit = cfg.fit_from(rows, &y, Some(&w), order, Some(&array![10., 1., 0., 2.]))?;
        assert_eq!(fit.coef[0], 0.);
        assert!((&fit.coef - &expected.coef).mapv(f64::abs).sum() < 1e-12);
        assert!((fit.intercept - expected.intercept).abs() < 1e-12);
    }
    Ok(())
}

#[test]
fn large_initial_slopes_cannot_certify_a_lost_target() -> Result<()> {
    let x = array![[1.]];
    let y = array![1.];
    let cfg = Lasso::new().with_alpha(0.5).with_fit_intercept(false);
    let fit = cfg.fit_from(&x, &y, None, CoordinateOrder::Cyclic, Some(&array![1e80]))?;
    assert!(fit.converged);
    assert_eq!(fit.coef, array![0.5]);
    assert_eq!(fit.dual_gap, 0.);
    Ok(())
}

#[test]
fn reject_invalid_starts_before_using_them() -> Result<()> {
    let x = Matrix::eye(3);
    let y = Vector::ones(3);
    let cfg = Lasso::new().with_fit_intercept(false);
    let order = CoordinateOrder::Cyclic;
    for b in [
        array![1., 1.],
        array![1., 2., f64::NAN],
        array![1., f64::INFINITY, 0.],
        array![0., 1e250, 0.],
    ] {
        assert!(cfg.fit_from(&x, &y, None, order, Some(&b)).is_err());
    }
    let joint = MultiTaskElasticNet::new();
    for b in [
        Matrix::ones((3, 2)),
        Matrix::ones((2, 3)),
        Matrix::from_elem((3, 3), f64::NAN),
    ] {
        assert!(
            cfg.fit_multiple_from(&x, &x, None, order, Some(&b))
                .is_err()
        );
        assert!(joint.fit_from(&x, &x, None, order, Some(&b)).is_err());
    }
    // The start has the wrong width. Check it before preparing columns.
    let wide = CsrMatrix::new((3, 1 << 28), vec![0; 4], vec![], vec![])?;
    assert!(cfg.fit_from(&wide, &y, None, order, Some(&y)).is_err());
    assert!(
        cfg.fit_multiple_from(&wide, &x, None, order, Some(&x))
            .is_err()
    );
    Ok(())
}
