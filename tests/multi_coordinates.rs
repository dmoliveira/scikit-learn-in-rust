use sklearn_rust::{
    Matrix, Result, Vector, array,
    csr::{CsrMatrix, Features},
    linear_model::{ElasticNet, Lasso, MultiTaskLasso},
};

#[test]
fn independent_thresholds_differ_from_a_joint_block_shrinkage() -> Result<()> {
    let x = array![[-1., 0.], [1., 0.], [0., -1.], [0., 1.]];
    let y = array![[-1., -2.], [1., 2.], [0., -1.], [0., 1.]];
    let rows = Features::from(&x).to_csr()?;
    // Each squared norm is two. Subtract n*alpha = 0.5 independently
    // from the absolute correlations [[2,0],[4,2]], then divide by two.
    let m = Lasso::new()
        .with_alpha(0.125)
        .fit_multiple(&rows, &y, None)?;
    assert_eq!(m.coef, array![[0.75, 0.], [1.75, 0.75]]);
    assert_eq!(m.intercept, array![0., 0.]);
    assert_eq!(m.converged, [true, true]);
    assert_eq!(m.n_iter, [2, 2]);
    assert_eq!(m.dual_gap, array![0., 0.]);
    assert!((m.score(&x, &y)? - 0.95625).abs() < 1e-14);
    let joint = MultiTaskLasso::new().with_alpha(0.125).fit(&rows, &y)?;
    assert!((joint.coef[[0, 0]] - m.coef[[0, 0]]).abs() > 0.1);

    let net = ElasticNet::new()
        .with_alpha(0.125)
        .fit_multiple(&x, &y, None)?;
    assert_eq!(net.coef, array![[7. / 9., 0.], [5. / 3., 7. / 9.]]);
    assert_eq!(net.predict(&rows)?, net.predict(&x)?);
    Ok(())
}

#[test]
fn reuse_matches_each_scalar_solve_and_its_own_stopping_test() -> Result<()> {
    let x = Matrix::from_shape_fn((97, 9), |(i, j)| {
        if j == 0 {
            8.
        } else if (i + j) % 4 == 0 {
            0.
        } else {
            ((i * j + 3 * j + 1) % 17) as f64 - 7.
        }
    });
    let y = Matrix::from_shape_fn((4, x.nrows()), |(j, i)| match j {
        0 => 0.,
        1 => (x[[i, 1]] * 4. - x[[i, 3]]) * 1e5 + 1e8,
        2 => 3. - x[[i, 1]] + x[[i, 5]] * 0.25,
        _ => 0.002 * x[[i, 1]],
    })
    .reversed_axes();
    let w = Vector::from_shape_fn(x.nrows(), |i| -((i % 7) as f64));
    let rows = Features::from(&x).to_csr()?;
    for train in [Features::from(&x), Features::from(&rows)] {
        for weights in [None, Some(&w)] {
            for intercept in [false, true] {
                for positive in [false, true] {
                    for steps in [1, 1000] {
                        let cfg = ElasticNet::new()
                            .with_positive(positive)
                            .with_fit_intercept(intercept)
                            .with_max_iter(steps)
                            .with_tol(1e-10)
                            .with_alpha(0.015);
                        let fit = cfg.fit_multiple(train, &y, weights)?;
                        assert!(fit.converged[0]);
                        if steps == 1 {
                            assert!(!fit.converged[1]);
                        }
                        for (j, column) in y.columns().into_iter().enumerate() {
                            let t = column.to_owned();
                            let single = match weights {
                                Some(w) => cfg.fit_with_sample_weight(train, &t, w)?,
                                None => cfg.fit(train, &t)?,
                            };
                            assert_eq!(fit.coef.row(j), single.coef);
                            assert_eq!(fit.intercept[j], single.intercept);
                            assert_eq!(fit.n_iter[j], single.n_iter);
                            assert_eq!(fit.dual_gap[j], single.dual_gap);
                            assert_eq!(fit.converged[j], single.converged);
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
fn offsets_masked_outliers_and_one_column_shapes() -> Result<()> {
    let x = array![[0., 0.], [1., 1.], [2., 0.], [3., 0.], [4., 1.], [0., 0.]];
    let shift = 2_f64.powi(53);
    let mut y = array![[1., 0.], [2., 2.], [3., 4.], [4., 6.], [5., 10.], [0., 0.]];
    y.column_mut(1).mapv_inplace(|v| v + shift);
    y.row_mut(5).fill(-f64::MAX);
    let w = array![1., 1., 1., 1., 1., 0.];
    let cfg = Lasso::new().with_alpha(0.125);
    let fit = cfg.fit_multiple(&x, &y, Some(&w))?;
    let single = cfg.fit_with_sample_weight(&x, &y.column(1).to_owned(), &w)?;
    assert_eq!(single.coef, fit.coef.row(1));
    let only = cfg.fit_multiple(&x, &x.select(sklearn_rust::Axis(1), &[1]), Some(&w))?;
    assert_eq!(only.predict(&x)?.dim(), (6, 1));
    assert_eq!(only.coef.dim(), (1, 2));
    Ok(())
}

#[test]
fn later_output_errors_are_propagated_before_returning_a_model() -> Result<()> {
    let x = array![[1.], [2.], [3.]];
    let y = array![[1., 3.], [2., 4.], [3., 5.]];
    let cfg = ElasticNet::new();
    for bad in [
        Matrix::zeros((3, 0)),
        Matrix::zeros((2, 3)),
        array![[1., 3.], [2., f64::NAN], [3., 5.]],
        array![[1., 3.], [2., 1e300], [3., 5.]],
    ] {
        assert!(cfg.fit_multiple(&x, &bad, None).is_err());
    }
    for w in [array![0., 0., 0.], array![1., -1., 1.], array![1., 2.]] {
        assert!(cfg.fit_multiple(&x, &y, Some(&w)).is_err());
    }
    assert!(cfg.with_l1_ratio(1.1).fit_multiple(&x, &y, None).is_err());
    assert!(cfg.fit_multiple(&x, &y, None)?.predict(&y).is_err());
    let huge = CsrMatrix::new((3, usize::MAX), vec![0; 4], vec![], vec![])?;
    assert!(cfg.fit_multiple(&huge, &y, None).is_err());
    Ok(())
}

#[cfg(feature = "serde")]
#[test]
fn fitted_matrix_uses_the_checked_linear_checkpoint() -> Result<()> {
    use sklearn_rust::linear_model::MultiLinearModel;
    let x = array![[1.], [2.], [3.]];
    let y = array![[1., 3.], [2., 4.], [3., 5.]];
    let fit = Lasso::new().with_alpha(0.25).fit_multiple(&x, &y, None)?;
    let mut value = serde_json::to_value(&fit.model).unwrap();
    let restored: MultiLinearModel = serde_json::from_value(value.clone()).unwrap();
    assert_eq!(restored.predict(&x)?, fit.predict(&x)?);
    value["intercept"]["dim"] = serde_json::json!([1]);
    value["intercept"]["data"] = serde_json::json!([0.]);
    assert!(serde_json::from_value::<MultiLinearModel>(value).is_err());
    Ok(())
}
