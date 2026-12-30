use sklearn_rust::{
    Matrix, Result, array,
    cross_decomposition::{CCA, PLSCanonical, PLSRegression, PLSSVD, PlsAlgorithm, PlsOptions},
};

fn close(a: &Matrix, b: &Matrix, tol: f64) {
    assert_eq!(a.dim(), b.dim());
    let err = (a - b).mapv(f64::abs).sum();
    assert!(err < tol, "absolute error {err} >= {tol}");
}

fn paired(n: usize) -> (Matrix, Matrix) {
    let x = Matrix::from_shape_fn((n, 3), |(i, j)| {
        let t = i as f64;
        [
            (0.13 * t).sin() + 3.,
            (0.37 * t).cos() * 7.,
            (0.86 * t).sin() - 1.,
        ][j]
    });
    let y = x.dot(&array![[2., -0.1], [0.3, 1.], [-4., 2.]]) + array![5., -2.];
    (x, y)
}

#[test]
fn orthogonal_starting_columns_do_not_hide_the_next_response() -> Result<()> {
    let x = array![[-1.], [0.], [1.]];
    let q = array![[2.]];
    let orthogonal = array![[1., 2.], [-2., -4.], [1., 2.]];
    let mut canonical = PLSCanonical::new(1);
    let mut regression = PLSRegression::new(1);
    for scale in [false, true] {
        canonical.options.scale = scale;
        regression.options.scale = scale;
        for fit in [
            regression.fit(&x, &orthogonal)?,
            canonical.fit(&x, &orthogonal)?,
        ] {
            assert!(fit.iterations.is_empty());
            assert_eq!(fit.x.scores, Matrix::zeros((3, 1)));
        }
        for signal in 0..3 {
            let y = Matrix::from_shape_fn((3, 3), |(i, j)| {
                if j == signal {
                    x[[i, 0]]
                } else {
                    orthogonal[[i, j % 2]]
                }
            });
            let fit = regression.fit(&x, &y)?;
            assert_eq!(fit.iterations.len(), 1);
            let expected =
                Matrix::from_shape_fn((1, 3), |(_, j)| if j == signal { 2. } else { 0. });
            close(&fit.predict(&q)?, &expected, 1e-10);
            assert!((fit.score(&x, &y)? - 1. / 3.).abs() < 1e-10);
            let iterative = canonical.fit(&x, &y)?;
            let direct = PLSCanonical {
                algorithm: PlsAlgorithm::Svd,
                ..canonical
            }
            .fit(&x, &y)?;
            assert!((iterative.x.scores.mapv(|s| s * s).sum() - 2.).abs() < 1e-10);
            close(&iterative.x.scores, &direct.x.scores, 1e-10);
        }
    }
    Ok(())
}

#[test]
fn regression_recovers_two_responses_and_scores_held_out_rows() -> Result<()> {
    let (x, y) = paired(65);
    let q = array![[2., -3., -1.], [4., 5., 0.], [3., 0., -1.5]];
    let truth = array![[12.1, -7.2], [14.5, 2.6], [17., -5.3]];
    let model = PLSRegression::new(3).fit(&x, &y)?;
    close(&model.predict(&q)?, &truth, 1e-10);
    close(
        &model.coefficients(),
        &array![[2., 0.3, -4.], [-0.1, 1., 2.]],
        1e-10,
    );
    close(&model.inverse_transform(&model.transform(&q)?)?, &q, 1e-10);
    assert!((model.score(&q, &truth)? - 1.).abs() < 1e-13);
    let single = PLSRegression::new(3).fit_vector(&x, &y.column(0).to_owned())?;
    assert_eq!(single.iterations, [1, 1, 1]);
    close(
        &single.predict(&q)?,
        &truth.select(sklearn_rust::Axis(1), &[0]),
        1e-10,
    );
    Ok(())
}

#[test]
fn canonical_solvers_agree_and_deflation_removes_the_fitted_scores() -> Result<()> {
    let (x, y) = paired(80);
    let mut cfg = PLSCanonical::new(2);
    cfg.options.tol = 1e-20;
    let iter = cfg.fit(&x, &y)?;
    cfg.algorithm = PlsAlgorithm::Svd;
    let direct = cfg.fit(&x, &y)?;
    assert!(direct.iterations.is_empty());
    assert_eq!(iter.iterations.len(), 2);
    close(&iter.x.weights, &direct.x.weights, 1e-8);
    close(&iter.y.weights, &direct.y.weights, 1e-8);
    for (a, block) in [(&x, &direct.x), (&y, &direct.y)] {
        let z = block.transform(a)?;
        close(&z, &block.scores, 1e-10);
        assert!(z.column(0).dot(&z.column(1)).abs() < 1e-11);
        let remaining = a - &block.inverse_transform(&z)?;
        close(
            &z.t().dot(&remaining),
            &Matrix::zeros((2, a.ncols())),
            1e-10,
        );
    }
    Ok(())
}

#[test]
fn correlation_finds_a_shared_signal_with_redundant_predictors() -> Result<()> {
    let x = Matrix::from_shape_fn((70, 3), |(i, j)| {
        let t = i as f64;
        [t.sin(), 2. * t.sin(), (0.3 * t).cos()][j]
    });
    let y = Matrix::from_shape_fn((70, 2), |(i, j)| {
        let t = i as f64;
        if j == 0 {
            8. * t.sin() - 3. * (0.3 * t).cos() + 0.1 * t.cos()
        } else {
            t.cos()
        }
    });
    let mut cfg = CCA::new(1);
    cfg.options.tol = 1e-22;
    let fit = cfg.fit(&x, &y)?;
    let t = fit.x.scores.column(0);
    let u = fit.y.scores.column(0);
    let r = t.dot(&u) / (t.dot(&t) * u.dot(&u)).sqrt();
    assert!((r - 1.).abs() < 1e-12);
    assert!((fit.x.weights[[0, 0]] - fit.x.weights[[1, 0]]).abs() < 1e-12);
    Ok(())
}

#[test]
fn canonical_correlations_survive_multiple_deflations() -> Result<()> {
    // Orthogonal harmonics and independent noise in each response give
    // known canonical correlations. Mixing columns changes the weights only.
    let r = [0.98_f64, 0.8, 0.6, 0.35];
    let phase = |i: usize, j: usize| std::f64::consts::TAU * (i * (j + 1)) as f64 / 89.;
    let x = Matrix::from_shape_fn((89, 4), |(i, j)| phase(i, j).cos());
    let y = Matrix::from_shape_fn((89, 4), |(i, j)| {
        r[j] * x[[i, j]] + (1. - r[j] * r[j]).sqrt() * phase(i, j).sin()
    });
    let mix = array![
        [3., -1., 2., 4.],
        [1., 2., 3., 1.],
        [1., 1., 2., 2.],
        [2., 4., -2., 1.]
    ];
    let mut cfg = CCA::new(4);
    cfg.options.tol = 1e-23;
    let m = cfg.fit(&x.dot(&mix), &y.dot(&mix.t()))?;
    for (j, &expected) in r.iter().enumerate() {
        let a = m.x.scores.column(j);
        let b = m.y.scores.column(j);
        let actual = a.dot(&b) / (a.dot(&a) * b.dot(&b)).sqrt();
        assert!((actual - expected).abs() < 1e-11, "axis {j}: {actual}");
        let cosine = a.dot(&x.column(j)) / (a.dot(&a) * x.column(j).dot(&x.column(j))).sqrt();
        assert!((cosine.abs() - 1.).abs() < 1e-11, "axis {j}: {cosine}");
    }
    Ok(())
}

#[test]
fn paired_svd_diagonalizes_the_cross_product() -> Result<()> {
    let (x, y) = paired(63);
    let fit = PLSSVD {
        n_components: 2,
        scale: false,
    }
    .fit(&x, &y)?;
    let a = fit.transform(&x)?;
    let b = fit.transform_targets(&y)?;
    let cross = a.t().dot(&b);
    assert!(cross[[0, 0]] > cross[[1, 1]] && cross[[1, 1]] > 0.);
    assert!(cross[[0, 1]].abs() + cross[[1, 0]].abs() < 1e-10);
    let expected = (&x - &fit.x.mean).t().dot(&(&y - &fit.y.mean));
    close(
        &fit.x_weights.dot(&cross).dot(&fit.y_weights.t()),
        &expected,
        1e-10,
    );
    Ok(())
}

#[test]
fn wide_blocks_use_a_sample_sized_core_and_factored_predictions() -> Result<()> {
    // Forming the 20,000 × 15,000 cross product would need 2.4 GB.
    let x = Matrix::from_shape_fn((6, 20_000), |(i, j)| {
        (i as f64 - 2.) * (1. + (j % 5) as f64)
    });
    let y = Matrix::from_shape_fn((6, 15_000), |(i, j)| {
        (8. - i as f64) * (1. + (j % 3) as f64)
    });
    let svd = PLSSVD::new(1).fit(&x, &y)?;
    let a = svd.transform(&x)?;
    let b = svd.transform_targets(&y)?;
    close(
        &(&a / (20_000_f64).sqrt()),
        &(&b / (15_000_f64).sqrt()),
        1e-10,
    );
    let model = PLSRegression::new(1).fit(&x, &y)?;
    close(&model.predict(&x)?, &y, 1e-6);
    Ok(())
}

#[test]
fn constant_columns_and_invalid_settings() -> Result<()> {
    let (x, y) = paired(70);
    let target = Matrix::from_elem((70, 1), 0.1);
    let fit = PLSRegression::new(2).fit(&x, &target)?;
    assert!(fit.iterations.is_empty());
    assert_eq!(fit.predict(&x)?, target);
    assert!(fit.predict(&y).is_err());
    assert!(fit.score(&x, &y).is_err());
    assert!(PLSSVD::new(3).fit(&x, &y).is_err());
    assert!(CCA::new(0).fit(&x, &y).is_err());
    assert!(
        PLSRegression::new(2)
            .fit(&x, &Matrix::zeros((2, 1)))
            .is_err()
    );
    assert!(PLSCanonical::new(1).fit(&x, &(&y * f64::NAN)).is_err());
    let bad = PlsOptions {
        tol: -1.,
        ..Default::default()
    };
    assert!(CCA { options: bad }.fit(&x, &y).is_err());
    Ok(())
}

#[test]
fn weighted_r2_weights_rows_before_averaging_targets() -> Result<()> {
    let x = array![[0.], [1.], [2.], [3.]];
    let y = array![[1., 0.], [3., -1.], [5., -2.], [7., -3.]];
    let model = PLSRegression::new(1).fit(&x, &y)?;
    let truth = array![[1., 0.], [3., -1.], [5., 0.], [100., 11.]];
    let w = array![1., 2., 1., 0.];
    let score = model.score_with_sample_weight(&x, &truth, &w)?;
    // Output 0 is exact. Output 1 has weighted mean -0.5, SSE 4 and SST 1.
    assert!((score + 1.).abs() < 1e-12);
    let repeated = |a: &Matrix| a.select(sklearn_rust::Axis(0), &[0, 1, 1, 2]);
    assert!((score - model.score(&repeated(&x), &repeated(&truth))?).abs() < 1e-12);
    for bad in [
        array![1., 2.],
        array![-1., 2., 1., 0.],
        array![1., 0., f64::NAN, 1.],
        array![0., 0., 0., 0.],
    ] {
        assert!(model.score_with_sample_weight(&x, &truth, &bad).is_err());
    }
    assert!(model.score_with_sample_weight(&x, &x, &w).is_err());
    close(&model.predict(&array![[4.]])?, &array![[9., -4.]], 1e-12);
    Ok(())
}

#[cfg(feature = "serde")]
mod checkpoint {
    use super::*;
    use serde_json::{from_value, json, to_value};
    use sklearn_rust::cross_decomposition::{CrossSvd, PlsModel};

    #[test]
    fn reload_keeps_both_projections_and_residual_scores() -> Result<()> {
        let (x, y) = paired(61);
        let (q, target) = paired(12);
        let direct = PLSSVD::new(2).fit(&x, &y)?;
        let loaded: CrossSvd = from_value(to_value(&direct).unwrap()).unwrap();
        assert_eq!(loaded.transform(&q)?, direct.transform(&q)?);
        assert_eq!(
            loaded.transform_targets(&target)?,
            direct.transform_targets(&target)?
        );
        let canonical = PLSCanonical {
            algorithm: PlsAlgorithm::Svd,
            ..Default::default()
        };
        for fit in [
            PLSRegression::new(3).fit(&x, &y)?,
            PLSRegression::new(3).fit_vector(&x, &y.column(0).to_owned())?,
            PLSRegression::new(2).fit(&x, &Matrix::ones((61, 1)))?,
            PLSCanonical::new(2).fit(&x, &y)?,
            canonical.fit(&x, &y)?,
            CCA::new(1).fit(&x, &y)?,
        ] {
            let saved = serde_json::to_vec(&fit).unwrap();
            let copy: PlsModel = serde_json::from_slice(&saved).unwrap();
            let z = copy.transform(&q)?;
            assert_eq!(z, fit.transform(&q)?);
            assert_eq!(copy.inverse_transform(&z)?, fit.inverse_transform(&z)?);
            assert_eq!(copy.predict(&q)?, fit.predict(&q)?);
            assert_eq!(copy.coefficients(), fit.coefficients());
            assert_eq!(copy.iterations, fit.iterations);
            assert_eq!(copy.x.scores, fit.x.scores);
            assert_eq!(copy.y.scores, fit.y.scores);
            let response = fit.predict(&q)?;
            assert_eq!(copy.y.transform(&response)?, fit.y.transform(&response)?);
        }
        Ok(())
    }

    #[test]
    fn invalid_blocks_and_incompatible_pairs_fail_during_loading() -> Result<()> {
        let (x, y) = paired(18);
        let saved = to_value(PLSRegression::new(2).fit(&x, &y)?).unwrap();
        let (a, b) = paired(19);
        let other = to_value(PLSRegression::new(2).fit(&a, &b)?).unwrap();
        let fewer = to_value(PLSRegression::new(1).fit(&x, &y)?).unwrap();
        for (path, replacement) in [
            ("/x/scaling/scale/data/0", json!(0.)),
            ("/y/scaling/scale/data/1", json!(-1.)),
            ("/x/scaling/mean", saved["y"]["scaling"]["mean"].clone()),
            ("/x/rotations", saved["y"]["rotations"].clone()),
            ("/y/loadings", fewer["y"]["loadings"].clone()),
            ("/y/weights", saved["x"]["weights"].clone()),
            ("/y/scores", other["y"]["scores"].clone()),
            ("/y", fewer["y"].clone()),
            ("/iterations", json!([0, 2])),
            ("/iterations", json!([2, 2, 2])),
        ] {
            let mut bad = saved.clone();
            *bad.pointer_mut(path).unwrap() = replacement;
            assert!(from_value::<PlsModel>(bad).is_err(), "{path}");
        }
        let saved = to_value(PLSSVD::new(2).fit(&x, &y)?).unwrap();
        let one = to_value(PLSSVD::new(1).fit(&x, &y)?).unwrap();
        for weights in [&saved["x_weights"], &one["y_weights"]] {
            let mut bad = saved.clone();
            bad["y_weights"] = weights.clone();
            assert!(from_value::<CrossSvd>(bad).is_err());
        }
        Ok(())
    }
}
