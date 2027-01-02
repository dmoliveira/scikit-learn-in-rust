use sklearn_rust::{
    Axis, Matrix, Result, Vector, array, csr::Features, linear_model::LogisticRegression,
};

#[test]
fn frozen_baseline_is_replaced_at_prediction() -> Result<()> {
    let x = Matrix::zeros((6, 1));
    let y = array![7, 7, 41, 7, 41, 41];
    let a = 2_f64.ln();
    let offsets = array![-a, -a, -a, a, a, a];
    let cfg = LogisticRegression::new();
    assert_eq!(
        cfg.fit(&x, &y)?.predict_proba(&x)?,
        Matrix::from_elem((6, 2), 0.5)
    );
    let fit = cfg.fit_with_offsets(&x, &y, &offsets, None)?;
    assert_eq!(fit.correction().classes(), &[7, 41]);
    assert_eq!(fit.correction().intercept_vec()[0], 0.);
    let p = fit.predict_proba(&x, &offsets)?;
    for i in 0..6 {
        let expected = if i < 3 { 1. / 3. } else { 2. / 3. };
        assert!((p[[i, 1]] - expected).abs() < 1e-14);
    }
    let query = Matrix::zeros((2, 1));
    let logits = array![0., 3_f64.ln()];
    let p = fit.predict_proba(&query, &logits)?;
    assert_eq!(p[[0, 1]], 0.5);
    assert!((p[[1, 1]] - 0.75).abs() < 1e-14);
    assert_eq!(fit.predict(&query, &logits)?, array![7, 41]);
    assert_eq!(fit.predict(&query, &array![logits[1], 0.])?, array![41, 7]);
    Ok(())
}

#[test]
fn weighted_objective_matches_finite_differences_and_replication() -> Result<()> {
    let x = array![[-2., 1.], [1., 0.], [0., -1.], [1., 1.], [0., 2.]];
    let y = array![0, 1, 1, 0, 1];
    let offsets = array![0.1, -0.8, 0.5, 1.2, -0.3];
    let w = array![2., 1., 3., 2., 1.];
    let cfg = LogisticRegression::new().with_alpha(0.7).with_tol(1e-10);
    let rows = [0, 0, 1, 2, 2, 2, 3, 3, 4];
    for intercept in [false, true] {
        let cfg = cfg.with_fit_intercept(intercept);
        let fit = cfg.fit_with_offsets(&x, &y, &offsets, Some(&w))?;
        let model = fit.correction();
        let objective = |b: &[f64]| {
            let mut total = 0.35 * (b[0] * b[0] + b[1] * b[1]);
            for i in 0..y.len() {
                let z = offsets[i] + b[2] + x[[i, 0]] * b[0] + x[[i, 1]] * b[1];
                total += w[i] * (z.exp().ln_1p() - y[i] as f64 * z);
            }
            total / w.sum()
        };
        let b = [
            model.weight_matrix()[[0, 0]],
            model.weight_matrix()[[0, 1]],
            model.intercept_vec()[0],
        ];
        assert!((objective(&b) - model.loss).abs() < 1e-13);
        if !intercept {
            assert_eq!(b[2], 0.);
        }
        for j in 0..2 + usize::from(intercept) {
            let mut plus = b;
            let mut minus = b;
            plus[j] += 1e-5;
            minus[j] -= 1e-5;
            assert!(((objective(&plus) - objective(&minus)) / 2e-5).abs() < 1e-7);
        }
        let repeated = cfg.fit_with_offsets(
            &x.select(Axis(0), &rows),
            &y.select(Axis(0), &rows),
            &offsets.select(Axis(0), &rows),
            None,
        )?;
        let diff =
            fit.decision_function(&x, &offsets)? - repeated.decision_function(&x, &offsets)?;
        assert!(diff.iter().all(|v| v.abs() < 1e-7));
    }
    Ok(())
}

#[test]
fn batched_dense_and_csr_use_the_same_rows_and_zero_offsets_are_neutral() -> Result<()> {
    let x = Matrix::from_shape_fn((13, 27), |(i, j)| ((i * 7 + j * 3) % 11) as f64 - 5.);
    let csr = Features::from(&x).to_csr()?;
    let y = array![1, 0, 1, 1, 0, 0, 1, 1, 1, 0, 0, 1, 0];
    let offsets = Vector::from_shape_fn(13, |i| i as f64 / 7. - 1.);
    let w = Vector::from_shape_fn(13, |i| (i % 4) as f64);
    let zero = Vector::zeros(13);
    let cfg = LogisticRegression {
        balanced: true,
        ..Default::default()
    };
    for weights in [None, Some(&w)] {
        let ordinary = cfg.fit_elastic(&x, &y, weights, 0.)?;
        let neutral = cfg.fit_with_offsets(&x, &y, &zero, weights)?;
        assert_eq!(ordinary.loss, neutral.correction().loss);
        assert_eq!(
            ordinary.predict_proba(&x)?,
            neutral.predict_proba(&x, &zero)?
        );
        let dense = cfg.fit_with_offsets(&x, &y, &offsets, weights)?;
        let sparse = cfg.fit_with_offsets(&csr, &y, &offsets, weights)?;
        let logits = dense.decision_function(&x, &offsets)?;
        assert_eq!(logits, sparse.decision_function(&csr, &offsets)?);
        let backwards: Vec<_> = (0..13).rev().collect();
        assert_eq!(
            dense.decision_function(
                &x.select(Axis(0), &backwards),
                &offsets.select(Axis(0), &backwards)
            )?,
            logits.select(Axis(0), &backwards)
        );
    }
    Ok(())
}

#[test]
fn saturated_logits_and_invalid_inputs() -> Result<()> {
    let cfg = LogisticRegression::new();
    let x = Matrix::zeros((2, 1));
    let y = array![1, 0];
    let offsets = array![-1000., 1000.];
    let fit = cfg.fit_with_offsets(&x, &y, &offsets, None)?;
    assert_eq!(fit.correction().loss, 1000.);
    assert_eq!(
        fit.predict_log_proba(&x, &offsets)?,
        array![[0., -1000.], [-1000., 0.]]
    );
    for bad in [
        array![0.],
        array![0., 0., 0.],
        array![0., f64::NAN],
        array![f64::INFINITY, 0.],
    ] {
        assert!(cfg.fit_with_offsets(&x, &y, &bad, None).is_err());
        assert!(fit.predict_proba(&x, &bad).is_err());
    }
    assert!(
        cfg.fit_with_offsets(
            &Matrix::zeros((3, 1)),
            &array![0, 1, 2],
            &Vector::zeros(3),
            None
        )
        .is_err()
    );
    Ok(())
}
