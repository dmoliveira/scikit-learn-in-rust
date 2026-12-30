use sklearn_rust::{
    Matrix, Result, Vector, array,
    csr::{CsrMatrix, Features},
    svm::{ClassWeight, Kernel, LinearOptions, LinearSVC, LinearSVCFit, LinearSVR, SVC, SVR},
};

#[test]
fn oversized_csr_width_only_rules_out_dense_hyperplanes() -> Result<()> {
    let rows = |p: usize| CsrMatrix::new((3, p), vec![0, 1, 1, 2], vec![p - 1; 2], vec![-1., 1.]);
    let limit = isize::MAX as usize / size_of::<f64>();
    let labels = array![1, 1, 2];
    let targets = array![-1., 0., 1.];
    let weights = array![1., 2., 1.];
    let svc = LinearSVC::default();
    let svr = LinearSVR::default();
    let error = Err("linear SVM workspace is too large");
    for width in [limit + 1, usize::MAX] {
        let x = rows(width)?;
        assert_eq!(svc.fit(&x, &labels).map(drop), error);
        assert_eq!(svr.fit(&x, &targets).map(drop), error);
        assert_eq!(
            svr.fit_with_sample_weight(&x, &targets, &weights).map(drop),
            error
        );
    }
    // Each row of slopes would fit individually, but three rows cannot.
    let multi = rows(limit / 3 + 1)?;
    assert_eq!(
        svc.fit_with_sample_weight(&multi, &array![1, 2, 3], &weights)
            .map(drop),
        error
    );

    // Sparse support vectors need only the stored entries.
    let wide = rows(limit + 1)?;
    let narrow = rows(1)?;
    let c = SVC::new(1.).with_kernel(Kernel::Linear);
    let r = SVR::new(1.).with_kernel(Kernel::Linear);
    assert_eq!(
        c.fit(&wide, &labels)?.predict(&wide)?,
        c.fit(&narrow, &labels)?.predict(&narrow)?
    );
    assert_eq!(
        r.fit(&wide, &targets)?.predict(&wide)?,
        r.fit(&narrow, &targets)?.predict(&narrow)?
    );
    Ok(())
}

#[test]
fn hinge_and_squared_hinge_have_different_optimal_margins() {
    let x = array![[-1.], [1.]];
    let y = array![3, 9];
    for (squared, margin) in [(true, 0.8), (false, 1.)] {
        let fit = LinearSVC {
            squared,
            ..Default::default()
        }
        .fit(&x, &y)
        .unwrap();
        assert!(fit.status[0].converged);
        assert!((fit.coef[[0, 0]] - margin).abs() < 1e-12);
        assert!(fit.intercept[0].abs() < 1e-12);
        assert_eq!(fit.dual_coef, array![[-margin / 2., margin / 2.]]);
        assert_eq!(fit.predict(&array![[0.], [2.]]).unwrap(), array![3, 9]);
    }
}

#[test]
fn regularized_bias_and_imbalance() {
    let x = array![[0.], [0.], [0.], [0.]];
    let y = array![1, 1, 1, 8];
    let mut model = LinearSVC {
        options: LinearOptions {
            intercept_scaling: 2.,
            tol: 1e-9,
            ..Default::default()
        },
        ..Default::default()
    };
    let fit = model.fit(&x, &y).unwrap();
    assert!((fit.intercept[0] + 16. / 33.).abs() < 1e-8);
    model.class_weight = ClassWeight::Balanced;
    assert!(model.fit(&x, &y).unwrap().intercept[0].abs() < 1e-8);
    model.class_weight = ClassWeight::Values(vec![1., 4.]);
    assert_eq!(
        model.fit(&x, &y).unwrap().predict(&x).unwrap(),
        array![8, 8, 8, 8]
    );
    assert!(
        model
            .fit_with_sample_weight(&x, &y, &array![1., 1., 1., 0.])
            .is_err()
    );
}

#[test]
fn sparse_one_vs_rest_and_honest_budget() {
    let x = array![[1., 0.], [2., 0.], [0., 1.], [0., 2.], [-1., -1.]];
    let sparse = Features::from(&x).to_csr().unwrap();
    let y = array![5, 5, 2, 2, 22];
    let mut model = LinearSVC::default();
    let fit = model.fit(&sparse, &y).unwrap();
    assert_eq!(fit.classes, [2, 5, 22]);
    assert_eq!(fit.predict(&x).unwrap(), y);
    assert_eq!(fit.predict(&sparse).unwrap(), y);
    assert_eq!(fit.coef, model.fit(&x, &y).unwrap().coef);
    model.options.max_iter = 1;
    let short = model.fit(&x, &y).unwrap();
    assert!(
        short
            .status
            .iter()
            .any(|s| !s.converged && s.n_iter == 1 && s.violation > model.options.tol)
    );
}

#[test]
fn linear_svc_cancellation_does_not_turn_a_positive_margin_into_a_tie() {
    // Two disjoint training rows give slopes -1/256 and +1/256 on
    // alternating columns. Only the last feature survives cancellation.
    let x = Matrix::from_shape_fn((2, 512), |(i, j)| f64::from(i == j % 2));
    let classifier = LinearSVC {
        squared: false,
        options: LinearOptions {
            fit_intercept: false,
            ..Default::default()
        },
        ..Default::default()
    };
    let fit = classifier.fit(&x, &array![3, 9]).unwrap();
    let mut query = Matrix::zeros((2, 512));
    query[[0, 0]] = -2_f64.powi(63);
    query[[0, 256]] = 2_f64.powi(63);
    query[[0, 511]] = 256.;
    let sparse = Features::from(&query).to_csr().unwrap();
    for rows in [Features::from(&query), Features::from(&sparse)] {
        assert_eq!(fit.decision_function(rows).unwrap(), array![[1.], [0.]]);
        assert_eq!(fit.predict(rows).unwrap(), array![9, 3]);
    }
}

#[test]
fn batched_margins_keep_bias_and_product_rounding_at_both_tile_edges() {
    let mut x = Matrix::from_shape_fn((139, 19), |(i, j)| ((i * 7 + j) % 11) as f64 / 7.);
    // The product rounds to 1 before adding the bias of -1. A fused
    // multiply-add or a regrouped dot product need not preserve that tie.
    x.row_mut(138).fill(0.);
    x[[138, 0]] = 1. + 2_f64.powi(-27);
    let sparse = Features::from(&x).to_csr().unwrap();
    for k in [1, 3, 4, 5, 10] {
        let mut weights = Matrix::from_shape_fn((k, 19), |(j, f)| (j + 3 * f) as f64 / 13.);
        weights[[k - 1, 0]] = 1. - 2_f64.powi(-27);
        let bias = Vector::from_shape_fn(k, |i| i as f64 - k as f64);
        let reference = Matrix::from_shape_fn((x.nrows(), k), |(i, j)| {
            (0..x.ncols()).fold(bias[j], |s, f| s + x[[i, f]] * weights[[j, f]])
        });
        assert_eq!(reference[[138, k - 1]], 0.);
        for rows in [Features::from(&x), Features::from(&sparse)] {
            let scores = LinearSVCFit::decision_primal(rows, &weights, &bias).unwrap();
            assert_eq!(scores, reference);
        }
    }
}

#[test]
fn zero_cost_rows_are_validated_but_have_no_curvature() {
    // Finite input, but its square is too large to use in a coordinate update.
    let mut x = array![[1.], [-1.], [f64::MAX]];
    let sparse = Features::from(&x).to_csr().unwrap();
    let weights = array![1., 1., 0.];
    let y = array![1., -1., 99.];
    for squared in [false, true] {
        let model = LinearSVR {
            squared,
            ..Default::default()
        };
        let active = model.fit(&array![[1.], [-1.]], &array![1., -1.]).unwrap();
        for rows in [Features::from(&x), Features::from(&sparse)] {
            let fit = model.fit_with_sample_weight(rows, &y, &weights).unwrap();
            assert_eq!(fit.coef, active.coef);
            assert_eq!(fit.intercept, active.intercept);
            assert_eq!(fit.dual_coef[2], 0.);
            assert_eq!(fit.status.n_iter, active.status.n_iter);
            assert!(model.fit(rows, &y).is_err());
        }
    }
    let classifier = LinearSVC::default();
    let labels = array![1, 0, 0];
    let fit = classifier
        .fit_with_sample_weight(&sparse, &labels, &weights)
        .unwrap();
    assert_eq!(fit.dual_coef[[0, 2]], 0.);
    x[[2, 0]] = f64::INFINITY;
    assert!(
        classifier
            .fit_with_sample_weight(&x, &labels, &weights)
            .is_err()
    );
}

#[test]
fn svr_tube_box_zero_norm_and_squared_slack() {
    let x = array![[1., 0.], [0., 1.], [0., 0.], [1., 1.]];
    let sparse = Features::from(&x).to_csr().unwrap();
    let y = array![2., -0.25, -1., 99.];
    let w = array![1., 1., 0.5, 0.];
    let mut model = LinearSVR {
        epsilon: 0.5,
        options: LinearOptions {
            fit_intercept: false,
            ..Default::default()
        },
        ..Default::default()
    };
    let fit = model.fit_with_sample_weight(&sparse, &y, &w).unwrap();
    assert_eq!(fit.dual_coef, array![1., 0., -0.5, 0.]);
    assert_eq!(fit.predict(&sparse).unwrap(), array![1., 0., 0., 1.]);
    assert!(fit.status.converged);
    model.squared = true;
    model.options.c = 2.;
    let fit = model.fit_with_sample_weight(&x, &y, &w).unwrap();
    assert_eq!(fit.dual_coef, array![1.2, 0., -1., 0.]);
    assert!(fit.status.converged);
    assert!(fit.predict(&array![[1.]]).is_err());
    assert!(model.fit(&x, &array![1., 2., f64::NAN, 3.]).is_err());
    assert!(LinearSVC::new(0.).fit(&x, &array![0, 0, 1, 1]).is_err());
}
