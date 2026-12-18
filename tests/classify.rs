use sklearn_rust::linear_model::LogisticRegression;
use sklearn_rust::{linear_model::Perceptron, naive_bayes::GaussianNB, *};

#[test]
fn logistic_stable_tails_and_sparse_class_ids() -> Result<()> {
    let x = array![[-2.], [-1.], [1.], [2.]];
    let fit = LogisticRegression::new()
        .with_tol(1e-10)
        .fit(&x, &array![91, 91, 4, 4])?;
    assert!(fit.converged);
    assert_eq!(fit.classes(), &[4, 91]);
    assert!((fit.weight_matrix()[[0, 0]] + 1.00659431).abs() < 1e-7);
    let query = array![[-1e4], [0.], [1e4]];
    assert!(fit.predict_log_proba(&query)?.iter().all(|v| v.is_finite()));
    assert_eq!(fit.predict(&query)?, array![91, 4, 4]);
    Ok(())
}

#[test]
fn binary_scores_preserve_small_tails_and_match_sparse_and_strided_inputs() -> Result<()> {
    let x = array![[-2., 0.], [-1., 1.], [1., -1.], [2., 0.], [1e100, 0.]];
    let y = array![4, 4, 91, 91, 4];
    let weights = array![1., 2., 1., 3., 0.];
    let csr = csr::Features::from(&x).to_csr()?;
    let strided = x.t().as_standard_layout().into_owned().reversed_axes();
    for intercept in [false, true] {
        let cfg = LogisticRegression::new()
            .with_fit_intercept(intercept)
            .with_tol(1e-10);
        let fit = cfg.fit_with_sample_weight(&x, &y, &weights)?;
        let sparse = cfg.fit_with_sample_weight(&csr, &y, &weights)?;
        assert_eq!(fit.weight_matrix(), sparse.weight_matrix());
        assert_eq!(fit.intercept_vec(), sparse.intercept_vec());
        assert_eq!(fit.predict_proba(&x)?, sparse.predict_proba(&csr)?);
        assert_eq!(fit.predict_log_proba(&x)?, fit.predict_log_proba(&strided)?);
        let q = array![[-60., 0.], [60., 0.]];
        let p = fit.predict_proba(&q)?;
        let logp = fit.predict_log_proba(&q)?;
        for (i, j) in [(0, 1), (1, 0)] {
            assert!(p[[i, j]] > 0. && p[[i, j]] < 1e-18);
            assert!((p[[i, j]].ln() - logp[[i, j]]).abs() < 1e-12);
            assert!(logp[[i, 1 - j]] < 0.);
        }
        assert!(fit.predict_proba(&array![[f64::INFINITY, 0.]]).is_err());
        assert!(fit.predict_log_proba(&array![[1.]]).is_err());
    }
    Ok(())
}

#[test]
fn weighted_binary_shards_merge_reproducibly_across_worker_counts() -> Result<()> {
    let x = Matrix::from_shape_fn((6321, 5), |(i, j)| {
        ((i * (j + 2) + j) % 29) as f64 / 10. - 1.
    });
    let y = Labels::from_shape_fn(x.nrows(), |i| {
        usize::from(x[[i, 0]] + (i as f64).sin() > 0.5)
    });
    let weights = Vector::from_shape_fn(x.nrows(), |i| (i % 5) as f64);
    let cfg = LogisticRegression::new().with_tol(1e-9);
    let train = |n| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .build()
            .unwrap()
            .install(|| cfg.fit_with_sample_weight(&x, &y, &weights))
    };
    let serial = train(1)?;
    let parallel = train(4)?;
    assert_eq!(serial.weight_matrix(), parallel.weight_matrix());
    assert_eq!(serial.intercept_vec(), parallel.intercept_vec());
    assert_eq!(serial.loss, parallel.loss);
    let csr = csr::Features::from(&x).to_csr()?;
    let sparse = cfg.fit_with_sample_weight(&csr, &y, &weights)?;
    assert!((serial.loss - sparse.loss).abs() < 1e-10);
    assert!(
        (serial.weight_matrix() - sparse.weight_matrix())
            .mapv(f64::abs)
            .sum()
            < 1e-7
    );
    Ok(())
}

#[test]
fn softmax_sparse_and_dense_have_the_same_solution() -> Result<()> {
    let x = array![
        [3., 0.],
        [4., 0.],
        [0., 3.],
        [0., 4.],
        [-2., -2.],
        [-3., -3.]
    ];
    let y = array![10, 10, 41, 41, 7, 7];
    let csr = csr::Features::from(&x).to_csr()?;
    let cfg = LogisticRegression::new().with_tol(1e-8);
    let fit = cfg.fit(&csr, &y)?;
    assert!(fit.converged);
    assert_eq!(fit.predict(&x)?, y);
    let p = fit.predict_proba(&csr)?;
    assert!((p.sum_axis(Axis(1)) - 1.).mapv(f64::abs).sum() < 1e-12);
    assert!(
        (p - cfg.fit(&x, &y)?.predict_proba(&x)?)
            .mapv(f64::abs)
            .sum()
            < 1e-10
    );
    assert!(
        cfg.fit_with_sample_weight(&x, &y, &Vector::zeros(6))
            .is_err()
    );
    Ok(())
}

#[test]
fn weighted_softmax_matches_strided_fits_and_ordered_scores_across_batches() -> Result<()> {
    // Nonconsecutive labels, a bias option and a zero-weight extreme row.
    // 19 rows exercise two full batches and a short tail.
    let mut x = Matrix::from_shape_fn((19, 13), |(i, j)| ((i * 17 + j * 7) as f64).sin());
    x.row_mut(0).fill(1e300);
    let strided = x.t().as_standard_layout().into_owned().reversed_axes();
    let weights = Vector::from_shape_fn(19, |i| (i % 5) as f64 / 3.);
    let q = Matrix::from_shape_fn((19, 13), |(i, j)| ((i * 3 + j * 13) as f64).cos());
    let sparse = csr::Features::from(&q).to_csr()?;
    for classes in 3..=9 {
        let y = Labels::from_shape_fn(19, |i| 41 + 7 * (i % classes));
        for intercept in [false, true] {
            let cfg = LogisticRegression::new().with_fit_intercept(intercept);
            let fit = cfg.fit_with_sample_weight(&x, &y, &weights)?;
            let control = cfg.fit_with_sample_weight(&strided, &y, &weights)?;
            assert_eq!(fit.weight_matrix(), control.weight_matrix());
            assert_eq!(fit.intercept_vec(), control.intercept_vec());
            assert_eq!(fit.loss, control.loss);
            assert_eq!(fit.n_iter, control.n_iter);
            let expected = Matrix::from_shape_fn((q.nrows(), classes), |(i, k)| {
                (0..q.ncols()).fold(fit.intercept_vec()[k], |z, j| {
                    z + q[[i, j]] * fit.weight_matrix()[[k, j]]
                })
            });
            assert_eq!(fit.decision_function(&q)?, expected);
            assert_eq!(fit.predict_proba(&q)?, fit.predict_proba(&sparse)?);
            assert!(fit.decision_function(&Matrix::zeros((8, 12))).is_err());
        }
    }
    Ok(())
}

#[test]
fn late_classes_keep_original_label_ids() -> Result<()> {
    let x = array![[-3.], [-2.], [-1.], [1.], [2.], [3.]];
    let y = array![42, 42, 42, 7, 7, 7];
    let mut m = GaussianNB::fit(&array![[-3.], [-2.]], &array![42, 42])?;
    m.partial_fit(&array![[-1.], [1.], [2.], [3.]], &array![42, 7, 7, 7])?;
    let probs = m.predict_proba(&x)?;
    assert_eq!(m.classes(), vec![7, 42]);
    assert_eq!(m.predict(&x)?, y);
    assert!(
        (probs - GaussianNB::fit(&x, &y)?.predict_proba(&x)?)
            .mapv(f64::abs)
            .sum()
            < 1e-12
    );
    let test = array![[-2.5], [1.5]];
    assert_eq!(
        Perceptron { max_iter: 20 }.fit(&x, &y)?.predict(&test)?,
        array![42, 7]
    );
    Ok(())
}
