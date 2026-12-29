use sklearn_rust::{
    Labels, Matrix, Result, Vector, array,
    csr::{CsrMatrix, Features},
    ensemble::{
        ExtraTreesClassifier, ExtraTreesRegressor, ForestClassWeight, RandomForestClassifier,
        RandomForestRegressor,
    },
    tree::{
        ClassificationCriterion, DecisionTreeClassifier, DecisionTreeRegressor,
        ExtraTreeClassifier, ExtraTreeRegressor, MaxFeatures,
    },
};

#[test]
fn missing_entries_are_observed_zeros_on_either_side_of_a_threshold() -> Result<()> {
    let x = CsrMatrix::new(
        (6, 3),
        vec![0, 1, 1, 2, 2, 3, 4],
        vec![1; 4],
        vec![-3., -0., 2., 2. + 1e-10],
    )?;
    let y = array![4, 8, 8, 8, 9, 4];
    let w = array![1., 1., 2., 3., 4., 0.];
    let cfg = DecisionTreeClassifier::new();
    let fit = cfg.fit_with_sample_weight(&x, &y, &w)?;
    assert_eq!(fit.feature_importances(), &array![0., 1., 0.]);
    assert_eq!(fit.predict(&x)?, array![4, 8, 8, 8, 9, 9]);
    assert_eq!(fit.apply(&x)?, fit.apply(&x.to_dense())?);
    assert_eq!(fit.n_leaves(), 3);
    let q = array![[0., -2., 0.], [1., 0., 0.], [0., 1.5, 0.]];
    assert_eq!(fit.predict(&q)?, array![4, 8, 9]);
    let target = y.mapv(|v| v as f64);
    let reg = DecisionTreeRegressor::new().fit_with_sample_weight(&x, &target, &w)?;
    assert_eq!(reg.predict(&x)?, array![4., 8., 8., 8., 9., 9.]);
    Ok(())
}

#[test]
fn weighted_splits_and_bootstrap_replay_preserve_the_dense_tree() -> Result<()> {
    // Include empty columns, a nearly constant column and a dense column.
    // A child can contain fewer rows than the column has stored entries.
    let x = Matrix::from_shape_fn((173, 21), |(i, j)| match j {
        1 => (i % 7) as f64,
        5 => 1. + (i % 2) as f64 * 1e-10,
        2 | 9 | 16 => 0.,
        _ if (i * 17 + j) % 13 < 3 => ((i + j * 7) % 9) as f64 - 4.,
        _ => 0.,
    });
    let csr = Features::from(&x).to_csr()?;
    let y = Labels::from_shape_fn(x.nrows(), |i| 4 + (i % 5 + i / 7) % 3);
    let t = Vector::from_shape_fn(x.nrows(), |i| 1e9 + x[[i, 1]] - x[[i, 6]] * 2.);
    let w = Vector::from_shape_fn(x.nrows(), |i| (i % 9) as f64 / 4.);
    macro_rules! same {
        ($a:ident, $b:ident) => {
            assert_eq!($a.apply(&csr)?, $b.apply(&x)?);
            assert_eq!($a.predict(&x)?, $b.predict(&csr)?);
            assert_eq!($a.feature_importances(), $b.feature_importances());
            #[cfg(feature = "serde")]
            assert!(serde_json::to_vec(&$a).unwrap() == serde_json::to_vec(&$b).unwrap());
        };
    }
    macro_rules! same_oob {
        ($a:ident, $b:ident) => {
            same!($a, $b);
            let (left, right) = (
                $a.out_of_bag.as_ref().unwrap(),
                $b.out_of_bag.as_ref().unwrap(),
            );
            assert_eq!(left.counts, right.counts);
            assert_eq!(left.predictions, right.predictions);
            assert_eq!(left.score, right.score);
        };
    }
    for seed in [0, 7, 113] {
        let cfg = DecisionTreeClassifier::new()
            .with_criterion(ClassificationCriterion::Entropy)
            .with_max_features(MaxFeatures::Count(2))
            .with_random_state(seed);
        let a = cfg.fit_with_sample_weight(&x, &y, &w)?;
        let b = cfg.fit_with_sample_weight(&csr, &y, &w)?;
        same!(a, b);
        let cfg = ExtraTreeClassifier::new().with_random_state(seed);
        let a = cfg.fit(&x, &y)?;
        let b = cfg.fit(&csr, &y)?;
        same!(a, b);
        assert_eq!(a.predict_log_proba(&csr)?, b.predict_log_proba(&x)?);
        let cfg = ExtraTreeRegressor::new().with_random_state(seed);
        let a = cfg.fit_with_sample_weight(&x, &t, &w)?;
        let b = cfg.fit_with_sample_weight(&csr, &t, &w)?;
        same!(a, b);
        let cfg = RandomForestClassifier::new()
            .with_random_state(seed)
            .with_n_estimators(9)
            .with_oob_score(true);
        let balance = ForestClassWeight::BalancedSubsample;
        let a = cfg.fit_with_class_weight(&x, &y, &w, balance)?;
        let b = cfg.fit_with_class_weight(&csr, &y, &w, balance)?;
        same_oob!(a, b);
        assert_eq!(a.predict_proba(&x)?, b.predict_proba(&csr)?);
        let cfg = ExtraTreesRegressor::new()
            .with_random_state(seed)
            .with_bootstrap(true)
            .with_oob_score(true)
            .with_n_estimators(7);
        let a = cfg.fit_with_sample_weight(&x, &t, &w)?;
        let b = cfg.fit_with_sample_weight(&csr, &t, &w)?;
        same_oob!(a, b);
        let cfg = ExtraTreesClassifier::new()
            .with_random_state(seed)
            .with_n_estimators(3);
        let a = cfg.fit(&x, &y)?;
        let b = cfg.fit(&csr, &y)?;
        same!(a, b);
        let cfg = RandomForestRegressor::new()
            .with_random_state(seed)
            .with_n_estimators(3);
        let a = cfg.fit(&x, &t)?;
        let b = cfg.fit(&csr, &t)?;
        same!(a, b);
    }
    Ok(())
}

#[test]
fn only_one_stored_feature_among_many_empty_columns() -> Result<()> {
    // A dense copy would require 64 GiB. Empty columns cannot consume the
    // single feature budget, regardless of their position in the shuffle.
    let (n, p) = (32_768, 262_144);
    let mut offsets = vec![0; n + 1];
    offsets[n] = 1;
    let x = CsrMatrix::new((n, p), offsets, vec![p - 1], vec![3.])?;
    let mut y = Labels::zeros(n);
    y[n - 1] = 1;
    let model = ExtraTreeClassifier::new()
        .with_max_features(MaxFeatures::Count(1))
        .fit(&x, &y)?;
    assert_eq!(model.predict(&x)?, y);
    assert_eq!(model.feature_importances()[p - 1], 1.);
    let empty = CsrMatrix::new((2, p), vec![0, 0, 0], vec![], vec![])?;
    assert_eq!(model.predict(&empty)?, array![0, 0]);
    Ok(())
}

#[test]
fn reject_invalid_sparse_training_and_query_data() -> Result<()> {
    let cfg = DecisionTreeRegressor::new();
    let y = array![0., 2.];
    let fit = cfg.fit(&array![[0.], [2.]], &y)?;
    let bad = CsrMatrix::new((2, 1), vec![0, 0, 1], vec![0], vec![f64::MAX])?;
    let huge = CsrMatrix::new((2, usize::MAX), vec![0, 0, 0], vec![], vec![])?;
    for x in [&bad, &huge] {
        assert!(cfg.fit(x, &y).is_err());
        assert!(fit.apply(x).is_err());
        assert!(fit.predict(x).is_err());
    }
    let rows = CsrMatrix::new((2, 1), vec![0, 0, 0], vec![], vec![])?;
    assert!(cfg.fit(&rows, &array![0.]).is_err());
    assert!(
        cfg.fit_with_sample_weight(&rows, &y, &array![0., 0.])
            .is_err()
    );
    Ok(())
}
