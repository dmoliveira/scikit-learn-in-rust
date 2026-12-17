use sklearn_rust::{
    Matrix, Result, array,
    csr::CsrMatrix,
    ensemble::{IsolationForest, RandomTreesEmbedding},
};

#[test]
fn known_paths_and_degenerate_samples() -> Result<()> {
    // Two duplicate pairs always split at the root, leaving two observations
    // per leaf. Their path length is 1 + c(2) = 2 independently of the seed.
    let x = array![[0.], [0.], [1.], [1.]];
    let model = IsolationForest::new().with_n_estimators(7).fit(&x)?;
    let c4 = 2. * (3_f64.ln() + statrs::consts::EULER_MASCHERONI) - 1.5;
    let expected = -2_f64.powf(-2. / c4);
    for score in model.score_samples(&x)? {
        assert!((score - expected).abs() < 1e-14);
    }
    let one = IsolationForest::new().fit(&array![[4.]])?;
    assert_eq!(one.score_samples(&array![[4.], [9.]])?, array![-0.5, -0.5]);
    assert_eq!(one.predict(&array![[4.]])?, array![1]);
    Ok(())
}

#[test]
fn finite_endpoints_can_split_even_if_their_difference_overflows() -> Result<()> {
    let x = array![[1.], [-1.], [-1.], [-1.]];
    let wide = &x * f64::MAX;
    let probes = array![[-1.], [0.], [1.], [f64::NAN]];
    let scaled = &probes * f64::MAX;
    for seed in 0..16 {
        let isolation = IsolationForest::new()
            .with_n_estimators(7)
            .with_random_state(seed)
            .with_contamination(Some(0.25));
        let reference = isolation.fit_with_replacement(&x)?;
        let fit = isolation.fit_with_replacement(&wide)?;
        assert_eq!(fit.offset, reference.offset);
        assert_eq!(
            fit.score_samples(&scaled)?,
            reference.score_samples(&probes)?
        );
        let embedding = RandomTreesEmbedding::new()
            .with_n_estimators(3)
            .with_random_state(seed);
        let fit = embedding.fit_with_replacement(&wide, 2)?;
        assert_eq!(fit.n_features_out(), 6);
        assert_eq!(
            fit.apply_nodes(&scaled)?,
            embedding
                .fit_with_replacement(&x, 2)?
                .apply_nodes(&probes)?
        );
    }
    Ok(())
}

#[test]
fn isolation_draws_distinguish_stored_nan_from_both_kinds_of_zero() -> Result<()> {
    // The first observation is missing. The next one explicitly stores
    // zero, the last two are empty. Neither sort of zero is missing.
    let x = CsrMatrix::with_missing((4, 1), vec![0, 1, 2, 2, 2], vec![0, 0], vec![f64::NAN, 0.])?;
    let q = CsrMatrix::new((3, 1), vec![0, 0, 1, 2], vec![0, 0], vec![0., 1.])?;
    let config = IsolationForest::new().with_n_estimators(1);
    let model = config.fit_sparse_with_replacement(&x)?;
    assert_eq!(model.predict_sparse(&x)?, array![-1, 1, 1, 1]);
    assert_eq!(model.predict_sparse(&q)?, array![1, 1, -1]);
    assert_eq!(
        model.score_samples_sparse(&q)?,
        model.score_samples(&q.to_dense())?
    );
    let finite = config.fit_sparse(&q)?;
    assert_eq!(finite.predict_sparse(&x)?, finite.predict(&x.to_dense())?);
    assert!(model.score_samples_sparse(&q.transpose()).is_err());

    // A CSR shape need not fit in a dense allocation. Reject overflow in
    // the feature shuffle or the retry budget before attempting either.
    let wide = CsrMatrix::new((2, usize::MAX), vec![0, 0, 0], vec![], vec![])?;
    assert!(config.fit_sparse(&wide).is_err());
    assert!(config.fit_sparse_with_replacement(&wide).is_err());
    Ok(())
}

#[test]
fn a_new_missing_reading_follows_the_larger_isolation_child() -> Result<()> {
    let config = IsolationForest::new().with_n_estimators(1);
    let na = f64::NAN;
    // The all-missing feature must never win a split, even if a query
    // supplies a measurement for it.
    let q = array![[0., na], [1., na], [na, 12.]];
    for (minority, majority) in [(0, 1), (1, 0)] {
        let x = array![
            [minority as f64, na],
            [majority as f64, na],
            [majority as f64, na],
            [majority as f64, na]
        ];
        let scores = config.fit(&x)?.score_samples(&q)?;
        assert!(scores[minority] < scores[majority]);
        assert_eq!(scores[2], scores[majority]);
    }
    let constant = config.fit(&Matrix::from_elem((4, 2), na))?;
    assert_eq!(constant.score_samples(&q)?, array![-0.5, -0.5, -0.5]);
    assert!(config.fit(&array![[na], [f64::INFINITY]]).is_err());
    assert!(
        constant
            .score_samples(&array![[na, f64::NEG_INFINITY]])
            .is_err()
    );
    Ok(())
}

#[test]
fn a_missing_reading_can_be_isolated_from_identical_observations() -> Result<()> {
    let na = f64::NAN;
    let x = array![[na], [0.], [0.], [0.]];
    let q = array![[na], [0.], [na]];
    let mut split = false;
    let mut unsplit = false;
    for seed in 0..32 {
        let config = IsolationForest::new()
            .with_n_estimators(1)
            .with_random_state(seed);
        let scores = config.fit(&x)?.score_samples(&q)?;
        assert_eq!(scores, config.fit(&x)?.score_samples(&q)?);
        assert_eq!(scores[0], scores[2]);
        if scores[0] == scores[1] {
            assert_eq!(scores[0], -0.5);
            unsplit = true;
        } else {
            assert!(scores[0] < scores[1]);
            split = true;
        }
    }
    // A right-going missing value isolates itself; the other choice
    // would leave a child empty, so that tree keeps one leaf.
    assert!(split && unsplit);
    Ok(())
}

#[cfg(feature = "full")]
#[test]
fn preserve_finite_python_isolation_scores_and_offset_ties() -> Result<()> {
    use ferrolearn_core::{Fit, Predict};
    use sklearn_rust::ensemble::backend;

    // Constant and repeated features exercise retries. Threshold ties must
    // survive both percentile rounding and the choice of division order.
    let rows = |start, n| {
        Matrix::from_shape_fn((n, 5), |(i, j)| match j {
            0 | 3 => 7.,
            _ => (((start + i) * (11 + j)) % (13 + j)) as f64 / 7.,
        })
    };
    let (x, q) = (rows(0, 97), rows(97, 31));
    for seed in 0..8 {
        for n in [1, 32, 100] {
            let old = backend::IsolationForest::new()
                .with_random_state(seed)
                .with_n_estimators(11)
                .with_max_samples(n)
                .with_contamination(0.29)
                .fit(&x, &())
                .unwrap();
            let new = IsolationForest::new()
                .with_random_state(seed)
                .with_n_estimators(11)
                .with_max_samples(Some(n))
                .with_contamination(Some(0.29))
                .fit_with_replacement(&x)?;
            assert_eq!(new.max_samples, n.min(x.nrows()));
            assert_eq!(old.offset(), new.offset);
            for data in [&x, &q] {
                assert_eq!(old.score_samples(data).unwrap(), new.score_samples(data)?);
                assert_eq!(
                    old.decision_function(data).unwrap(),
                    new.decision_function(data)?
                );
                assert_eq!(
                    old.predict(data).unwrap(),
                    new.predict(data)?.mapv(|v| v as isize)
                );
            }
        }
    }
    Ok(())
}

#[test]
fn ranking_seeded_subsampling_and_thresholds() -> Result<()> {
    let x = Matrix::from_shape_fn((101, 2), |(i, j)| {
        if i == 100 {
            20.
        } else {
            ((i * (j + 3) % 29) as f64 - 14.) / 20.
        }
    });
    let config = IsolationForest::new()
        .with_n_estimators(80)
        .with_max_samples(Some(32))
        .with_random_state(9);
    let fit = config.fit(&x)?;
    let scores = fit.score_samples(&x)?;
    assert!(
        scores[100]
            < scores
                .iter()
                .take(100)
                .copied()
                .fold(f64::INFINITY, f64::min)
    );
    assert_eq!(scores, config.fit(&x)?.score_samples(&x)?);
    assert_ne!(
        scores,
        config.with_random_state(10).fit(&x)?.score_samples(&x)?
    );
    assert_eq!(fit.max_samples, 32);
    assert_eq!(fit.offset, -0.5);
    let fitted = config.with_contamination(Some(0.1)).fit(&x)?;
    let values = fitted.score_samples(&x)?;
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    assert_eq!(fitted.offset, sorted[10]);
    let labels = fitted.predict(&x)?;
    for (score, label) in values.iter().zip(labels.iter()) {
        assert_eq!(*label, if *score < fitted.offset { -1 } else { 1 });
    }
    let interpolated = config.with_contamination(Some(0.105)).fit(&x)?;
    assert!((interpolated.offset - (sorted[10] + sorted[11]) / 2.).abs() < 1e-14);
    assert!(config.with_max_samples(Some(102)).fit(&x).is_err());
    assert!(config.with_contamination(Some(f64::NAN)).fit(&x).is_err());
    assert!(fit.score_samples(&array![[1.]]).is_err());
    Ok(())
}

#[test]
fn sparse_leaf_encoding_is_stable_for_new_rows() -> Result<()> {
    let x = array![[0., 0.], [0., 1.], [1., 0.], [1., 1.], [1., 1.]];
    let config = RandomTreesEmbedding::new()
        .with_n_estimators(8)
        .with_max_depth(3)
        .with_random_state(42);
    let model = config.fit(&x)?;
    let leaves = model.apply(&x)?;
    let encoded = model.transform(&x)?;
    assert_eq!(leaves.dim(), (5, 8));
    assert_eq!(encoded.shape(), (5, model.n_features_out()));
    assert_eq!(encoded.nnz(), 40);
    assert_eq!(
        encoded.to_dense(),
        config.fit(&x)?.transform(&x)?.to_dense()
    );
    for i in 0..5 {
        let cols: Vec<_> = encoded.row(i).collect();
        assert_eq!(cols.len(), 8);
        assert!(cols.iter().all(|&(_, v)| v == 1.));
        for j in 0..5 {
            let matches = (0..8).filter(|&t| leaves[[i, t]] == leaves[[j, t]]).count();
            let dot: f64 = encoded
                .to_dense()
                .row(i)
                .iter()
                .zip(encoded.to_dense().row(j))
                .map(|(a, b)| a * b)
                .sum();
            assert_eq!(dot, matches as f64);
        }
    }
    assert_eq!(
        model
            .transform(&array![[1., 1.]])?
            .row(0)
            .collect::<Vec<_>>(),
        encoded.row(3).collect::<Vec<_>>()
    );
    let constant = RandomTreesEmbedding::new()
        .with_n_estimators(3)
        .with_max_depth(0)
        .fit(&x)?;
    assert_eq!(constant.transform(&x)?.shape(), (5, 3));
    assert!(
        RandomTreesEmbedding::new()
            .with_n_estimators(0)
            .fit(&x)
            .is_err()
    );
    Ok(())
}

#[test]
fn the_same_seven_columns_can_describe_different_nodes() -> Result<()> {
    let x = array![[0.], [1.], [2.], [3.]];
    let held = array![[-0.5], [1.25], [4.]];
    let config = RandomTreesEmbedding::new()
        .with_n_estimators(2)
        .with_max_depth(2);
    let a = config.with_random_state(4).fit_with_replacement(&x, 2)?;
    let b = config.with_random_state(5).fit_with_replacement(&x, 2)?;
    assert_eq!(a.columns().nth(3), Some((0, 6)));
    assert_eq!(b.columns().nth(3), Some((1, 2)));
    for model in [&a, &b] {
        let columns: Vec<_> = model.columns().collect();
        assert_eq!(columns.len(), 7);
        for rows in [&x, &held] {
            let ranks = model.apply(rows)?;
            let nodes = model.apply_nodes(rows)?;
            let z = model.transform(rows)?;
            for i in 0..rows.nrows() {
                for (j, (column, value)) in z.row(i).enumerate() {
                    assert_eq!(value, 1.);
                    assert_eq!(columns[column], (j, nodes[[i, j]]));
                    assert_eq!(
                        ranks[[i, j]],
                        columns[..column].iter().filter(|p| p.0 == j).count()
                    );
                }
            }
        }
    }
    assert_eq!(a.apply_nodes(&held)?, array![[2, 1], [3, 3], [6, 4]]);
    assert_eq!(b.apply_nodes(&held)?, array![[1, 2], [3, 5], [4, 6]]);
    assert!(config.fit_with_replacement(&x, 1).is_err());
    assert!(
        config
            .fit_with_replacement(&array![[f64::INFINITY]], 2)
            .is_err()
    );
    assert!(a.apply_nodes(&array![[1., 2.]]).is_err());
    assert!(config.fit(&x)?.apply_nodes(&array![[f64::NAN]]).is_err());
    Ok(())
}

#[cfg(feature = "full")]
#[test]
fn feature_draws_preserve_the_previous_python_partitions() -> Result<()> {
    use ferrolearn_core::{Fit, Transform};
    use sklearn_rust::ensemble::backend;

    // Constant features force retries. Keep the row order: a missing
    // first value and a later missing value affect candidate cuts differently.
    let rows = |start, n| {
        Matrix::from_shape_fn((n, 7), |(i, j)| {
            let i = start + i;
            match j {
                1 | 4 => 0.,
                3 if i % 13 == 0 => f64::NAN,
                6 if i % 5 == 1 => f64::NAN,
                _ => ((i * (j + 11) + j) % 53) as f64,
            }
        })
    };
    let (train, held) = (rows(0, 97), rows(97, 31));
    for (depth, min) in [(Some(3), 2), (None, 7)] {
        for seed in 0..8 {
            let old = backend::RandomTreesEmbedding::new()
                .with_n_estimators(11)
                .with_max_depth(depth)
                .with_min_samples_split(min)
                .with_random_state(seed)
                .fit(&train, &())
                .unwrap();
            let new = RandomTreesEmbedding::new()
                .with_n_estimators(11)
                .with_max_depth(depth.unwrap_or(usize::MAX))
                .with_random_state(seed)
                .fit_with_replacement(&train, min)?;
            for x in [&train, &held] {
                assert_eq!(new.transform(x)?.to_dense(), old.transform(x).unwrap());
            }
        }
    }
    Ok(())
}
