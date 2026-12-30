use sklearn_rust::{
    Axis, Matrix, Result, array,
    csr::{CsrMatrix, Features},
    ensemble::{EmbeddingOptions, IsolationForest, RandomTreesEmbedding},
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
fn replacement_embeddings_split_finite_endpoints_across_an_overflowing_span() -> Result<()> {
    let config = RandomTreesEmbedding::new()
        .with_n_estimators(1)
        .with_max_depth(1);
    for v in [1., 2_f64.powi(1022), 2_f64.powi(1023), f64::MAX] {
        let x = array![[-v], [v]];
        let csr = Features::from(&x).to_csr()?;
        for fit in [
            config.fit_with_replacement(&x, 2)?,
            config.fit_with_replacement(&csr, 2)?,
        ] {
            assert_eq!(fit.n_features_out(), 2);
            assert_eq!(fit.apply_nodes(&csr)?, array![[1], [2]]);
            assert_eq!(fit.transform(&x)?.to_dense(), array![[1., 0.], [0., 1.]]);
        }
        // An invalid cut used to put both observed values on the left
        // when a missing row could fill the right child by itself.
        let missing = array![[-v], [v], [f64::NAN]];
        let fit = config.fit_with_replacement(&missing, 2)?;
        assert_eq!(fit.apply(&missing)?, array![[0], [1], [1]]);
    }
    Ok(())
}

#[test]
fn overflow_recovery_keeps_the_sampled_cut_location_and_next_draws() -> Result<()> {
    let config = RandomTreesEmbedding::new().with_n_estimators(17);
    let x = array![[-1.], [0.75]];
    let q = Matrix::from_shape_fn((65, 1), |(i, _)| i as f64 / 32. - 1.);
    let ordinary = config.fit_with_replacement(&x, 2)?;
    let extreme = config.fit_with_replacement(&(&x * f64::MAX), 2)?;
    assert_eq!(ordinary.apply(&q)?, extreme.apply(&(&q * f64::MAX))?);
    Ok(())
}

#[test]
fn replacement_isolation_keeps_the_rare_endpoint_in_its_own_leaf() -> Result<()> {
    // Seed zero draws the rare value once and the common value three times.
    let config = IsolationForest::new().with_n_estimators(1);
    let c3 = 2. * (2_f64.ln() + statrs::consts::EULER_MASCHERONI) - 4. / 3.;
    let c4 = 2. * (3_f64.ln() + statrs::consts::EULER_MASCHERONI) - 1.5;
    for v in [1., 2_f64.powi(1023), f64::MAX] {
        let x = array![[v], [-v], [-v], [-v]];
        let csr = Features::from(&x).to_csr()?;
        for fit in [
            config.fit_with_replacement(&x)?,
            config.fit_sparse_with_replacement(&csr)?,
        ] {
            assert_eq!(fit.predict_sparse(&csr)?, array![-1, 1, 1, 1]);
            let scores = fit.score_samples(&x)?;
            for (score, path) in scores.iter().zip([1., 1. + c3, 1. + c3, 1. + c3]) {
                assert!((score + 2_f64.powf(-path / c4)).abs() < 1e-14);
            }
        }
    }
    Ok(())
}

#[test]
fn uneven_isolation_depths_visit_every_query_once_per_tree() -> Result<()> {
    // Each tree has one leaf at depth one and two at depth two. Reusing
    // either partial row permutation for the second tree loses queries.
    let x = array![[0.], [1.], [2.]];
    let fit = IsolationForest::new().with_n_estimators(2).fit(&x)?;
    let expected = fit.score_samples(&x)?;
    for n in [128, 2049] {
        let q = Matrix::from_shape_fn((n, 1), |(i, _)| (i % 3) as f64);
        for (i, &score) in fit.score_samples(&q)?.iter().enumerate() {
            assert_eq!(score, expected[i % 3]);
        }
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
fn isolation_subspace_matches_training_on_the_selected_columns() -> Result<()> {
    let x = Matrix::from_shape_fn((101, 7), |(i, j)| ((i * (j + 2)) % 31) as f64);
    let config = IsolationForest::new()
        .with_n_estimators(1)
        .with_max_samples(Some(51))
        .with_random_state(42);
    for bootstrap in [false, true] {
        let fit = config.fit_with_options(&x, bootstrap, Some(3))?;
        let ids = &fit.feature_subsets().unwrap()[0];
        assert_eq!(ids, &[5, 6, 0]);
        let selected = x.select(Axis(1), ids);
        let direct = config.fit_with_options(&selected, bootstrap, None)?;
        assert_eq!(fit.score_samples(&x)?, direct.score_samples(&selected)?);
        let full = config.fit_with_options(&x, bootstrap, Some(7))?;
        assert!(full.feature_subsets().is_none());
        assert_eq!(full.n_estimators(), 1);
        for count in [0, 8] {
            assert!(config.fit_with_options(&x, bootstrap, Some(count)).is_err());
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
fn embedding_leaf_counts_and_mass_are_independent_in_both_draw_orders() -> Result<()> {
    let x = array![[0.], [0.], [0.], [1.], [1.]];
    let csr = Features::from(&x).to_csr()?;
    let w = array![1., 3., 2., 2., 0.];
    let model = RandomTreesEmbedding::new().with_n_estimators(3);
    for with_replacement in [false, true] {
        for (min_samples_leaf, min_weight_fraction_leaf, leaves) in [
            (1, 0.25, 2),
            (1, 0.25_f64.next_up(), 1),
            (2, 0.25, 1),
            (usize::MAX, 0., 1),
        ] {
            let options = EmbeddingOptions {
                with_replacement,
                min_samples_leaf,
                min_weight_fraction_leaf,
                ..Default::default()
            };
            let dense = model.fit_with_options(&x, options, Some(&w))?;
            let rows = model.fit_with_options(&csr, options, Some(&(&w * 4.)))?;
            assert_eq!(dense.n_samples(), 5);
            assert_eq!(dense.n_features_out(), 3 * leaves);
            assert!(dense.columns().eq(rows.columns()));
            assert_eq!(dense.apply_nodes(&csr)?, rows.apply_nodes(&x)?);
            assert_eq!(rows.transform(&x)?.nnz(), 15);
            #[cfg(feature = "serde")]
            {
                use sklearn_rust::ensemble::FittedRandomTreesEmbedding;
                let saved = serde_json::to_vec(&rows).unwrap();
                let restored: FittedRandomTreesEmbedding = serde_json::from_slice(&saved).unwrap();
                assert_eq!(restored.n_samples(), 5);
                assert_eq!(restored.apply(&x)?, dense.apply(&csr)?);
            }
        }
    }
    Ok(())
}

#[test]
fn embedding_leaf_weight_is_a_share_of_the_entire_population() -> Result<()> {
    let x = array![[0.], [1.], [2.], [3.]];
    let model = RandomTreesEmbedding::new().with_n_estimators(24);
    let weights = array![1., 1., 1., 1.];
    for with_replacement in [false, true] {
        let options = EmbeddingOptions {
            with_replacement,
            min_weight_fraction_leaf: 0.5,
            ..Default::default()
        };
        let fit = model.fit_with_options(&x, options, Some(&weights))?;
        let nodes = fit.apply_nodes(&x)?;
        // Even if the next cut divides its parent exactly in half, a
        // grandchild would have only a quarter of the root's weight.
        assert!(nodes.iter().any(|&node| node == 2));
        assert!(nodes.iter().all(|&node| node <= 2));
        assert_eq!(
            nodes,
            model.fit_with_options(&x, options, None)?.apply_nodes(&x)?
        );
    }
    Ok(())
}

#[test]
fn zero_weight_outliers_cannot_set_embedding_thresholds_or_force_splits() -> Result<()> {
    let x = array![[1e10], [1.], [2.], [-1e10], [3.], [5.]];
    let kept = array![[1.], [2.], [3.], [5.]];
    let weights = array![0., 1., 1., 0., 1., 1.];
    let cfg = RandomTreesEmbedding::new().with_random_state(42);
    for with_replacement in [false, true] {
        let mut options = EmbeddingOptions {
            with_replacement,
            ..Default::default()
        };
        let fit = cfg.fit_with_options(&x, options, Some(&weights))?;
        let smaller = cfg.fit_with_options(&kept, options, None)?;
        assert_eq!(fit.apply(&x)?, smaller.apply(&x)?);
        options.min_samples_split = 5;
        let stumps = cfg.fit_with_options(&x, options, Some(&weights))?;
        assert_eq!(stumps.n_features_out(), cfg.n_estimators);
    }
    Ok(())
}

#[test]
fn embedding_checks_the_weights_and_leaf_limits_before_growing() -> Result<()> {
    let x = array![[0.], [1.]];
    let cfg = RandomTreesEmbedding::new();
    for w in [
        array![0., 0.],
        array![1.],
        array![1., -1.],
        array![f64::INFINITY, 1.],
        array![f64::NAN, 1.],
        array![f64::MAX, f64::MAX],
    ] {
        assert!(
            cfg.fit_with_options(&x, Default::default(), Some(&w))
                .is_err()
        );
    }
    for (min_samples_leaf, min_weight_fraction_leaf) in
        [(0, 0.), (1, -0.1), (1, 0.51), (1, f64::NAN)]
    {
        let limits = EmbeddingOptions {
            min_samples_leaf,
            min_weight_fraction_leaf,
            ..Default::default()
        };
        assert!(cfg.fit_with_options(&x, limits, None).is_err());
    }
    Ok(())
}

#[test]
fn sparse_embeddings_preserve_feature_draws_and_indicator_columns() -> Result<()> {
    let x = Matrix::from_shape_fn((61, 17), |(i, j)| match j {
        0 => (i % 5) as f64 - 2.,
        6 | 12 if i % 3 == 1 => i as f64,
        9 => 5.,
        _ => 0.,
    });
    let csr = Features::from(&x).to_csr()?;
    let mut held = Matrix::zeros((3, 17));
    held[[0, 6]] = 10.;
    held[[1, 0]] = -3.;
    let query = Features::from(&held).to_csr()?;
    for seed in [0, 6, 37] {
        let cfg = RandomTreesEmbedding::new()
            .with_n_estimators(9)
            .with_max_depth(4)
            .with_random_state(seed);
        for (dense, sparse) in [
            (cfg.fit(&x)?, cfg.fit(&csr)?),
            (
                cfg.fit_with_replacement(&x, 5)?,
                cfg.fit_with_replacement(&csr, 5)?,
            ),
        ] {
            assert_eq!(sparse.n_samples(), 61);
            assert!(dense.columns().eq(sparse.columns()));
            assert_eq!(dense.apply(&x)?, sparse.apply(&csr)?);
            assert_eq!(dense.apply_nodes(&csr)?, sparse.apply_nodes(&x)?);
            assert_eq!(dense.apply(&query)?, sparse.apply(&held)?);
            assert_eq!(
                dense.transform(&csr)?.into_parts(),
                sparse.transform(&x)?.into_parts()
            );
            assert_eq!(
                dense.transform(&held)?.into_parts(),
                sparse.transform(&query)?.into_parts()
            );
            #[cfg(feature = "serde")]
            {
                let state = serde_json::to_vec(&sparse).unwrap();
                assert_eq!(state, serde_json::to_vec(&dense).unwrap());
                let saved: sklearn_rust::ensemble::FittedRandomTreesEmbedding =
                    serde_json::from_slice(&state).unwrap();
                assert_eq!(saved.apply_nodes(&x)?, sparse.apply_nodes(&csr)?);
                assert!(saved.columns().eq(sparse.columns()));
            }
        }
    }
    Ok(())
}

#[test]
fn implicit_zeros_share_a_leaf_and_width_overflow_is_rejected() -> Result<()> {
    // Materializing this input would cost 16 GiB. Repeated feature
    // draws must still skip structurally empty columns cheaply.
    let (n, width) = (32768, 65536);
    let mut offsets = vec![0; n + 1];
    offsets[n] = 1;
    let x = CsrMatrix::new((n, width), offsets, vec![width - 1], vec![-2.])?;
    let cfg = RandomTreesEmbedding::new()
        .with_n_estimators(1)
        .with_max_depth(1);
    let model = cfg.fit(&x)?;
    assert_eq!(model.n_features_out(), 2);
    assert_eq!(model.apply(&x)?[[0, 0]], 1);
    let z = model.transform(&x)?;
    assert_eq!(z.row(n - 1).next(), Some((0, 1.)));
    assert_eq!(z.row(0).next(), Some((1, 1.)));
    let blank = CsrMatrix::new((2, width), vec![0, 0, 0], vec![], vec![])?;
    assert_eq!(model.apply_nodes(&blank)?, array![[2], [2]]);
    assert_eq!(cfg.fit_with_replacement(&blank, 2)?.n_features_out(), 1);
    let huge = CsrMatrix::new((2, usize::MAX), vec![0, 0, 0], vec![], vec![])?;
    assert!(cfg.fit(&huge).is_err());
    assert!(cfg.fit_with_replacement(&huge, 2).is_err());
    assert!(model.apply_nodes(&huge).is_err());
    assert!(model.apply(&huge).is_err());
    assert!(model.transform(&huge).is_err());
    Ok(())
}

#[cfg(feature = "serde")]
#[test]
fn reloading_embedding_checks_leaf_ranks_and_rebuilds_offsets() -> Result<()> {
    use serde_json::{from_value, json, to_value};
    use sklearn_rust::ensemble::FittedRandomTreesEmbedding;
    let model = RandomTreesEmbedding::new()
        .with_n_estimators(2)
        .fit(&array![[0.], [1.]])?;
    let state = to_value(model).unwrap();
    assert!(state.get("offsets").is_none());
    for (path, value) in [
        ("/trees/0/nodes/0/Split/right", json!(15)),
        ("/trees/0/nodes/0/Split/feature", json!(1)),
        ("/trees/1/nodes/1/Leaf/id", json!(1)),
        ("/trees/1/nodes/2/Leaf/count", json!(2)),
        ("/trees/0/leaves", json!(usize::MAX)),
        ("/samples", json!(3)),
        ("/width", json!(0)),
        ("/trees", json!([])),
    ] {
        let mut bad = state.clone();
        *bad.pointer_mut(path).unwrap() = value;
        assert!(
            from_value::<FittedRandomTreesEmbedding>(bad).is_err(),
            "{path}"
        );
    }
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
