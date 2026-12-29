#![cfg(feature = "serde")]

use serde_json::{Value, from_value, json, to_value};
use sklearn_rust::{Matrix, array, neighbors::*};

#[test]
fn custom_leaf_size_rebuilds_the_same_partitions_across_reload()
-> Result<(), Box<dyn std::error::Error>> {
    let train = Matrix::from_shape_fn((137, 3), |(i, j)| ((i * (j + 5)) % 17) as f64);
    let rule = NearestNeighbors::new().with_n_neighbors(3);
    let index = rule.fit(&train)?;
    assert!(to_value(&index)?.get("leaf_size").is_none());
    let expected = index.kneighbors(None, None)?;
    for size in [1, 7, 30, 32, 205, usize::MAX] {
        let fitted = rule.fit_owned_with_leaf_size(
            train.clone(),
            DistanceMetric::Euclidean,
            SearchAlgorithm::KdTree,
            size,
        )?;
        let mut record = to_value(&fitted)?;
        assert_eq!(record.get("leaf_size").is_none(), size == 32);
        assert!(record.get("order").is_none());
        let saved: Index = from_value(record.clone())?;
        assert_eq!(saved.leaf_size(), size);
        assert_eq!(saved.kneighbors(None, None)?, expected);
        for bad in [json!(0), json!(-1), json!(1.5), Value::Null] {
            record["leaf_size"] = bad;
            assert!(from_value::<Index>(record.clone()).is_err());
        }
    }
    Ok(())
}

#[test]
fn reload_rebuilds_the_requested_route_without_serializing_pivots()
-> Result<(), Box<dyn std::error::Error>> {
    use DistanceMetric::{Euclidean, Manhattan, SquaredEuclidean};
    use SearchAlgorithm::{Auto, Brute, KdTree};
    let rule = NearestNeighbors::new().with_n_neighbors(4);
    for width in [2, 17] {
        let x = Matrix::from_shape_fn((129, width), |(i, j)| ((i * (j + 1)) % 13) as f64);
        for metric in [Euclidean, Manhattan, SquaredEuclidean] {
            let scan = rule.fit_owned_with_algorithm(x.clone(), metric, Brute)?;
            let nearest = scan.kneighbors(None, None)?;
            let closed = scan.radius_neighbors(Some(&x), Some(5.))?;
            for algorithm in [Auto, Brute, KdTree] {
                if algorithm == KdTree && metric == SquaredEuclidean {
                    continue;
                }
                let index = rule.fit_owned_with_algorithm(x.clone(), metric, algorithm)?;
                let mut state = to_value(&index)?;
                assert!(state.get("order").is_none());
                assert_eq!(state.get("algorithm").is_none(), algorithm == Auto);
                let loaded: Index = from_value(state.clone())?;
                let expected = match algorithm {
                    Auto if width == 2 && metric != SquaredEuclidean => KdTree,
                    Auto => Brute,
                    explicit => explicit,
                };
                assert_eq!(loaded.effective_algorithm(), expected);
                assert_eq!(loaded.effective_metric(), metric);
                assert_eq!(loaded.kneighbors(None, None)?, nearest);
                assert_eq!(loaded.radius_neighbors(Some(&x), Some(5.))?, closed);
                state["algorithm"] = json!("BallTree");
                assert!(from_value::<Index>(state.clone()).is_err());
                if metric == SquaredEuclidean {
                    state["algorithm"] = json!("KdTree");
                    assert!(from_value::<Index>(state).is_err());
                }
            }
        }
    }
    Ok(())
}

#[test]
fn version_one_rows_load_with_or_without_a_length_hint() -> Result<(), Box<dyn std::error::Error>> {
    // A search can be fitted before its default k is usable. An explicit
    // smaller query still works; the row order breaks the tie at [1, 4].
    let record = json!({
        "train": {"v":1, "dim":[3,2], "data":[1.,3.,1.,5.,4.,3.]},
        "defaults": {"n_neighbors":5, "radius":1.},
        "by_radius": false,
    });
    let q = array![[1., 4.]];
    for saved in [
        from_value::<Index>(record.clone())?,
        serde_json::from_slice(&serde_json::to_vec(&record)?)?,
    ] {
        assert_eq!(to_value(&saved)?, record);
        assert_eq!(saved.leaf_size(), 32);
        assert!(saved.kneighbors(Some(&q), None).is_err());
        assert_eq!(saved.kneighbors(Some(&q), Some(2))?[0], [(0, 1.), (1, 1.)]);
    }
    for (field, value) in [
        ("v", json!(2)),
        ("dim", json!([usize::MAX, 2])),
        ("dim", json!([3, 1])),
        ("data", json!([1., 3., 1., 5., 4.])),
    ] {
        let mut bad = record.clone();
        bad["train"][field] = value;
        assert!(from_value::<Index>(bad).is_err(), "{field}");
    }
    Ok(())
}

#[test]
fn a_restart_keeps_the_fitted_norm_but_rejects_unknown_distances()
-> Result<(), Box<dyn std::error::Error>> {
    let x = array![[3., 0.], [2., 2.]];
    let q = array![[0., 0.]];
    let fit = NearestNeighbors::new()
        .with_n_neighbors(1)
        .fit_with_metric(&x, DistanceMetric::Minkowski(1.))?;
    let mut state = to_value(fit)?;
    let saved: Index = from_value(state.clone())?;
    assert_eq!(saved.effective_metric(), DistanceMetric::Manhattan);
    assert_eq!(saved.kneighbors(Some(&q), None)?[0], [(0, 3.)]);
    state["metric"] = json!("Chebyshev");
    assert!(from_value::<Index>(state).is_err());
    Ok(())
}

#[test]
fn rebuild_uses_original_row_ids_even_when_the_tree_splits_ties()
-> Result<(), Box<dyn std::error::Error>> {
    // The row IDs, not the KD-tree visit order, choose among exact matches.
    let x = Matrix::from_shape_fn((257, 2), |(i, j)| ((i + 3 * j) % 7) as f64);
    let fit = NearestNeighbors::new().with_n_neighbors(2).fit(&x)?;
    let mut state = to_value(&fit)?;
    assert!(state.get("order").is_none());
    let saved: Index = from_value(state.clone())?;
    let edges = saved.kneighbors(None, None)?;
    assert_eq!(edges, fit.kneighbors(None, None)?);
    assert_eq!(edges[0], [(7, 0.), (14, 0.)]);
    assert_eq!(edges[7], [(0, 0.), (14, 0.)]);
    assert_eq!(saved.kneighbors(Some(&x), None)?[0], [(0, 0.), (7, 0.)]);
    state["order"] = json!([17, 3, 300]);
    assert!(from_value::<Index>(state).is_err());
    Ok(())
}

#[test]
fn supervised_tables_must_match_the_index_and_its_mode() -> Result<(), Box<dyn std::error::Error>> {
    let x = array![[0.], [1.], [1.], [3.]];
    let fit = KNeighborsClassifier::new()
        .with_n_neighbors(2)
        .with_weights(Weights::Distance)
        .fit(&x, &array![7, 4, 7, 4])?;
    let state = to_value(&fit)?;
    let saved: FittedKNeighborsClassifier = from_value(state.clone())?;
    assert_eq!(saved.predict_proba(&x)?, fit.predict_proba(&x)?);
    for (path, value) in [
        ("/encoded/data/0", json!(2)),
        ("/encoded/data", json!([1, 1, 1, 1])),
        ("/index/defaults/n_neighbors", json!(5)),
        ("/index/defaults/radius", json!(-1.)),
        ("/index/train/dim", json!([2, 2])),
        ("/classes/0", json!(7)),
        ("/outlier_label", json!(9)),
    ] {
        let mut bad = state.clone();
        *bad.pointer_mut(path).unwrap() = value;
        assert!(
            from_value::<FittedKNeighborsClassifier>(bad).is_err(),
            "{path}"
        );
    }
    // A radius fit need not have as many rows as the default k. Its
    // outlier label may be absent from the probability columns.
    let radius = RadiusNeighborsClassifier::new()
        .with_radius(0.)
        .with_outlier_label(Some(100))
        .fit(&x, &array![7, 4, 7, 4])?;
    let radius: FittedRadiusNeighborsClassifier = from_value(to_value(radius)?)?;
    assert_eq!(radius.predict(&array![[2.]])?, array![100]);
    assert_eq!(radius.predict_proba(&array![[2.]])?, array![[0., 0.]]);
    let model = RadiusNeighborsRegressor::new().fit(&x, &array![0., 1., 2., 3.])?;
    let mut bad = to_value(model)?;
    bad["targets"] = to_value(array![1., 2.])?;
    assert!(from_value::<FittedRadiusNeighborsRegressor>(bad).is_err());
    Ok(())
}

#[test]
fn finite_extreme_outlier_statistics_survive_reload() -> Result<(), Box<dyn std::error::Error>> {
    use sklearn_rust::csr::Features;
    let cfg = LocalOutlierFactor::new().with_n_neighbors(3);
    for x in [
        array![[0.], [0.], [0.], [f64::MAX]],
        array![[0.], [0.], [0.], [0.], [1e298]],
    ] {
        let rows = Features::from(&x).to_csr()?;
        let fit = cfg.fit(&x)?;
        let dense: FittedLocalOutlierFactor = from_value(to_value(&fit)?)?;
        let sparse: FittedLocalOutlierFactor<SparseIndex> =
            from_value(to_value(cfg.fit_sparse(&rows)?)?)?;
        assert_eq!(dense.negative_outlier_factor, fit.negative_outlier_factor);
        assert_eq!(sparse.negative_outlier_factor, fit.negative_outlier_factor);
        assert_eq!(dense.score_samples(&x)?, sparse.score_samples(&x)?);
    }
    Ok(())
}

#[test]
fn outlier_statistics_have_one_entry_per_training_row() -> Result<(), Box<dyn std::error::Error>> {
    let x = array![[0.], [1.], [1.], [3.]];
    let fit = LocalOutlierFactor::new().with_n_neighbors(2).fit(&x)?;
    let state = to_value(&fit)?;
    let saved: FittedLocalOutlierFactor = from_value(state.clone())?;
    assert_eq!(saved.training_labels(), fit.training_labels());
    assert_eq!(saved.score_samples(&x)?, fit.score_samples(&x)?);
    // The saved reachability distances were computed in Euclidean space.
    let mut bad = state.clone();
    bad["index"]["metric"] = json!("Manhattan");
    assert!(from_value::<FittedLocalOutlierFactor>(bad).is_err());
    for (path, value) in [
        ("/distances/data/0", json!(-1.)),
        ("/density/data/1", json!(0.)),
        ("/negative_outlier_factor", to_value(array![-1., -2.])?),
        ("/index/by_radius", Value::Bool(true)),
        ("/n_neighbors", json!(1)),
        ("/offset", json!(1.)),
    ] {
        let mut bad = state.clone();
        *bad.pointer_mut(path).unwrap() = value;
        assert!(
            from_value::<FittedLocalOutlierFactor>(bad).is_err(),
            "{path}"
        );
    }
    Ok(())
}

#[test]
fn sparse_response_checkpoints_keep_their_statistics_and_validate_the_index()
-> Result<(), Box<dyn std::error::Error>> {
    use sklearn_rust::csr::Features;

    let x = array![[0.], [0.], [2.], [5.]];
    let q = array![[0.], [1.], [6.]];
    let sx = Features::from(&x).to_csr()?;
    let sq = Features::from(&q).to_csr()?;
    let y = array![7, 2, 2, 7];
    let config = KNeighborsClassifier::new()
        .with_n_neighbors(2)
        .with_weights(Weights::Distance);
    let dense = config.fit(&x, &y)?;
    let state = to_value(config.fit_sparse(&sx, &y)?)?;
    let saved: FittedKNeighborsClassifier<SparseIndex> = from_value(state.clone())?;
    assert_eq!(saved.predict_rows((&sq).into())?, dense.predict(&q)?);
    assert_eq!(
        dense.predict_proba_rows((&sq).into())?,
        saved.predict_proba(&q)?
    );
    for (path, value) in [
        ("/index/defaults/n_neighbors", json!(5)),
        ("/index/metric", json!("Manhattan")),
        ("/index/train/2/0", json!(4)),
        ("/encoded/data/0", json!(2)),
    ] {
        let mut bad = state.clone();
        *bad.pointer_mut(path).unwrap() = value;
        assert!(
            from_value::<FittedKNeighborsClassifier<SparseIndex>>(bad).is_err(),
            "{path}"
        );
    }

    let ball = RadiusNeighborsRegressor::new().with_radius(0.);
    let state = to_value(ball.fit_sparse(&sx, &array![7., 2., 2., 7.])?)?;
    assert_eq!(state["index"]["by_radius"], json!(true));
    let saved: FittedRadiusNeighborsRegressor<SparseIndex> = from_value(state)?;
    let values = saved.predict_rows((&sq).into())?;
    assert_eq!(values[0], 4.5);
    assert!(values[1].is_nan() && values[2].is_nan());

    let lof = LocalOutlierFactor::new().with_n_neighbors(2);
    let state = to_value(lof.fit_sparse(&sx)?)?;
    let saved: FittedLocalOutlierFactor<SparseIndex> = from_value(state.clone())?;
    let dense = lof.fit(&x)?;
    assert_eq!(saved.negative_outlier_factor, dense.negative_outlier_factor);
    assert_eq!(saved.score_rows((&sq).into())?, dense.score_samples(&q)?);
    let mut bad = state;
    bad["index"]["by_radius"] = json!(true);
    assert!(from_value::<FittedLocalOutlierFactor<SparseIndex>>(bad).is_err());
    Ok(())
}

#[test]
fn compressed_training_keeps_the_dense_centroid_checkpoint()
-> Result<(), Box<dyn std::error::Error>> {
    use sklearn_rust::csr::Features;

    let x = array![[4., 1.], [0., 0.], [6., 3.], [2., 0.]];
    let y = array![97, 41, 97, 41];
    let rows = Features::from(&x).to_csr()?;
    let state = to_value(NearestCentroid::fit_sparse(&rows, &y)?)?;
    assert_eq!(state, to_value(NearestCentroid::fit(&x, &y)?)?);
    let saved: NearestCentroid = from_value(state.clone())?;
    assert_eq!(saved.predict_sparse(&rows)?, y);
    assert_eq!(saved.predict(&array![[3., 1.]])?, array![41]);
    for labels in [json!([41]), json!([41, 41]), json!([97, 41])] {
        let mut bad = state.clone();
        bad["labels"] = labels;
        assert!(from_value::<NearestCentroid>(bad).is_err());
    }
    Ok(())
}

#[test]
fn fitted_coordinates_and_density_reject_impossible_settings()
-> Result<(), Box<dyn std::error::Error>> {
    let x = array![[0.], [1.], [1.], [3.]];
    let y = array![9, 9, 42, 42];
    let mut means = to_value(NearestCentroid::fit(&x, &y)?)?;
    means["index"]["by_radius"] = json!(true);
    assert!(from_value::<NearestCentroid>(means).is_err());
    let mut kde = to_value(KernelDensity::fit(&x, 0.5)?)?;
    kde["bandwidth"] = json!(0.);
    assert!(from_value::<KernelDensity>(kde).is_err());
    let nca = NeighborhoodComponentsAnalysis {
        n_components: 1,
        max_iter: 2,
    };
    let fit = nca.fit(&x, &y)?;
    let mut state = to_value(&fit)?;
    let saved: Projection = from_value(state.clone())?;
    assert_eq!(saved.transform(&x)?, fit.transform(&x)?);
    state["components"] = to_value(array![[1.], [2.]])?;
    assert!(from_value::<Projection>(state).is_err());
    Ok(())
}
