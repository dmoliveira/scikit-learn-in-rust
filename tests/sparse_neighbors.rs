use sklearn_rust::{
    Matrix, Result, array,
    csr::{CsrMatrix, Features},
    neighbors::{
        DistanceMetric, KNeighborsClassifier, KNeighborsRegressor, KNeighborsTransformer,
        LocalOutlierFactor, NearestNeighbors, RadiusNeighborsClassifier, RadiusNeighborsRegressor,
        RadiusNeighborsTransformer, Weights,
    },
};

#[test]
fn sparse_transform_keeps_the_fitted_search_rule() -> Result<()> {
    let x = array![[0., 0.], [1., 0.], [0., 1.], [3., 0.]];
    let q = array![[0., 0.], [5., 0.]];
    let sx = Features::from(&x).to_csr()?;
    let sq = Features::from(&q).to_csr()?;
    let k = KNeighborsTransformer(2);
    let ball = RadiusNeighborsTransformer(1.);
    for (dense, sparse, expected) in [
        (
            k.fit(&x)?,
            k.fit_sparse(&sx)?,
            vec![vec![(0, 0.), (1, 1.)], vec![(3, 2.), (1, 4.)]],
        ),
        (
            ball.fit(&x)?,
            ball.fit_sparse(&sx)?,
            vec![vec![(0, 0.), (1, 1.), (2, 1.)], vec![]],
        ),
    ] {
        assert_eq!(dense.transform_sparse(&sq)?, expected);
        assert_eq!(sparse.transform((&q).into())?, expected);
        assert_eq!(sparse.transform((&sq).into())?, expected);
    }
    assert!(KNeighborsTransformer(5).fit_sparse(&sx).is_err());
    assert!(RadiusNeighborsTransformer(-1.).fit_sparse(&sx).is_err());
    Ok(())
}

#[test]
fn empty_and_explicit_zero_rows_are_distinct_neighbors_at_zero_distance() -> Result<()> {
    // Even one dense row would exceed the address space. All four rows
    // must participate in the scan; row 1 explicitly stores zero.
    let width = usize::MAX;
    let x = CsrMatrix::new(
        (4, width),
        vec![0, 0, 1, 3, 4],
        vec![width - 1, 0, width - 1, 0],
        vec![0., 2., 2., 3.],
    )?;
    let rule = NearestNeighbors::new().with_n_neighbors(2).with_radius(0.);
    let index = rule.fit_sparse(&x)?;
    assert_eq!(
        index.radius_neighbors(None, None)?,
        [vec![(1, 0.)], vec![(0, 0.)], vec![], vec![]]
    );
    assert_eq!(
        index.kneighbors(None, None)?[0],
        [(1, 0.), (2, 8f64.sqrt())]
    );
    assert_eq!(
        index.kneighbors(Some((&x).into()), None)?[0],
        [(0, 0.), (1, 0.)]
    );
    let grid = rule.fit_sparse_with_metric(&x, DistanceMetric::Minkowski(1.))?;
    assert_eq!(grid.effective_metric(), DistanceMetric::Manhattan);
    assert_eq!(grid.kneighbors(None, None)?[0], [(1, 0.), (3, 3.)]);
    assert_eq!(
        grid.radius_neighbors(None, Some(3.))?[0],
        [(1, 0.), (3, 3.)]
    );
    assert!(grid.kneighbors(None, Some(4)).is_err());
    assert!(grid.radius_neighbors(None, Some(f64::NAN)).is_err());
    assert!(grid.kneighbors(Some((&array![[0.]]).into()), None).is_err());
    assert!(rule.with_n_neighbors(0).fit_sparse(&x).is_err());
    Ok(())
}

#[test]
fn mixed_storage_preserves_extreme_gaps_and_a_closed_cutoff() -> Result<()> {
    // Squaring the gap can erase it, or overflow. Shared large entries
    // should cancel before squaring, including for mixed inputs.
    let x = array![
        [1e250, 0., 1e-200],
        [1e250, 0., 0.],
        [1e250, 0., 1e200],
        [0., -1., 0.],
        [0., 1., 0.],
        [0., 1f64.next_up(), 0.]
    ];
    let q = array![[1e250, 0., 0.], [0., 0., 0.]];
    let sx = Features::from(&x).to_csr()?;
    let sq = Features::from(&q).to_csr()?;
    let rule = NearestNeighbors::new().with_n_neighbors(3);
    for metric in [DistanceMetric::Euclidean, DistanceMetric::Manhattan] {
        let dense = rule.fit_with_metric(&x, metric)?;
        let sparse = rule.fit_sparse_with_metric(&sx, metric)?;
        let k = dense.kneighbors(Some(&q), None)?;
        assert_eq!(k[0], [(1, 0.), (0, 1e-200), (2, 1e200)]);
        assert_eq!(dense.kneighbors_sparse(&sq, None)?, k);
        let ball = dense.radius_neighbors(Some(&q), None)?;
        assert_eq!(ball[1], [(3, 1.), (4, 1.)]);
        assert_eq!(dense.radius_neighbors_sparse(&sq, None)?, ball);
        for input in [Features::from(&q), Features::from(&sq)] {
            assert_eq!(sparse.kneighbors(Some(input), None)?, k);
            assert_eq!(sparse.radius_neighbors(Some(input), None)?, ball);
        }
        assert!(dense.kneighbors_sparse(&sx.transpose(), None).is_err());
        assert!(
            sparse
                .radius_neighbors(Some((&Matrix::zeros((0, 3))).into()), None)
                .is_err()
        );
        assert!(
            sparse
                .kneighbors(Some((&array![[0., f64::NAN, 0.]]).into()), None)
                .is_err()
        );
    }
    Ok(())
}

#[test]
fn sparse_search_rejects_an_unrepresentable_distance_even_after_top_k_fills() -> Result<()> {
    let x = CsrMatrix::new((3, 1), vec![0, 0, 0, 1], vec![0], vec![f64::MAX])?;
    let q = CsrMatrix::new((1, 1), vec![0, 1], vec![0], vec![-f64::MAX])?;
    for metric in [DistanceMetric::Euclidean, DistanceMetric::Manhattan] {
        let fit = NearestNeighbors::new().fit_sparse_with_metric(&x, metric)?;
        assert!(fit.kneighbors(Some((&q).into()), Some(1)).is_err());
    }
    Ok(())
}

#[test]
fn sparse_votes_and_means_keep_exact_matches_and_closed_boundaries() -> Result<()> {
    let x = array![[0.], [0.], [1.], [3.]];
    let q = array![[0.], [2.], [5.]];
    let sx = Features::from(&x).to_csr()?;
    let sq = Features::from(&q).to_csr()?;
    let labels = array![9, 4, 9, 7];
    let y = array![2., 4., 9., 15.];
    let k = KNeighborsClassifier::new()
        .with_n_neighbors(3)
        .with_weights(Weights::Distance);
    let cls = k.fit_sparse(&sx, &labels)?;
    assert_eq!(cls.classes(), [4, 7, 9]);
    // The first two training rows split the vote. The third gets no weight.
    assert_eq!(cls.predict_proba(&q)?.row(0), array![0.5, 0., 0.5]);
    assert_eq!(cls.predict(&q)?[0], 4);
    let mean = KNeighborsRegressor::new().with_n_neighbors(3);
    let reg = mean.fit_sparse(&sx, &y)?;
    assert_eq!(
        reg.predict_features((&sq).into())?,
        array![5., 26. / 3., 26. / 3.]
    );
    for input in [Features::from(&q), Features::from(&sq)] {
        let dense = k.fit(&x, &labels)?;
        assert_eq!(cls.predict_features(input)?, dense.predict(&q)?);
        assert_eq!(dense.predict_features(input)?, cls.predict(&q)?);
        assert_eq!(cls.predict_proba_features(input)?, dense.predict_proba(&q)?);
        assert_eq!(dense.predict_proba_features(input)?, cls.predict_proba(&q)?);
        assert_eq!(mean.fit(&x, &y)?.predict_features(input)?, reg.predict(&q)?);
        let radius = RadiusNeighborsClassifier::new().with_radius(1.);
        assert!(
            radius
                .fit_sparse(&sx, &labels)?
                .predict_features(input)
                .is_err()
        );
        let with_fallback = radius
            .with_outlier_label(Some(17))
            .fit_sparse(&sx, &labels)?;
        assert_eq!(with_fallback.predict_features(input)?, array![9, 7, 17]);
        assert_eq!(
            with_fallback.predict_proba_features(input)?.row(2),
            array![0., 0., 0.]
        );
        let mean = RadiusNeighborsRegressor::new().with_weights(Weights::Distance);
        let values = mean.fit_sparse(&sx, &y)?.predict_features(input)?;
        assert_eq!([values[0], values[1]], [3., 12.]);
        assert!(values[2].is_nan());
    }
    assert!(cls.predict(&Matrix::zeros((1, 2))).is_err());
    assert!(cls.predict_proba(&array![[f64::NAN]]).is_err());
    assert!(reg.predict_features((&sx.transpose()).into()).is_err());
    assert!(k.fit_sparse(&sx, &array![1]).is_err());
    assert!(
        mean.fit_sparse(&sx, &array![0., 2., 3., f64::INFINITY])
            .is_err()
    );
    Ok(())
}

#[test]
fn sparse_local_density_excludes_the_row_only_during_training() -> Result<()> {
    // The first two rows are duplicates. The third reaches a dense cluster
    // during training, but reaches itself when submitted as a new query.
    let x = array![[0.], [0.], [1.]];
    let sparse = Features::from(&x).to_csr()?;
    let rule = LocalOutlierFactor::new().with_n_neighbors(1);
    let model = rule.fit_sparse(&sparse)?;
    assert_eq!(
        model.negative_outlier_factor,
        array![-1., -1., -10000000001.]
    );
    assert_eq!(model.training_labels(), array![1, 1, -1]);
    let dense = rule.fit(&x)?;
    for q in [Features::from(&x), Features::from(&sparse)] {
        assert_eq!(model.score_samples_features(q)?, array![-1., -1., -1.]);
        assert_eq!(dense.score_samples_features(q)?, model.score_samples(&x)?);
        assert_eq!(model.decision_function_features(q)?, array![0.5, 0.5, 0.5]);
        assert_eq!(model.predict_features(q)?, array![1, 1, 1]);
    }
    assert!(model.score_samples(&Matrix::zeros((1, 2))).is_err());
    assert!(
        dense
            .predict_features((&sparse.transpose()).into())
            .is_err()
    );
    assert!(rule.fit_sparse(&sparse.transpose()).is_err());
    assert!(rule.with_n_neighbors(0).fit_sparse(&sparse).is_err());
    assert!(rule.with_contamination(0.).fit_sparse(&sparse).is_err());
    let clipped = rule.with_n_neighbors(10).fit_sparse(&sparse)?;
    assert_eq!(clipped.n_neighbors, 2);
    assert_eq!(clipped.negative_outlier_factor, array![-1., -1., -1.]);
    Ok(())
}

#[test]
fn sparse_outlier_scores_retain_wide_rows_and_finite_extreme_ratios() -> Result<()> {
    let last = usize::MAX - 1;
    let x = CsrMatrix::new(
        (4, usize::MAX),
        vec![0, 0, 0, 0, 1],
        vec![last],
        vec![1.2e298],
    )?;
    let model = LocalOutlierFactor::new()
        .with_n_neighbors(2)
        .fit_sparse(&x)?;
    assert!((model.negative_outlier_factor[3] / -1.2e308 - 1.).abs() < 4. * f64::EPSILON);
    assert_eq!(model.predict_features((&x).into())?, array![1, 1, 1, -1]);
    Ok(())
}

#[cfg(feature = "serde")]
#[test]
fn sparse_lof_requires_euclidean_k_neighbors_and_aligned_statistics()
-> std::result::Result<(), Box<dyn std::error::Error>> {
    use serde_json::{from_value, json, to_value};
    use sklearn_rust::neighbors::{FittedLocalOutlierFactor, SparseIndex};
    let x = Features::from(&array![[0.], [1.], [3.]]).to_csr()?;
    let model = LocalOutlierFactor::new()
        .with_n_neighbors(2)
        .fit_sparse(&x)?;
    let state = to_value(&model)?;
    let saved: FittedLocalOutlierFactor<SparseIndex> = from_value(state.clone())?;
    assert_eq!(
        saved.score_samples_features((&x).into())?,
        model.score_samples_features((&x).into())?
    );
    for (field, value) in [
        ("metric", json!("Manhattan")),
        ("by_radius", json!(true)),
        ("defaults", json!({"n_neighbors": 1, "radius": 1.})),
    ] {
        let mut bad = state.clone();
        bad["index"][field] = value;
        assert!(
            from_value::<FittedLocalOutlierFactor<SparseIndex>>(bad).is_err(),
            "{field}"
        );
    }
    let mut bad = state;
    bad["density"] = to_value(array![1., 2.])?;
    assert!(from_value::<FittedLocalOutlierFactor<SparseIndex>>(bad).is_err());
    Ok(())
}

#[test]
fn supervision_never_needs_a_dense_feature_row() -> Result<()> {
    let last = usize::MAX - 1;
    let x = CsrMatrix::new(
        (3, usize::MAX),
        vec![0, 0, 1, 2],
        vec![last, 0],
        vec![1., 2.],
    )?;
    let q = CsrMatrix::new((1, usize::MAX), vec![0, 1], vec![last], vec![1.])?;
    let vote = KNeighborsClassifier::new()
        .with_n_neighbors(1)
        .fit_sparse(&x, &array![6, 9, 2])?;
    let reg = RadiusNeighborsRegressor::new().fit_sparse(&x, &array![1., 5., 9.])?;
    assert_eq!(vote.predict_features((&q).into())?, array![9]);
    assert_eq!(reg.predict_features((&q).into())?, array![3.]);
    Ok(())
}

#[cfg(feature = "serde")]
#[test]
fn sparse_targets_and_metric_are_checked_against_the_reloaded_index()
-> std::result::Result<(), Box<dyn std::error::Error>> {
    use serde_json::{from_value, json, to_value};
    use sklearn_rust::neighbors::{
        FittedKNeighborsClassifier, FittedRadiusNeighborsRegressor, SparseIndex,
    };
    let x = Features::from(&array![[0.], [1.], [3.]]).to_csr()?;
    let cls = KNeighborsClassifier::new()
        .with_n_neighbors(2)
        .fit_sparse(&x, &array![9, 2, 9])?;
    let state = to_value(&cls)?;
    let saved: FittedKNeighborsClassifier<SparseIndex> = from_value(state.clone())?;
    assert_eq!(saved.predict(&array![[0.]])?, array![2]);
    for (path, value) in [
        ("/index/metric", json!("Manhattan")),
        ("/index/defaults/n_neighbors", json!(4)),
        ("/encoded/data/1", json!(2)),
        ("/outlier_label", json!(1)),
    ] {
        let mut bad = state.clone();
        *bad.pointer_mut(path).unwrap() = value;
        assert!(
            from_value::<FittedKNeighborsClassifier<SparseIndex>>(bad).is_err(),
            "{path}"
        );
    }
    let reg = RadiusNeighborsRegressor::new().fit_sparse(&x, &array![2., 4., 9.])?;
    let mut state = to_value(&reg)?;
    let saved: FittedRadiusNeighborsRegressor<SparseIndex> = from_value(state.clone())?;
    assert_eq!(saved.predict(&array![[0.]])?, array![3.]);
    state["targets"] = to_value(array![2., 4.])?;
    assert!(from_value::<FittedRadiusNeighborsRegressor<SparseIndex>>(state).is_err());
    Ok(())
}

#[cfg(feature = "serde")]
#[test]
fn restored_sparse_rows_revalidate_offsets_indices_and_defaults()
-> std::result::Result<(), Box<dyn std::error::Error>> {
    use serde_json::{from_value, json, to_value};
    use sklearn_rust::neighbors::SparseIndex;
    let x = CsrMatrix::new((2, 2), vec![0, 1, 3], vec![0, 0, 1], vec![3., 2., 2.])?;
    let fit = NearestNeighbors::new().fit_sparse_with_metric(&x, DistanceMetric::Manhattan)?;
    let state = to_value(fit)?;
    assert!(state.get("by_radius").is_none());
    let saved: SparseIndex = from_value(state.clone())?;
    let q = Matrix::zeros((1, 2));
    assert_eq!(saved.kneighbors(Some((&q).into()), Some(1))?[0], [(0, 3.)]);
    let mut radius = to_value(RadiusNeighborsTransformer(3.).fit_sparse(&x)?)?;
    let restored: SparseIndex = from_value(radius.clone())?;
    assert_eq!(
        restored.transform((&q).into())?[0],
        [(1, 8f64.sqrt()), (0, 3.)]
    );
    radius["metric"] = json!("Manhattan");
    assert!(from_value::<SparseIndex>(radius).is_err());
    for (path, value) in [
        ("/train/0/1", json!(1)),
        ("/train/1/1", json!(4)),
        ("/train/2/2", json!(0)),
        ("/defaults/n_neighbors", json!(0)),
        ("/defaults/radius", json!(-1.)),
        ("/metric", json!("Cosine")),
    ] {
        let mut bad = state.clone();
        *bad.pointer_mut(path).unwrap() = value;
        assert!(from_value::<SparseIndex>(bad).is_err(), "{path}");
    }
    Ok(())
}
