//! A supervised rule changes the search limits while retaining the fitted distance.
use sklearn_rust::{
    Result, array,
    csr::Features,
    neighbors::{
        DistanceMetric::{Euclidean, Manhattan, Minkowski, SquaredEuclidean},
        KNeighborsClassifier, KNeighborsRegressor, LocalOutlierFactor, NearestNeighbors,
        RadiusNeighborsClassifier, RadiusNeighborsRegressor,
        SearchAlgorithm::{Brute, KdTree},
        Weights,
    },
};

#[test]
fn a_manhattan_tree_changes_the_vote_and_the_closed_ball() -> Result<()> {
    let x = array![[3., 0.], [2., 2.]];
    let q = array![[0., 0.]];
    let query = Features::from(&q).to_csr()?;
    let y = array![7, 4];
    let vote = KNeighborsClassifier::new().with_n_neighbors(1);
    assert_eq!(vote.fit(&x, &y)?.predict(&q)?, array![4]);
    for algorithm in [Brute, KdTree] {
        let index = NearestNeighbors::new()
            .with_n_neighbors(2)
            .with_radius(0.)
            .fit_owned_with_algorithm(x.clone(), Minkowski(1.), algorithm)?;
        let fit = vote.fit_index(index.clone(), y.clone())?;
        assert_eq!(fit.index().effective_metric(), Manhattan);
        assert_eq!(fit.index().effective_algorithm(), algorithm);
        assert_eq!(fit.kneighbors(&q)?[0], [(0, 3.)]);
        assert_eq!(fit.predict_rows((&query).into())?, array![7]);
        assert_eq!(fit.predict_proba(&q)?, array![[0., 1.]]);
        let ball = RadiusNeighborsClassifier::new()
            .with_radius(3.)
            .with_outlier_label(Some(8))
            .fit_index(index, y.clone())?;
        assert_eq!(ball.index().transform(&q)?[0], [(0, 3.)]);
        assert_eq!(ball.predict(&array![[0., 0.], [-1., 0.]])?, array![7, 8]);
        assert_eq!(ball.index().effective_algorithm(), algorithm);
    }
    Ok(())
}

#[test]
fn sparse_distance_weights_use_the_same_edges_for_each_target() -> Result<()> {
    let x = array![[3., 0.], [2., 2.]];
    let rows = Features::from(&x).to_csr()?;
    let q = array![[0., 0.]];
    let query = Features::from(&q).to_csr()?;
    let index = NearestNeighbors::new()
        .with_n_neighbors(1)
        .fit_sparse_with_metric(&rows, Manhattan)?;
    let fit = KNeighborsClassifier::new()
        .with_n_neighbors(2)
        .with_weights(Weights::Distance)
        .fit_multiple_index(index.clone(), array![[7, 1], [4, 2]])?;
    assert_eq!(fit.predict(&q)?, array![[7, 1]]);
    let p = fit.predict_proba(&query)?;
    assert_eq!(p[0], array![[3. / 7., 4. / 7.]]);
    assert_eq!(p[1], array![[4. / 7., 3. / 7.]]);
    let mean = KNeighborsRegressor::new()
        .with_n_neighbors(2)
        .with_weights(Weights::Distance)
        .fit_index(index.clone(), array![0., 7.])?;
    assert_eq!(mean.predict_rows((&query).into())?, array![3.]);
    let ball = RadiusNeighborsRegressor::new()
        .with_radius(3.)
        .fit_multiple_index(index, array![[0., 7.], [9., 2.]])?;
    assert_eq!(ball.predict(&query)?, array![[0., 7.]]);
    assert_eq!(ball.index().effective_metric(), Manhattan);
    Ok(())
}

#[test]
fn squared_distances_determine_weights_and_membership_before_rounding() -> Result<()> {
    let x = array![[67108864., 1.], [67108864., 0.]];
    let q = array![[0., 0.]];
    let sparse = Features::from(&x).to_csr()?;
    let query = Features::from(&q).to_csr()?;
    let rule = NearestNeighbors::new();
    let ball = RadiusNeighborsClassifier::new().with_radius(2_f64.powi(52));
    // Squaring the rounded Euclidean norms here would admit both points.
    let fit = ball.fit_index(rule.fit_with_metric(&x, SquaredEuclidean)?, array![1, 9])?;
    assert_eq!(fit.predict_rows((&query).into())?, array![9]);
    let fit = ball.fit_multiple_index(
        rule.fit_sparse_with_metric(&sparse, SquaredEuclidean)?,
        array![[1, 4], [9, 8]],
    )?;
    assert_eq!(fit.predict(&q)?, array![[9, 8]]);
    let index = rule.fit_with_metric(&array![[1.], [2.]], SquaredEuclidean)?;
    let mean = KNeighborsRegressor::new()
        .with_n_neighbors(2)
        .with_weights(Weights::Distance)
        .fit_multiple_index(index, array![[0., 5.], [5., 0.]])?;
    assert_eq!(mean.predict(&array![[0.]])?, array![[1., 4.]]);
    Ok(())
}

#[test]
fn outlier_densities_and_novelty_use_the_fitted_metric() -> Result<()> {
    let x = array![[0., 0.], [1., 0.], [2., 2.]];
    let rows = Features::from(&x).to_csr()?;
    let q = array![[1., -2.]];
    let rule = LocalOutlierFactor::new().with_n_neighbors(1);
    for (metric, train, novelty) in [
        (Euclidean, 5_f64.sqrt(), 2.),
        (Manhattan, 3., 2.),
        (SquaredEuclidean, 5., 4.),
    ] {
        let search = NearestNeighbors::new();
        let dense = rule.fit_index(search.fit_with_metric(&x, metric)?)?;
        let sparse = rule.fit_index(search.fit_sparse_with_metric(&rows, metric)?)?;
        let expected = |d: f64| -(d + 1e-10) / (1. + 1e-10);
        assert_eq!(dense.index().effective_metric(), metric);
        assert_eq!(
            dense.negative_outlier_factor,
            sparse.negative_outlier_factor
        );
        assert!((dense.negative_outlier_factor[2] - expected(train)).abs() < 1e-13);
        assert_eq!(dense.score_samples(&q)?, sparse.score_samples(&q)?);
        assert!((dense.score_samples(&q)?[0] - expected(novelty)).abs() < 1e-13);
    }
    Ok(())
}

#[test]
fn an_existing_index_does_not_bypass_limit_or_target_validation() -> Result<()> {
    let index = NearestNeighbors::new().fit_with_metric(&array![[0.], [2.]], Manhattan)?;
    for k in [0, 3] {
        assert!(
            KNeighborsClassifier::new()
                .with_n_neighbors(k)
                .fit_index(index.clone(), array![7, 8])
                .is_err()
        );
    }
    for radius in [-1., f64::NAN, f64::INFINITY] {
        assert!(
            RadiusNeighborsRegressor::new()
                .with_radius(radius)
                .fit_index(index.clone(), array![1., 2.])
                .is_err()
        );
    }
    assert!(
        RadiusNeighborsRegressor::new()
            .fit_index(index.clone(), array![1., f64::NAN])
            .is_err()
    );
    assert!(
        RadiusNeighborsClassifier::new()
            .fit_multiple_index(index.clone(), array![[1, 2]])
            .is_err()
    );
    assert!(
        LocalOutlierFactor::new()
            .with_n_neighbors(0)
            .fit_index(index.clone())
            .is_err()
    );
    assert_eq!(LocalOutlierFactor::new().fit_index(index)?.n_neighbors, 1);
    Ok(())
}

#[cfg(feature = "serde")]
#[test]
fn response_checkpoints_require_matching_distances()
-> std::result::Result<(), Box<dyn std::error::Error>> {
    use serde_json::{from_value, json, to_value};
    use sklearn_rust::neighbors::{
        FittedLocalOutlierFactor, FittedRadiusNeighborsRegressor, MultiNeighborClassifier,
        SparseIndex,
    };

    let x = array![[3., 0.], [2., 2.], [4., 8.]];
    let q = array![[0., 0.]];
    let rule = NearestNeighbors::new();
    let index = rule.fit_owned_with_leaf_size(x.clone(), Manhattan, KdTree, 1)?;
    let mean = RadiusNeighborsRegressor::new().with_radius(3.);
    let legacy = to_value(mean.fit(&x, &array![1., 3., 5.])?)?;
    assert!(legacy.get("metric").is_none() && legacy["index"].get("metric").is_none());
    let restored: FittedRadiusNeighborsRegressor = from_value(legacy)?;
    assert_eq!(restored.predict(&q)?, array![2.]);
    let mut record = to_value(mean.fit_index(index.clone(), array![1., 3., 5.])?)?;
    let saved: FittedRadiusNeighborsRegressor = from_value(record.clone())?;
    assert_eq!(saved.index().effective_algorithm(), KdTree);
    assert_eq!(saved.index().leaf_size(), 1);
    assert_eq!(saved.predict(&q)?, array![1.]);
    record.as_object_mut().unwrap().remove("metric");
    assert!(from_value::<FittedRadiusNeighborsRegressor>(record).is_err());
    let mut record = to_value(LocalOutlierFactor::new().fit_index(index)?)?;
    let restored: FittedLocalOutlierFactor = from_value(record.clone())?;
    assert_eq!(restored.index().effective_metric(), Manhattan);
    assert_eq!(restored.index().leaf_size(), 1);
    record["index"]["metric"] = json!("Euclidean");
    assert!(from_value::<FittedLocalOutlierFactor>(record).is_err());
    let rows = Features::from(&x).to_csr()?;
    let vote = KNeighborsClassifier::new().with_n_neighbors(1);
    let mut record = to_value(vote.fit_multiple_index(
        rule.fit_sparse_with_metric(&rows, SquaredEuclidean)?,
        array![[1, 2], [3, 4], [5, 6]],
    )?)?;
    let saved: MultiNeighborClassifier<SparseIndex> = from_value(record.clone())?;
    assert_eq!(saved.predict(&q)?, array![[3, 4]]);
    record["metric"] = json!("Manhattan");
    assert!(from_value::<MultiNeighborClassifier<SparseIndex>>(record).is_err());
    Ok(())
}
