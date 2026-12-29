use sklearn_rust::{
    Array2, Matrix, Result, array,
    csr::{CsrMatrix, Features},
    neighbors::{
        KNeighborsClassifier, KNeighborsRegressor, RadiusNeighborsClassifier,
        RadiusNeighborsRegressor, Weights,
    },
};

#[test]
fn one_search_supports_distinct_class_sets_and_regression_columns() -> Result<()> {
    let x = array![[0.], [1.], [2.], [6.]];
    let y = array![[1, 7], [1, 2], [4, 7], [4, 9]];
    let q = array![[0.3], [5.75]];
    let rows = Features::from(&x).to_csr()?;
    let query = Features::from(&q).to_csr()?;
    let m = KNeighborsClassifier::new()
        .with_n_neighbors(2)
        .fit_multiple_sparse(&rows, &y)?;
    assert_eq!(m.classes(), [vec![1, 4], vec![2, 7, 9]]);
    assert_eq!(m.index().n_samples_fit(), 4);
    assert_eq!(m.predict(&q)?, array![[1, 2], [4, 7]]);
    let p = m.predict_proba(&query)?;
    assert_eq!(p[0], array![[1., 0.], [0., 1.]]);
    assert_eq!(p[1], array![[0.5, 0.5, 0.], [0., 0.5, 0.5]]);
    assert!(m.with_outlier_labels(vec![4, 9]).is_err());

    let labels = RadiusNeighborsClassifier::new()
        .with_radius(1.25)
        .fit_multiple(&x, &y)?;
    assert_eq!(labels.predict(&query)?, array![[1, 2], [4, 9]]);
    let y = y.mapv(|z| z as f64);
    let mean = KNeighborsRegressor::new()
        .with_n_neighbors(2)
        .fit_multiple(&x, &y)?;
    assert_eq!(mean.predict(&query)?, array![[1., 4.5], [4., 8.]]);
    let ball = RadiusNeighborsRegressor::new()
        .with_radius(1.25)
        .fit_multiple_sparse(&rows, &y)?;
    assert_eq!(ball.predict(&q)?, array![[1., 4.5], [4., 9.]]);
    assert_eq!(ball.index().n_samples_fit(), 4);
    Ok(())
}

#[test]
fn inverse_distance_recounts_each_target_independently() -> Result<()> {
    let y = array![[90, 3, 5], [7, 12, 5], [7, 12, 5], [7, 12, 5]];
    let q = array![[0.]];
    let sq = Features::from(&q).to_csr()?;
    // At 6 the last three rows have the same total weight as the first.
    // Moving by one ulp can change both winners without a visible change in p.
    for (last, winners) in [
        (6., [7, 3, 5]),
        (6f64.next_down(), [7, 12, 5]),
        (6f64.next_up(), [90, 3, 5]),
    ] {
        let x = array![[1.], [2.], [3.], [last]];
        let sx = Features::from(&x).to_csr()?;
        let k = KNeighborsClassifier::new()
            .with_n_neighbors(4)
            .with_weights(Weights::Distance)
            .fit_multiple(&x, &y)?;
        let r = RadiusNeighborsClassifier::new()
            .with_radius(7.)
            .with_weights(Weights::Distance)
            .fit_multiple_sparse(&sx, &y)?;
        assert_eq!(k.predict(&sq)?.row(0).to_vec(), winners);
        assert_eq!(r.predict(&q)?.row(0).to_vec(), winners);
        let p = k.predict_proba(&sq)?;
        assert_eq!(p, r.predict_proba(&q)?);
        assert_eq!(p[0], array![[0.5, 0.5]]);
        assert_eq!(p[1], p[0]);
        assert_eq!(p[2], array![[1.]]);
    }
    Ok(())
}

#[test]
fn shared_neighbors_match_independent_columns_for_every_search_route() -> Result<()> {
    for width in [4, 17] {
        let x = Matrix::from_shape_fn((144, width), |(i, j)| {
            ((i * 17 + j * 11 + i * j) % 41) as f64 - 17.
        });
        let rows = Features::from(&x).to_csr()?;
        let q = Matrix::from_shape_fn((69, width), |(i, j)| x[[i, j]] + (i % 4) as f64 * 0.125);
        let query = Features::from(&q).to_csr()?;
        let y = Array2::from_shape_fn((x.nrows(), 4), |(i, j)| i % [1, 2, 5, 67][j] + j);
        let t = y.mapv(|v| v as f64 - 1.25);
        for weight in [Weights::Uniform, Weights::Distance] {
            let c = KNeighborsClassifier::new()
                .with_n_neighbors(9)
                .with_weights(weight);
            let r = KNeighborsRegressor::new()
                .with_n_neighbors(9)
                .with_weights(weight);
            let votes = c.fit_multiple(&x, &y)?;
            let means = r.fit_multiple(&x, &t)?;
            let compressed = c.fit_multiple_sparse(&rows, &y)?;
            let sparse_means = r.fit_multiple_sparse(&rows, &t)?;
            let predictions = votes.predict(&q)?;
            let p = votes.predict_proba(&q)?;
            let numbers = means.predict(&q)?;
            assert_eq!(compressed.predict(&q)?, predictions);
            assert_eq!(votes.predict(&query)?, predictions);
            assert_eq!(compressed.predict_proba(&query)?, p);
            assert_eq!(sparse_means.predict(&query)?, numbers);
            for (j, matrix) in p.iter().enumerate() {
                let target = c.fit(&x, &y.column(j).to_owned())?;
                assert_eq!(votes.classes()[j], target.classes());
                assert_eq!(predictions.column(j), target.predict(&q)?);
                assert_eq!(*matrix, target.predict_proba(&q)?);
                let single = r.fit(&x, &t.column(j).to_owned())?;
                assert_eq!(numbers.column(j), single.predict(&q)?);
            }
        }
    }
    Ok(())
}

#[test]
fn every_regression_column_keeps_small_or_extreme_responses() -> Result<()> {
    let a = 2f64.powi(60);
    let m = f64::MAX;
    let tiny = f64::from_bits(1);
    let q = array![[0.]];
    let sq = Features::from(&q).to_csr()?;
    for (x, response, weights) in [
        (
            array![[0.], [0.], [0.]],
            array![a, 3., -a],
            Weights::Uniform,
        ),
        (
            array![[1.], [2.], [4.]],
            array![a, 3.5, -4. * a],
            Weights::Distance,
        ),
        // Only the exact matches contribute, even if a farther row is in range.
        (
            array![[0.], [0.], [0.], [1.]],
            array![a, 3., -a, m],
            Weights::Distance,
        ),
    ] {
        let sx = Features::from(&x).to_csr()?;
        let y = Matrix::from_shape_fn((x.nrows(), 4), |(i, j)| {
            [response[i], -response[i], m, tiny][j]
        });
        let expected = array![[1., -1., m, tiny]];
        let k = KNeighborsRegressor::new()
            .with_n_neighbors(x.nrows())
            .with_weights(weights);
        let r = RadiusNeighborsRegressor::new()
            .with_radius(4.)
            .with_weights(weights);
        assert_eq!(k.fit_multiple(&x, &y)?.predict(&sq)?, expected);
        assert_eq!(k.fit_multiple_sparse(&sx, &y)?.predict(&q)?, expected);
        assert_eq!(r.fit_multiple(&x, &y)?.predict(&q)?, expected);
        assert_eq!(r.fit_multiple_sparse(&sx, &y)?.predict(&sq)?, expected);
    }
    Ok(())
}

#[test]
fn duplicate_zeros_and_empty_balls_do_not_expand_sparse_inputs() -> Result<()> {
    let p = usize::MAX;
    let x = CsrMatrix::new((3, p), vec![0, 0, 1, 2], vec![0, p - 1], vec![0., 2.])?;
    let q = CsrMatrix::new((2, p), vec![0, 0, 1], vec![p - 1], vec![8.])?;
    let y = array![[9, 2], [3, 2], [3, 8]];
    let cfg = RadiusNeighborsClassifier::new()
        .with_weights(Weights::Distance)
        .with_radius(2.);
    let model = cfg.fit_multiple_sparse(&x, &y)?;
    assert!(model.predict(&q).is_err());
    assert!(model.predict_proba(&q).is_err());
    assert!(model.clone().with_outlier_labels(vec![9]).is_err());
    let model = model.with_outlier_labels(vec![9, 99])?;
    assert_eq!(model.predict(&q)?, array![[3, 2], [9, 99]]);
    assert_eq!(
        model.predict_proba(&q)?,
        [array![[0.5, 0.5], [0., 1.]], array![[1., 0.], [0., 0.]]]
    );
    let both = cfg
        .with_outlier_label(Some(12))
        .fit_multiple_sparse(&x, &y)?;
    assert_eq!(both.predict(&q)?.row(1), array![12, 12]);
    let t = y.mapv(|v| v as f64);
    let m = RadiusNeighborsRegressor::new()
        .with_weights(Weights::Distance)
        .with_radius(2.)
        .fit_multiple_sparse(&x, &t)?;
    let values = m.predict(&q)?;
    assert_eq!(values.row(0), array![6., 2.]);
    assert!(values.row(1).iter().all(|v| v.is_nan()));
    Ok(())
}

#[test]
fn reject_invalid_targets_settings_and_queries() -> Result<()> {
    let x = array![[0.], [1.]];
    let c = KNeighborsClassifier::new().with_n_neighbors(1);
    assert!(c.fit_multiple(&x, &Array2::zeros((2, 0))).is_err());
    assert!(c.fit_multiple(&x, &array![[1, 2]]).is_err());
    assert!(
        c.with_n_neighbors(3)
            .fit_multiple(&x, &array![[1], [2]])
            .is_err()
    );
    let fit = c.fit_multiple(&x, &array![[1], [2]])?;
    assert_eq!(fit.predict(&x)?.dim(), (2, 1));
    assert!(fit.predict(&array![[f64::NAN]]).is_err());
    assert!(fit.predict_proba(&array![[0., 1.]]).is_err());
    let r = RadiusNeighborsRegressor::new();
    assert!(r.fit_multiple(&x, &Matrix::zeros((2, 0))).is_err());
    assert!(
        r.fit_multiple(&x, &array![[0., 2.], [3., f64::INFINITY]])
            .is_err()
    );
    assert!(r.fit_multiple(&x, &array![[1., 2.]]).is_err());
    assert!(r.with_radius(-1.).fit_multiple(&x, &x).is_err());
    assert_eq!(r.fit_multiple(&x, &x)?.predict(&x)?.dim(), (2, 1));
    Ok(())
}

#[cfg(feature = "serde")]
#[test]
fn checkpoints_validate_every_output_against_the_shared_index() -> Result<()> {
    use serde_json::{from_value, json, to_value};
    use sklearn_rust::neighbors::{MultiNeighborClassifier, MultiNeighborRegressor, SparseIndex};
    let x = array![[0.], [1.], [2.]];
    let rows = Features::from(&x).to_csr()?;
    let c = RadiusNeighborsClassifier::new()
        .with_outlier_label(Some(42))
        .fit_multiple_sparse(&rows, &array![[9, 2], [3, 2], [3, 8]])?;
    let saved = to_value(&c).unwrap();
    let loaded: MultiNeighborClassifier<SparseIndex> = from_value(saved.clone()).unwrap();
    let q = array![[0.], [7.]];
    assert_eq!(c.predict(&q)?, loaded.predict(&q)?);
    assert_eq!(c.predict_proba(&q)?, loaded.predict_proba(&q)?);
    for (path, value) in [
        ("/encoded/1/data/2", json!(2)),
        ("/encoded/1/data", json!([0, 0, 0])),
        ("/classes/1", json!([8, 2])),
        ("/classes", json!([[3, 9]])),
        ("/outlier_labels", json!([42])),
        ("/index/metric", json!("Manhattan")),
    ] {
        let mut bad = saved.clone();
        *bad.pointer_mut(path).unwrap() = value;
        assert!(
            from_value::<MultiNeighborClassifier<SparseIndex>>(bad).is_err(),
            "{path}"
        );
    }
    let r = KNeighborsRegressor::new()
        .with_n_neighbors(1)
        .fit_multiple(&x, &array![[0., 2.], [4., 5.], [8., 9.]])?;
    let mut saved = to_value(&r).unwrap();
    let loaded: MultiNeighborRegressor = from_value(saved.clone()).unwrap();
    assert_eq!(loaded.predict(&rows)?, r.predict(&x)?);
    saved["targets"]["dim"] = json!([2, 3]);
    assert!(from_value::<MultiNeighborRegressor>(saved).is_err());
    Ok(())
}
