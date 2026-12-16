#![cfg(feature = "serde")]

use serde_json::{Value, from_value, json, to_value};
use sklearn_rust::{
    Matrix, array,
    csr::CsrMatrix,
    ensemble::{FittedIsolationForest, IsolationForest},
};

type Result = std::result::Result<(), Box<dyn std::error::Error>>;

#[test]
fn reload_keeps_the_fitted_missing_direction_and_path_lengths() -> Result {
    let x = Matrix::from_shape_fn((91, 4), |(i, j)| {
        if (i + j) % 5 == 0 {
            f64::NAN
        } else {
            ((i * (j + 3)) % 19) as f64
        }
    });
    let q = array![
        [f64::NAN, 1., 1., 0.],
        [0., 0., f64::NAN, f64::NAN],
        [3., 3., 1., 2.]
    ];
    let config = IsolationForest::new()
        .with_random_state(42)
        .with_n_estimators(13)
        .with_max_samples(Some(29))
        .with_contamination(Some(0.1));
    for fitted in [config.fit(&x)?, config.fit_with_replacement(&x)?] {
        let saved = serde_json::to_vec(&fitted)?;
        let restored: FittedIsolationForest = serde_json::from_slice(&saved)?;
        assert_eq!(restored.max_samples, 29);
        assert_eq!(restored.offset, fitted.offset);
        for data in [&x, &q] {
            assert_eq!(restored.score_samples(data)?, fitted.score_samples(data)?);
            assert_eq!(
                restored.decision_function(data)?,
                fitted.decision_function(data)?
            );
            assert_eq!(restored.predict(data)?, fitted.predict(data)?);
        }
    }
    Ok(())
}

#[test]
fn compressed_rows_reproduce_the_same_serialized_trees_and_missing_routes() -> Result {
    let x = CsrMatrix::with_missing(
        (8, 7),
        vec![0, 2, 2, 3, 5, 6, 7, 8, 9],
        vec![0, 6, 0, 1, 6, 3, 6, 0, 6],
        vec![f64::NAN, 2., -1., 0., 2., f64::NAN, f64::NAN, 1., 3.],
    )?;
    let dense = x.to_dense();
    let config = IsolationForest::new()
        .with_n_estimators(19)
        .with_random_state(231)
        .with_max_samples(Some(6))
        .with_contamination(Some(0.15));
    for (a, b) in [
        (config.fit(&dense)?, config.fit_sparse(&x)?),
        (
            config.fit_with_replacement(&dense)?,
            config.fit_sparse_with_replacement(&x)?,
        ),
    ] {
        let bytes = serde_json::to_vec(&b)?;
        assert_eq!(bytes, serde_json::to_vec(&a)?);
        let restored: FittedIsolationForest = serde_json::from_slice(&bytes)?;
        assert_eq!(
            restored.decision_function_sparse(&x)?,
            a.decision_function(&dense)?
        );
    }
    Ok(())
}

#[test]
fn a_partition_requires_valid_children_and_consistent_leaf_mass() -> Result {
    let fitted =
        IsolationForest::new()
            .with_n_estimators(1)
            .fit(&array![[0.], [0.], [1.], [1.]])?;
    let saved = to_value(fitted)?;
    let root = "/trees/0/nodes/0/Split";
    // Equal child sizes, with no missing value seen when splitting.
    assert_eq!(
        saved.pointer(&format!("{root}/missing_left")),
        Some(&Value::Bool(false))
    );
    for (path, invalid) in [
        ("/trees/0/nodes/0/Split/feature", json!(1)),
        ("/trees/0/nodes/0/Split/right", json!(1)),
        ("/trees/0/nodes/0/Split/right", json!(usize::MAX)),
        ("/trees/0/nodes/0/Split/missing_left", Value::Null),
        ("/trees/0/nodes/1/Leaf/count", json!(0)),
        ("/trees/0/nodes/1/Leaf/count", json!(usize::MAX)),
        ("/trees/0/nodes/2/Leaf/id", json!(0)),
        ("/trees/0/leaves", json!(3)),
        ("/trees/0/nodes", json!([])),
        ("/trees", json!([])),
        ("/width", json!(0)),
        ("/offset", json!(0.01)),
        ("/max_samples", json!(0)),
        ("/max_samples", json!(5)),
    ] {
        let mut bad = saved.clone();
        *bad.pointer_mut(path).unwrap() = invalid;
        assert!(from_value::<FittedIsolationForest>(bad).is_err(), "{path}");
    }
    Ok(())
}
