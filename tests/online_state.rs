#![cfg(feature = "serde")]

use serde_json::{from_slice, from_value, json, to_value, to_vec};
use sklearn_rust::{
    Matrix, array,
    cluster::{BisectingClusters, BisectingKMeans, Clusters, KMeans},
    linear_model::{SGDOneClassSVM, SgdOptions, SgdOutlierFit, SgdRate},
};

type Test = Result<(), Box<dyn std::error::Error>>;

#[test]
fn zero_one_class_offset_requires_unit_intercepts_on_reload() -> Test {
    let x = array![[1., 0.], [0., 1.], [-1., 0.]];
    let cfg = SGDOneClassSVM {
        nu: 0.25,
        options: SgdOptions {
            fit_intercept: false,
            average: Some(2),
            learning_rate: SgdRate::Constant(0.1),
            max_iter: 3,
            tol: None,
            ..Default::default()
        },
    };
    let mut original = cfg.fit(&x)?;
    let saved = to_value(&original)?;
    let mut resumed: SgdOutlierFit = from_value(saved.clone())?;
    assert_eq!(resumed.offset(), 0.);
    assert_eq!(resumed.decision_function(&x)?, resumed.score_samples(&x)?);
    for (path, bad) in [
        ("/config/nu", json!(0.)),
        ("/config/options/alpha", json!(0.5)),
        ("/config/options/penalty", json!("L1")),
        ("/config/options/learning_rate", json!({"Pa2": 0.1})),
        ("/state/last/intercept", json!(0.)),
        ("/state/mean/intercept", json!(0.)),
        ("/state/averaged", json!(9)),
    ] {
        let mut edited = saved.clone();
        *edited.pointer_mut(path).unwrap() = bad;
        assert!(from_value::<SgdOutlierFit>(edited).is_err(), "{path}");
    }
    assert!(resumed.partial_fit(&array![[1.]], None).is_err());
    for fit in [&mut original, &mut resumed] {
        fit.partial_fit(&x, None)?;
    }
    assert_eq!(to_vec(&original)?, to_vec(&resumed)?);
    Ok(())
}

#[test]
fn centers_need_finite_geometry_and_in_range_labels() -> Test {
    let x = array![[0.], [1.], [9.], [10.]];
    let fit = KMeans::new(2).fit(&x)?;
    let saved = to_value(&fit)?;
    let loaded: Clusters = from_value(saved.clone())?;
    assert_eq!(loaded.predict(&x)?, fit.labels);
    for (key, bad) in [
        ("labels", to_value(array![0usize, 2])?),
        ("labels", to_value(array![0usize])?),
        ("inertia", json!(-1.)),
        ("iterations", json!(0)),
        ("centers", to_value(Matrix::zeros((2, 0)))?),
    ] {
        let mut edited = saved.clone();
        edited[key] = bad;
        assert!(from_value::<Clusters>(edited).is_err(), "{key}");
    }
    Ok(())
}

#[test]
fn validate_every_route_before_walking_a_reloaded_tree() -> Test {
    let x = array![[0.], [0.], [4.], [4.], [20.], [20.]];
    for k in 1..=6 {
        let tree = BisectingKMeans::new(k).fit(&x)?;
        let restored: BisectingClusters = from_slice(&to_vec(&tree)?)?;
        assert_eq!(restored.predict(&x)?, tree.predict(&x)?);
        assert_eq!(restored.hierarchy().len(), 2 * k - 1);
    }
    let saved = to_value(BisectingKMeans::new(3).fit(&x)?)?;
    for (path, bad) in [
        ("/nodes/0", json!({"Split": 0})),
        ("/nodes/0", json!({"Split": 2})),
        ("/nodes/0", json!({"Split": usize::MAX})),
        ("/nodes/0", json!({"Leaf": 0})),
        ("/nodes/1", json!({"Split": 3})),
        ("/nodes/4", json!({"Leaf": 0})),
        ("/children", to_value(Matrix::zeros((4, 2)))?),
        ("/leaves/centers", to_value(Matrix::zeros((3, 1)))?),
        ("/leaves/iterations", json!(1)),
    ] {
        let mut edited = saved.clone();
        *edited.pointer_mut(path).unwrap() = bad;
        // Whichever child split first, both cannot own the same pair.
        if path == "/nodes/1" {
            edited["nodes"][2] = json!({"Split": 3});
        }
        assert!(from_value::<BisectingClusters>(edited).is_err(), "{path}");
    }
    Ok(())
}
