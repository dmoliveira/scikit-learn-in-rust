#![cfg(feature = "serde")]

mod checkpoint;
use checkpoint::{Test, reject};
use serde_json::{from_slice, from_value, json, to_value, to_vec};
use sklearn_rust::{array, ensemble::*, tree::*};

#[test]
fn boosted_classifiers_restore_each_raw_score_in_stage_order() -> Test {
    let x = array![[0., 1.], [1., 0.], [2., 3.], [3., 0.], [4., 1.], [5., 0.]];
    let rows = sklearn_rust::csr::Features::from(&x).to_csr()?;
    let cfg = GradientBoostingClassifier::new()
        .with_random_state(9)
        .with_subsample(0.7)
        .with_learning_rate(0.25)
        .with_n_estimators(4);
    for y in [
        array![30, 10, 10, 30, 10, 10],
        array![30, 10, 10, 20, 10, 20],
    ] {
        let fit = cfg.fit(&rows, &y)?;
        let saved: FittedGradientBoostingClassifier = from_slice(&to_vec(&fit)?)?;
        assert_eq!(saved.classes(), fit.classes());
        assert_eq!(saved.n_trees_per_iteration(), fit.n_trees_per_iteration());
        assert_eq!(saved.train_score, fit.train_score);
        assert_eq!(saved.oob, fit.oob);
        assert_eq!(saved.feature_importances(), fit.feature_importances());
        assert_eq!(saved.apply(&x)?, fit.apply(&rows)?);
        assert_eq!(saved.predict(&rows)?, fit.predict(&x)?);
        assert_eq!(saved.decision_function(&x)?, fit.decision_function(&rows)?);
        assert_eq!(saved.predict_proba(&x)?, fit.predict_proba(&rows)?);
        let stages = saved.staged_raw_predict(x.clone())?;
        drop(saved);
        assert!(stages.eq(fit.staged_raw_predict(rows.clone())?));
        let state = to_value(&fit)?;
        let mut short = state["model"]["trees"].clone();
        short.as_array_mut().unwrap().pop();
        reject::<FittedGradientBoostingClassifier>(
            &state,
            &[
                ("/classes", json!([10])),
                ("/classes/0", json!(30)),
                ("/classes", json!([10, 20, 30, 40])),
                ("/model/init", to_value(array![0., 0.])?),
                ("/model/rate", json!(0.)),
                ("/model/trees", short),
                ("/model/trees/0/importance", to_value(array![0., 0., 0.])?),
                ("/model/importance/data/0", json!(-1.)),
                ("/model/train_score/data/1", json!(-1.)),
                ("/model/oob/0/data/0", json!(-1.)),
                ("/model/oob/0", to_value(array![0.])?),
                ("/model/oob/1", to_value(array![0.])?),
            ],
        );
    }
    Ok(())
}

#[test]
fn subsampled_boosting_restores_losses_even_at_extreme_weight_scales() -> Test {
    let x = array![[0.], [1.], [2.], [3.]];
    let mut cfg = GradientBoostingRegressor::new()
        .with_n_estimators(2)
        .with_learning_rate(0.5)
        .with_subsample(0.5);
    cfg.options.init_zero = true;
    for (value, weight) in [(4., 4e307), (1., f64::from_bits(1))] {
        let y = sklearn_rust::Vector::from_elem(4, value);
        let w = sklearn_rust::Vector::from_elem(4, weight);
        let model = cfg.fit_with_sample_weight(&x, &y, &w)?;
        let restored: FittedGradientBoostingRegressor = from_slice(&to_vec(&model)?)?;
        let losses = array![0.25, 0.0625] * value * value;
        assert_eq!(restored.train_score, losses);
        assert_eq!(restored.oob, Some((losses.clone(), losses * 3.)));
        assert_eq!(restored.predict(&x)?, model.predict(&x)?);
    }
    Ok(())
}

#[test]
fn boosting_regression_keeps_missing_routes_and_single_value_leaves() -> Test {
    let x = array![[2.], [2.], [f64::NAN], [f64::NAN]];
    let fit = GradientBoostingRegressor::new()
        .with_learning_rate(0.5)
        .with_n_estimators(2)
        .fit(&x, &array![-1., -1., 3., 3.])?;
    let saved: FittedGradientBoostingRegressor = from_slice(&to_vec(&fit)?)?;
    let query = array![[1e6], [f64::NAN]];
    assert_eq!(saved.apply(&query)?, fit.apply(&query)?);
    assert_eq!(saved.predict(&query)?, array![-0.5, 2.5]);
    assert!(saved.oob.is_none());
    assert!(
        saved
            .staged_predict(query.clone())?
            .eq(fit.staged_predict(query)?)
    );
    reject::<FittedGradientBoostingRegressor>(
        &to_value(&fit)?,
        &[
            ("/trees/0/nodes/0/Split/right", json!(1)),
            ("/trees/0/nodes/1/Leaf", to_value(array![0., 1.])?),
            ("/trees", json!([])),
            ("/train_score", to_value(array![1.])?),
            ("/init", to_value(array![0., 0.])?),
        ],
    );
    Ok(())
}

#[test]
fn only_the_missing_branch_can_bypass_an_infinite_threshold() -> Test {
    let x = array![[2.], [2.], [f64::NAN], [f64::NAN]];
    let fit = DecisionTreeClassifier::new().fit(&x, &array![42, 42, 7, 7])?;
    let query = array![[1e30], [f64::NAN]];
    let state = to_value(&fit)?;
    let restored: FittedDecisionTreeClassifier = from_slice(&to_vec(&fit)?)?;
    assert_eq!(restored.predict(&query)?, array![42, 7]);
    assert_eq!(restored.apply(&query)?, array![1, 2]);
    assert_eq!(restored.feature_importances(), fit.feature_importances());
    reject::<FittedDecisionTreeClassifier>(
        &state,
        &[
            ("/tree/nodes/0/Split/right", json!(0)),
            ("/tree/nodes/0/Split/right", json!(1)),
            ("/tree/nodes/0/Split/right", json!(3)),
            ("/tree/nodes/0/Split/feature", json!(1)),
            ("/tree/nodes/0/Split/missing_left", json!(true)),
            ("/tree/nodes/0/Split/threshold", json!(f64::NAN.to_bits())),
            (
                "/tree/nodes/0/Split/threshold",
                json!(f64::NEG_INFINITY.to_bits()),
            ),
            ("/tree/nodes/1/Leaf/data", json!([0., 0.])),
            ("/tree/nodes/2/Leaf/data", json!([-1., 2.])),
            ("/tree/depth", json!(usize::MAX)),
            ("/classes", json!([])),
            ("/classes", json!([7])),
            ("/classes", json!([7, 7])),
            ("/classes", json!([42, 7])),
        ],
    );
    Ok(())
}

#[test]
fn children_must_own_disjoint_complete_subtrees() -> Test {
    let x = array![[0., 0.], [0., 1.], [1., 0.], [1., 1.]];
    let fit = DecisionTreeRegressor::new().fit(&x, &array![1., 0., 0., 1.])?;
    // XOR: root 0, left subtree [1, 4), right subtree [4, 7).
    let state = to_value(&fit)?;
    let saved: FittedDecisionTreeRegressor = from_value(state.clone())?;
    assert_eq!(saved.predict(&x)?, fit.predict(&x)?);
    assert_eq!(saved.apply(&x)?, fit.apply(&x)?);
    reject::<FittedDecisionTreeRegressor>(
        &state,
        &[
            ("/nodes/1/Split/right", json!(4)), // shared with the root
            ("/nodes/1/Split/right", json!(6)), // inside a sibling
            ("/nodes/4/Split/right", json!(1)), // backwards
            ("/nodes/0/Split/right", json!(5)), // leaves an orphan
            ("/nodes/2/Leaf", to_value(array![0., 1.])?),
            ("/importance/data/0", json!(-1.)),
            ("/impurity_decrease", json!(-1.)),
        ],
    );
    Ok(())
}

#[test]
fn an_unbalanced_tree_loads_and_routes_without_recursion() -> Test {
    // Descend left 8,192 times, then visit each pending right leaf in turn.
    let depth = 8192;
    let mut nodes: Vec<_> = (0..depth)
        .map(|i| Node::Split {
            feature: 0,
            threshold: (depth - i) as f64 - 0.5,
            missing_left: true,
            right: 2 * depth - i,
        })
        .collect();
    nodes.extend((0..=depth).map(|i| Node::Leaf(array![i as f64])));
    let record = json!({
        "nodes": nodes, "importance": array![1.], "impurity_decrease": 1., "depth": depth
    });
    let saved: FittedDecisionTreeRegressor = from_value(record)?;
    let query = array![[f64::NAN], [1.], [17.], [1e6]];
    assert_eq!(
        saved.apply(&query)?,
        array![depth, depth + 1, depth + 17, 2 * depth]
    );
    assert_eq!(saved.predict(&query)?, array![0., 1., 17., depth as f64]);
    Ok(())
}

#[test]
fn forest_members_and_votes_must_agree_on_their_axes() -> Test {
    let x = array![[0.], [1.], [2.]];
    let fit = RandomForestClassifier::new()
        .with_n_estimators(8)
        .with_oob_score(true)
        .fit_with_sample_weight(&x, &array![7, 42, 53], &array![0., 1., 0.])?;
    let state = to_value(&fit)?;
    let saved: FittedForestClassifier = from_value(state.clone())?;
    let oob = saved.out_of_bag.as_ref().unwrap();
    assert_eq!(oob.counts, array![8, 0, 8]);
    assert_eq!(
        oob.predictions,
        array![[0., 1., 0.], [0., 0., 0.], [0., 1., 0.]]
    );
    assert_eq!(saved.predict_proba(&x)?, fit.predict_proba(&x)?);
    reject::<FittedForestClassifier>(
        &state,
        &[
            ("/forest/trees", json!([])),
            ("/forest/trees/7/importance", to_value(array![0., 0.])?),
            ("/forest/trees/3/nodes/0/Leaf", to_value(array![1.])?),
            ("/forest/out_of_bag/counts/data/0", json!(9)),
            ("/forest/out_of_bag/counts/data/0", json!(0)),
            ("/forest/out_of_bag/counts/data/1", json!(1)),
            ("/forest/out_of_bag/predictions", to_value(&x)?),
            ("/forest/out_of_bag/predictions/data/4", json!(1.)),
            ("/forest/out_of_bag/score", json!(1.1_f64.to_bits())),
        ],
    );
    Ok(())
}

#[test]
fn overflowing_prefix_cancels_after_reload_only_on_the_affected_leaf() -> Test {
    // Two terminal nodes per tree. On the left the first two votes overflow,
    // then cancel with the other two. On the right all four votes are 7.
    let x = array![[0.], [1.]];
    let fit = RandomForestRegressor::new()
        .with_bootstrap(false)
        .with_n_estimators(4)
        .fit(&x, &array![0., 7.])?;
    let mut record = to_value(&fit)?;
    for (i, v) in [f64::MAX, f64::MAX, -f64::MAX, -f64::MAX]
        .into_iter()
        .enumerate()
    {
        record["trees"][i]["nodes"][1]["Leaf"]["data"][0] = json!(v);
    }
    let restored: FittedForestRegressor = from_value(record)?;
    let q = sklearn_rust::Matrix::from_shape_fn((519, 1), |(i, _)| f64::from(i % 3 == 0));
    let csr = sklearn_rust::csr::Features::from(&q).to_csr()?;
    let expected = q.column(0).mapv(|v| v * 7.);
    assert_eq!(restored.predict(&q)?, expected);
    assert_eq!(restored.predict(&csr)?, expected);
    Ok(())
}

#[test]
fn one_row_has_an_undefined_out_of_bag_r_squared() -> Test {
    let fit = RandomForestRegressor::new()
        .with_n_estimators(2)
        .with_oob_score(true)
        .fit(&array![[3.]], &array![42.])?;
    let saved: FittedForestRegressor = from_slice(&to_vec(&fit)?)?;
    let oob = saved.out_of_bag.as_ref().unwrap();
    assert!(oob.score.is_nan());
    assert_eq!(oob.counts, array![0]);
    assert_eq!(saved.predict(&array![[5.]])?, array![42.]);
    reject::<FittedForestRegressor>(
        &to_value(&fit)?,
        &[
            ("/out_of_bag/score", json!(0.0_f64.to_bits())),
            ("/out_of_bag/predictions/data/0", json!(42.)),
        ],
    );
    Ok(())
}
