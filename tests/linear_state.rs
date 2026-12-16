#![cfg(feature = "serde")]

use serde_json::{from_value, json, to_value};
use sklearn_rust::{
    Result, array,
    linear_model::{
        LogisticModel, LogisticRegression, MultiLinearModel, RidgeClassifier, RidgeDecision,
        RidgeStats,
    },
};

#[test]
fn equal_lines_can_need_different_updates_after_reload() -> Result<()> {
    for (span, target, expected) in [(1., 1.5, 1.), (2., 2.25, 1.8)] {
        let stats = RidgeStats::from_batch(&array![[-span], [span]], &array![-target, target])?;
        let mut restored: RidgeStats = from_value(to_value(stats).unwrap()).unwrap();
        let predict = |s: &RidgeStats| s.solve(1.)?.predict_one(&[4.]);
        assert!((predict(&restored)? - 4.).abs() < 1e-14);
        restored.partial_fit(&array![[3.]], &array![0.])?;
        assert!((predict(&restored)? - expected).abs() < 1e-14);
    }
    Ok(())
}

#[test]
fn old_ridge_arrays_keep_their_layout_and_reject_corrupt_dimensions() {
    let saved = json!({
        "count": 2,
        "mx": {"v":1, "dim":[2], "data":[0.,0.]},
        "my": 0.,
        "gram": {"v":1, "dim":[2,2], "data":[2.,4.,4.,8.]},
        "rhs": {"v":1, "dim":[2], "data":[6.,12.]}
    });
    // A JSON stream need not give a length up front; an in-memory
    // value can. Both must match the original training statistics.
    let fresh = RidgeStats::from_batch(&array![[-1., -2.], [1., 2.]], &array![-3., 3.]).unwrap();
    assert_eq!(to_value(&fresh).unwrap(), saved);
    for model in [
        from_value::<RidgeStats>(saved.clone()).unwrap(),
        serde_json::from_slice(&serde_json::to_vec(&saved).unwrap()).unwrap(),
    ] {
        assert_eq!(model.solve(1.).unwrap().coef, fresh.solve(1.).unwrap().coef);
    }
    for (key, value) in [
        ("v", json!(2)),
        ("dim", json!([1, 4])),
        ("dim", json!([usize::MAX, usize::MAX])),
        ("data", json!([2., 4., 4.])),
        ("data", json!([2., 4., 4., -8.])),
    ] {
        let mut bad = saved.clone();
        bad["gram"][key] = value;
        assert!(from_value::<RidgeStats>(bad).is_err(), "{key}");
    }
}

#[test]
fn reloaded_margins_must_still_index_the_sorted_labels() -> Result<()> {
    let x = array![[-1., 0.], [1., 0.], [0., 1.], [0., -1.]];
    let query = array![[-2., 1.], [2., 1.]];
    for y in [array![8, 2, 8, 2], array![8, 2, 9, 2]] {
        let ridge = RidgeClassifier::default().fit(&x, &y)?;
        let logit = LogisticRegression::default().fit(&x, &y)?;
        let a = to_value(&ridge).unwrap();
        let b = to_value(&logit).unwrap();
        let restored: RidgeDecision = from_value(a.clone()).unwrap();
        assert_eq!(ridge.predict(&query)?, restored.predict(&query)?);
        let restored: LogisticModel = from_value(b.clone()).unwrap();
        assert_eq!(
            logit.predict_proba(&query)?,
            restored.predict_proba(&query)?
        );
        for labels in [
            json!([2]),
            json!([8, 2]),
            json!([2, 2]),
            json!([2, 8, 9, 10]),
        ] {
            let mut bad = a.clone();
            bad["classes"] = labels.clone();
            assert!(from_value::<RidgeDecision>(bad).is_err());
            let mut bad = b.clone();
            bad["classes"] = labels;
            assert!(from_value::<LogisticModel>(bad).is_err());
        }
        let mut bad = b;
        bad["stop_reason"] = json!("PartialFit");
        assert!(from_value::<LogisticModel>(bad).is_err());
    }
    Ok(())
}

#[test]
fn mismatched_intercepts_are_rejected_before_prediction() -> Result<()> {
    let x = array![[0.], [1.], [2.], [3.]];
    let binary = LogisticRegression::default().fit(&x, &array![0, 0, 1, 1])?;
    let multi = RidgeClassifier::default().fit(&x, &array![0, 1, 2, 0])?;
    let mut a = to_value(&binary).unwrap();
    let mut b = to_value(&multi.model).unwrap();
    std::mem::swap(&mut a["intercept"], &mut b["intercept"]);
    assert!(from_value::<LogisticModel>(a).is_err());
    assert!(from_value::<MultiLinearModel>(b).is_err());
    Ok(())
}
