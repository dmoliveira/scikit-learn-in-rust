use sklearn_rust::workflow::{Dataset, FeatureDataset, Schema, Workflow};

fn schema() -> Schema {
    Schema {
        numerical: vec!["age".into()],
        categorical: vec!["sector".into()],
        target: "target".into(),
    }
}

#[test]
fn train_score_and_validate_inputs() {
    let train = Dataset::from_tsv(schema(), include_str!("fixtures/workflow_train.tsv")).unwrap();
    let test = Dataset::from_tsv(schema(), include_str!("fixtures/workflow_test.tsv")).unwrap();
    let model = Workflow::fit(&train, 0.1).unwrap();
    let predictions = model.predict(&test).unwrap();
    assert!((predictions[0] - 2.036295005807201).abs() < 1e-10);
    assert!((predictions[1] - 4.225609756097561).abs() < 1e-10);
    assert!((model.score(&test).unwrap() - 0.9738914552535272).abs() < 1e-10);
    let mut changed = schema();
    changed.categorical[0] = "other".into();
    let incompatible = Dataset::from_tsv(changed, "age\tother\ttarget\n25\tprivate\t2\n").unwrap();
    assert!(model.predict(&incompatible).is_err());
    for invalid in [
        "sector\tage\ttarget\nprivate\t20\t1\n",
        "age\tsector\ttarget\n20\t\t1\n",
        "age\tsector\ttarget\ninf\tprivate\t1\n",
        "age\tsector\ttarget\n20\tprivate\n",
    ] {
        assert!(Dataset::from_tsv(schema(), invalid).is_err());
    }
    let empty_numeric =
        Dataset::from_tsv(schema(), "age\tsector\ttarget\n\tprivate\t1\n\tpublic\t2\n").unwrap();
    assert!(matches!(
        Workflow::fit(&empty_numeric, 1.),
        Err("all-missing numerical column")
    ));
    let short = Dataset::from_tsv(schema(), "age\tsector\ttarget\n20\tprivate\t1\n").unwrap();
    assert!(matches!(model.score(&short), Err("invalid targets")));
    let constant = Dataset::from_tsv(
        schema(),
        "age\tsector\ttarget\n20\tprivate\t1\n30\tpublic\t1\n",
    )
    .unwrap();
    assert!(matches!(model.score(&constant), Err("undefined score")));
}

#[test]
fn score_checks_target_equality_independently_of_scale() {
    let parse =
        |rows: &str| Dataset::from_tsv(schema(), &format!("age\tsector\ttarget\n{rows}")).unwrap();
    let model = Workflow::fit(&parse("1\ta\t0\n2\tb\t0\n"), 1.).unwrap();
    let check = |model: &Workflow| {
        for value in ["1", "0.1"] {
            let data = parse(&format!("1\ta\t{value}\n2\tb\t{value}\n3\ta\t{value}\n"));
            assert_eq!(model.score(&data), Err("undefined score"));
        }
        // Zero predictions equal the mean of each pair, so R² is exactly zero
        // even when the squared targets underflow.
        for size in ["1", "1e-170", "1e150"] {
            let data = parse(&format!("1\ta\t-{size}\n2\tb\t{size}\n"));
            assert!(model.predict(&data).unwrap().iter().all(|&v| v == 0.));
            assert_eq!(model.score(&data), Ok(0.));
        }
        // The underlying metric still rejects overflow in the stored totals.
        assert!(model.score(&parse("1\ta\t-1e170\n2\tb\t1e170\n")).is_err());
    };
    check(&model);
    #[cfg(feature = "serde")]
    {
        let saved = serde_json::to_vec(&model).unwrap();
        check(&serde_json::from_slice(&saved).unwrap());
    }
}

#[test]
fn unlabeled_prediction_uses_training_schema() {
    let train = Dataset::from_tsv(schema(), include_str!("fixtures/workflow_train.tsv")).unwrap();
    let labeled = Dataset::from_tsv(schema(), include_str!("fixtures/workflow_test.tsv")).unwrap();
    let features =
        FeatureDataset::from_tsv(schema(), include_str!("fixtures/workflow_predict.tsv")).unwrap();
    let model = Workflow::fit(&train, 0.1).unwrap();
    assert_eq!(
        model.predict(&labeled).unwrap(),
        model.predict_features(&features).unwrap()
    );
    for invalid in [
        "sector\tage\nprivate\t25\n",
        "age\tsector\ttarget\n25\tprivate\t2\n",
        "age\tsector\n25\t\n",
        "age\tsector\ninf\tprivate\n",
        "age\tsector\n",
    ] {
        assert!(FeatureDataset::from_tsv(schema(), invalid).is_err());
    }
    let mut changed = schema();
    changed.target = "different".into();
    let incompatible = FeatureDataset::from_tsv(changed, "age\tsector\n25\tprivate\n").unwrap();
    assert!(matches!(
        model.predict_features(&incompatible),
        Err("schema mismatch")
    ));
}

#[cfg(feature = "serde")]
#[test]
fn persistence_roundtrip_and_corruption() {
    let train = Dataset::from_tsv(schema(), include_str!("fixtures/workflow_train.tsv")).unwrap();
    let test = Dataset::from_tsv(schema(), include_str!("fixtures/workflow_test.tsv")).unwrap();
    let model = Workflow::fit(&train, 0.1).unwrap();
    let value = serde_json::to_value(&model).unwrap();
    let restored: Workflow = serde_json::from_value(value.clone()).unwrap();
    assert_eq!(
        model.predict(&test).unwrap(),
        restored.predict(&test).unwrap()
    );
    let features =
        FeatureDataset::from_tsv(schema(), include_str!("fixtures/workflow_predict.tsv")).unwrap();
    assert_eq!(
        model.predict_features(&features).unwrap(),
        restored.predict_features(&features).unwrap()
    );
    for (field, replacement) in [
        ("version", serde_json::json!(2)),
        ("coef", serde_json::json!([1.0])),
        ("intercept", serde_json::Value::Null),
    ] {
        let mut bad = value.clone();
        bad[field] = replacement;
        assert!(serde_json::from_value::<Workflow>(bad).is_err());
    }
    let mut bad = value.clone();
    bad["preprocessing"]["scale"] = serde_json::json!([0.0]);
    assert!(serde_json::from_value::<Workflow>(bad).is_err());
    let mut bad = value.clone();
    bad["preprocessing"]["categories"][0] = serde_json::json!(["public", "private"]);
    assert!(serde_json::from_value::<Workflow>(bad).is_err());
    let mut bad = value.clone();
    bad["preprocessing"]["mean"] = serde_json::json!([]);
    assert!(serde_json::from_value::<Workflow>(bad).is_err());
    let mut bad = value.clone();
    bad["schema"]["numerical"][0] = serde_json::json!("sector");
    assert!(serde_json::from_value::<Workflow>(bad).is_err());
    let mut bad = value;
    bad["preprocessing"]["extra"] = serde_json::json!(true);
    assert!(serde_json::from_value::<Workflow>(bad).is_err());
}
