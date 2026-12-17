use super::*;

#[test]
#[ignore = "requires the pinned scikit-learn reference environment"]
fn a_single_informative_column_reveals_the_sampled_set() -> PyResult<()> {
    let y = array![-1., -1., 1., 1.];
    Python::initialize();
    Python::attach(|py| {
        let regressor = py
            .import("sklearn.ensemble")?
            .getattr("HistGradientBoostingRegressor")?;
        let kw = PyDict::new(py);
        kw.set_item("max_iter", 1)?;
        kw.set_item("min_samples_leaf", 1)?;
        kw.set_item("max_leaf_nodes", 2)?;
        kw.set_item("learning_rate", 1.)?;
        kw.set_item("early_stopping", false)?;
        let cfg = HistGradientBoostingRegressor::new()
            .with_max_iter(1)
            .with_min_samples_leaf(1)
            .with_max_leaf_nodes(Some(2))
            .with_learning_rate(1.)
            .with_early_stopping(false);
        for seed in [0, 1, 42, 77, u32::MAX as u64] {
            kw.set_item("random_state", seed)?;
            for (width, fraction) in [(7, 0.5), (6, 0.5), (5, 0.7), (2, 0.1), (9, 0.23), (7, 1.)] {
                kw.set_item("max_features", fraction)?;
                let rule = cfg.with_max_features(fraction).with_random_state(seed);
                for signal in 0..width {
                    let mut x = Matrix::zeros((4, width));
                    x.column_mut(signal).assign(&y);
                    let mut q = Matrix::zeros((1, width));
                    q[[0, signal]] = 0.5;
                    let expected: f64 = regressor
                        .call((), Some(&kw))?
                        .call_method1("fit", (x.to_pyarray(py), y.to_pyarray(py)))?
                        .call_method1("predict", (q.to_pyarray(py),))?
                        .get_item(0)?
                        .extract()?;
                    let actual = rule.fit(&x, &y).unwrap().predict(&q).unwrap()[0];
                    assert!(
                        (expected - actual).abs() < 1e-12,
                        "seed={seed}, width={width}, fraction={fraction}, signal={signal}: {actual} vs {expected}"
                    );
                }
            }
        }
        Ok(())
    })
}

#[test]
#[ignore = "requires the pinned scikit-learn reference environment"]
fn shuffled_draws_then_sorted_ties_across_stumps() -> PyResult<()> {
    // Every training column ties. A query with a single positive entry
    // identifies which feature won, even when a later tree repeats a cut.
    let y = array![-1., -1., 1., 1.];
    let x = Matrix::from_shape_fn((4, 7), |(i, _)| y[i]);
    let q = Matrix::from_shape_fn((7, 7), |(i, j)| if i == j { 0.5 } else { -0.5 });
    let model = HistGradientBoostingRegressor::new()
        .with_max_iter(8)
        .with_min_samples_leaf(1)
        .with_max_leaf_nodes(Some(2))
        .with_learning_rate(0.5)
        .with_max_features(0.5)
        .with_random_state(42)
        .fit(&x, &y)
        .unwrap();
    Python::initialize();
    Python::attach(|py| {
        let kw = PyDict::new(py);
        kw.set_item("max_iter", 8)?;
        kw.set_item("min_samples_leaf", 1)?;
        kw.set_item("max_leaf_nodes", 2)?;
        kw.set_item("learning_rate", 0.5)?;
        kw.set_item("max_features", 0.5)?;
        kw.set_item("random_state", 42)?;
        let reference = py
            .import("sklearn.ensemble")?
            .getattr("HistGradientBoostingRegressor")?
            .call((), Some(&kw))?
            .call_method1("fit", (x.to_pyarray(py), y.to_pyarray(py)))?;
        let mut stages = reference
            .call_method1("staged_predict", (q.to_pyarray(py),))?
            .try_iter()?;
        for actual in model.staged_predict(q).unwrap() {
            let expected: Vec<f64> = stages.next().unwrap()?.extract()?;
            assert_eq!(actual.len(), expected.len());
            for (a, b) in actual.iter().zip(expected) {
                assert!((a - b).abs() < 1e-12, "{a} vs {b}");
            }
        }
        assert!(stages.next().is_none());
        Ok(())
    })
}

#[test]
#[ignore = "requires the pinned scikit-learn reference environment"]
fn a_light_left_child_consumes_a_draw_before_the_right_child() -> PyResult<()> {
    // Seed 42 draws {2,4,5,6}, {3,4,5,6}, {1,2,3,4}. Only the third set
    // can separate the two right-hand groups. The left child has two
    // rows but too little curvature to support two leaves of its own.
    let mut x = Matrix::zeros((6, 7));
    x.column_mut(2).assign(&array![0., 0., 1., 1., 1., 1.]);
    x.column_mut(1).assign(&array![0., 0., 0., 0., 1., 1.]);
    let y = array![0., 0., 1., 1., 3., 3.];
    let w = array![0.00075, 0.00075, 1., 1., 1., 1.];
    let actual = HistGradientBoostingRegressor::new()
        .with_max_iter(1)
        .with_max_leaf_nodes(Some(3))
        .with_min_samples_leaf(1)
        .with_learning_rate(1.)
        .with_max_features(0.5)
        .with_random_state(42)
        .fit_with_sample_weight(&x, &y, &w)
        .unwrap()
        .predict(&x)
        .unwrap();
    Python::initialize();
    Python::attach(|py| {
        let kw = PyDict::new(py);
        kw.set_item("max_iter", 1)?;
        kw.set_item("max_leaf_nodes", 3)?;
        kw.set_item("min_samples_leaf", 1)?;
        kw.set_item("learning_rate", 1.)?;
        kw.set_item("max_features", 0.5)?;
        kw.set_item("random_state", 42)?;
        let expected: Vec<f64> = py
            .import("sklearn.ensemble")?
            .getattr("HistGradientBoostingRegressor")?
            .call((), Some(&kw))?
            .call_method1(
                "fit",
                (x.to_pyarray(py), y.to_pyarray(py), w.to_pyarray(py)),
            )?
            .call_method1("predict", (x.to_pyarray(py),))?
            .extract()?;
        assert_eq!(expected.len(), y.len());
        for ((a, b), label) in actual.iter().zip(expected).zip(y) {
            assert!(
                (a - label).abs() < 1e-12 && (a - b).abs() < 1e-6,
                "{a} vs {b}"
            );
        }
        Ok(())
    })
}

#[test]
#[ignore = "requires the pinned scikit-learn reference environment"]
fn holdout_and_feature_streams_stay_separate_across_children_and_classes() -> PyResult<()> {
    let mut rng = StdRng::seed_from_u64(464);
    let mut input = |n| Matrix::from_shape_fn((n, 9), |_| rng.random_range(0..16) as f64);
    let x = input(1_024);
    let q = input(129);
    let w = Vector::from_shape_fn(x.nrows(), |_| rng.random_range(0.25..1.5));
    Python::initialize();
    Python::attach(|py| {
        let classifier = py
            .import("sklearn.ensemble")?
            .getattr("HistGradientBoostingClassifier")?;
        let kw = PyDict::new(py);
        kw.set_item("max_iter", 5)?;
        kw.set_item("max_leaf_nodes", 6)?;
        kw.set_item("min_samples_leaf", 11)?;
        kw.set_item("max_features", 0.23)?;
        kw.set_item("early_stopping", true)?;
        kw.set_item("validation_fraction", 0.25)?;
        kw.set_item("random_state", 77)?;
        let rule = HistGradientBoostingClassifier::new()
            .with_max_iter(5)
            .with_max_leaf_nodes(Some(6))
            .with_min_samples_leaf(11)
            .with_max_features(0.23)
            .with_early_stopping(true)
            .with_validation_fraction(Some(0.25))
            .with_random_state(77);
        for k in [2, 3] {
            let y = Labels::from_shape_fn(x.nrows(), |i| {
                (x[[i, 0]] + 2. * x[[i, 3]] + x[[i, 5]]) as usize * k / 61
            });
            let model = rule.fit_with_sample_weight(&x, &y, &w).unwrap();
            let reference = classifier.call((), Some(&kw))?.call_method1(
                "fit",
                (x.to_pyarray(py), y.to_pyarray(py), w.to_pyarray(py)),
            )?;
            let expected: Vec<usize> = reference
                .call_method1("predict", (q.to_pyarray(py),))?
                .extract()?;
            assert_eq!(model.predict(&q).unwrap().to_vec(), expected);
            let mut stages = reference
                .call_method1("staged_predict_proba", (q.to_pyarray(py),))?
                .try_iter()?;
            for (i, actual) in model.staged_predict_proba(q.clone()).unwrap().enumerate() {
                let prediction = stages.next().unwrap()?;
                let values: PyReadonlyArray2<'_, f64> = prediction.extract()?;
                let expected = values.as_array();
                assert_eq!(actual.dim(), expected.dim());
                for (a, b) in actual.iter().zip(expected) {
                    assert!((a - b).abs() < 1e-7, "{k} classes, stage {i}: {a} vs {b}");
                }
            }
            assert!(stages.next().is_none());
        }
        Ok(())
    })
}
