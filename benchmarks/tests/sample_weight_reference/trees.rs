//! Weights used to draw rows need valid probabilities. Weights passed
//! directly to a leaf must also give the loss nonnegative curvature.
use anyhow::{Error, Result};
use numpy::ToPyArray;
use pyo3::{exceptions::PyValueError, prelude::*, types::PyDict};
use sklearn_rust::{
    Vector, array,
    ensemble::{GradientBoostingRegressor, HistGradientBoostingRegressor, RandomForestRegressor},
    tree::{DecisionTreeClassifier, DecisionTreeRegressor},
};

#[test]
#[ignore = "requires the pinned scikit-learn reference environment"]
fn signed_leaf_mass_can_produce_a_negative_probability_and_extrapolate() -> Result<()> {
    let x = array![[0.], [0.], [1.]];
    let y = array![0., 0., 8.];
    let classes = array![0, 0, 1];
    let q = array![[0.25], [0.75]];
    let mixed = array![2., 1., -1.];
    let negative = array![-2., -1., -1.];
    let tree = DecisionTreeRegressor::new();
    let boost = GradientBoostingRegressor::new()
        .with_n_estimators(1)
        .with_learning_rate(1.);
    let hist = HistGradientBoostingRegressor::new()
        .with_max_iter(1)
        .with_learning_rate(1.)
        .with_min_samples_leaf(1)
        .with_early_stopping(false);
    let forest = RandomForestRegressor::new()
        .with_bootstrap(false)
        .with_n_estimators(3);
    for w in [&mixed, &negative] {
        assert!(
            DecisionTreeClassifier::new()
                .fit_with_sample_weight(&x, &classes, w)
                .is_err()
        );
        assert!(tree.fit_with_sample_weight(&x, &y, w).is_err());
        assert!(boost.fit_with_sample_weight(&x, &y, w).is_err());
        assert!(hist.fit_with_sample_weight(&x, &y, w).is_err());
        assert!(forest.fit_with_sample_weight(&x, &y, w).is_err());
    }
    Python::initialize();
    Python::attach(|py| -> Result<()> {
        let trees = py.import("sklearn.tree")?;
        let ensemble = py.import("sklearn.ensemble")?;
        let x = x.to_pyarray(py);
        let q = q.to_pyarray(py);
        let model = trees.getattr("DecisionTreeClassifier")?.call0()?;
        model.call_method1("fit", (&x, classes.to_pyarray(py), mixed.to_pyarray(py)))?;
        let p: Vec<f64> = model
            .call_method1("predict_proba", (&q,))?
            .call_method0("ravel")?
            .extract()?;
        assert_eq!(p, [1.5, -0.5, 1.5, -0.5]);
        for name in [
            "DecisionTreeRegressor",
            "RandomForestRegressor",
            "GradientBoostingRegressor",
            "HistGradientBoostingRegressor",
        ] {
            let kw = PyDict::new(py);
            kw.set_item("random_state", 42)?;
            if name.contains("Boosting") {
                kw.set_item("learning_rate", 1.)?;
                kw.set_item("min_samples_leaf", 1)?;
                if name.starts_with("Hist") {
                    kw.set_item("max_iter", 1)?;
                    kw.set_item("early_stopping", false)?;
                } else {
                    kw.set_item("n_estimators", 1)?;
                }
            } else if name.starts_with("Random") {
                kw.set_item("bootstrap", false)?;
                kw.set_item("n_estimators", 3)?;
            }
            let module = if name.starts_with("Decision") {
                &trees
            } else {
                &ensemble
            };
            for (w, expected) in [(&mixed, -4.), (&negative, 2.)] {
                let model = module.getattr(name)?.call((), Some(&kw))?;
                model.call_method1("fit", (&x, y.to_pyarray(py), w.to_pyarray(py)))?;
                let predicted: Vec<f64> = model.call_method1("predict", (&q,))?.extract()?;
                assert_eq!(predicted, [expected, expected], "{name}");
            }
        }
        Ok(())
    })
}

#[test]
#[ignore = "requires the pinned scikit-learn reference environment"]
fn reversing_bootstrap_weights_preserves_indices_in_the_pin_and_native_oob_counts() -> Result<()> {
    let x = array![[0.], [1.], [2.], [3.]];
    let y = array![2., 5., 17., 19.];
    let q = array![[0.1], [1.4], [2.6]];
    let w = array![0., 3., 1., 2.];
    let mixed = array![0., 3., -1., 2.];
    let cfg = RandomForestRegressor::new()
        .with_random_state(42)
        .with_n_estimators(23)
        .with_oob_score(true);
    let pos = cfg.fit_with_sample_weight(&x, &y, &w).map_err(Error::msg)?;
    let neg = cfg
        .fit_with_sample_weight(&x, &y, &(-&w))
        .map_err(Error::msg)?;
    assert_eq!(
        pos.predict(&q).map_err(Error::msg)?,
        neg.predict(&q).map_err(Error::msg)?
    );
    assert_eq!(
        pos.out_of_bag.as_ref().unwrap().counts,
        neg.out_of_bag.as_ref().unwrap().counts
    );
    assert!(cfg.fit_with_sample_weight(&x, &y, &mixed).is_err());
    Python::initialize();
    Python::attach(|py| -> Result<()> {
        let forest = py
            .import("sklearn.ensemble")?
            .getattr("RandomForestRegressor")?;
        let kw = PyDict::new(py);
        kw.set_item("n_estimators", 23)?;
        kw.set_item("random_state", 42)?;
        let fit = |weights: &Vector| -> PyResult<_> {
            let m = forest.call((), Some(&kw))?;
            m.call_method1(
                "fit",
                (x.to_pyarray(py), y.to_pyarray(py), weights.to_pyarray(py)),
            )?;
            let draws: Vec<Vec<usize>> = m.getattr("estimators_samples_")?.extract()?;
            let pred: Vec<f64> = m.call_method1("predict", (q.to_pyarray(py),))?.extract()?;
            Ok((draws, pred))
        };
        assert_eq!(fit(&w)?, fit(&(-&w))?);
        assert!(fit(&mixed).unwrap_err().is_instance_of::<PyValueError>(py));
        Ok(())
    })
}
