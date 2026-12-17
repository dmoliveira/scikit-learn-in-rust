#![cfg(feature = "serde")]

use serde_json::{from_slice, from_value, json, to_value, to_vec};
use sklearn_rust::{
    Result, array,
    neural_network::{
        MLPClassifier, MLPRegressor, MlpClassifierFit, MlpOptions, MlpRegressorFit, MlpSchedule,
        MlpSolver, MlpTraining,
    },
};

const ADAM: MlpSolver = MlpSolver::Adam {
    beta_1: 0.8,
    beta_2: 0.96,
    epsilon: 1e-7,
};

#[test]
fn refit_compares_with_the_entire_validation_history_after_reload() -> Result<()> {
    let x = array![[0.], [0.], [0.], [0.]];
    let y = array![0., 0., 0., 0.];
    let regressor = MLPRegressor {
        options: MlpOptions {
            hidden_layer_sizes: vec![],
            learning_rate: 0.5,
            alpha: 0.,
            max_iter: 2,
            shuffle: false,
            seed: 42,
            tol: None, // Selection still applies without a patience counter.
            ..Default::default()
        },
    };
    let training = MlpTraining {
        validation_fraction: Some(0.5),
        ..Default::default()
    };
    let mut model = regressor.fit_with_training(&x, &y, None, training)?;
    assert_eq!(model.validation_scores(), &[0., 0.]);
    let bias = model.predict(&x)?[0];
    let mut continued = model.clone();
    continued.warm_start(&x, &y)?;
    // Native continuation still takes the first best of its fresh split.
    assert_eq!(continued.predict(&x)?[0], bias / 2.);

    // Seed 42 holds out rows 1 and 3. Both calls train on [4, 4].
    // The second call beats the last score, but not the original zero.
    for (i, center) in [0., 2.].into_iter().enumerate() {
        let mut saved: MlpRegressorFit = from_slice(&to_vec(&model).unwrap()).unwrap();
        let batch = array![4., center - 1., 4., center + 1.];
        saved.refit(&x, &batch, None, &regressor.options, training)?;
        let scores = saved.validation_scores();
        let n = scores.len();
        assert!(scores[n - 2] > scores[n - 1] && scores[n - 2] < 0.);
        assert_eq!(scores[n - 2] > scores[n - 3], i == 1);
        // Each step halves the distance to 4. No record means both steps survive.
        let expected = 4. - (4. - bias) / 4_f64.powi(i as i32 + 1);
        assert!((saved.predict(&x)?[0] - expected).abs() < 1e-14);
        model = saved;
    }
    Ok(())
}

#[test]
fn checkpoint_continues_the_permutation_and_minibatch_clock() -> Result<()> {
    let x = array![[-2., 3.], [0., -1.], [1., 2.], [4., 1.], [2., 0.]];
    let y = array![90, 7, 41, 90, 41];
    for solver in [
        ADAM,
        MlpSolver::Sgd {
            momentum: 0.6,
            nesterov: true,
            schedule: MlpSchedule::InverseScaling(0.25),
        },
    ] {
        let mut classifier = MLPClassifier {
            options: MlpOptions {
                hidden_layer_sizes: vec![4, 3],
                batch_size: 2,
                max_iter: 3,
                tol: None,
                seed: 42,
                ..Default::default()
            },
        };
        let training = MlpTraining {
            solver,
            ..Default::default()
        };
        let first = classifier.fit_with_training(&x, &y, None, training)?;
        let mut saved: MlpClassifierFit = from_slice(&to_vec(&first).unwrap()).unwrap();
        saved.warm_start(&x, &y)?;
        classifier.options.max_iter *= 2;
        let whole = classifier.fit_with_training(&x, &y, None, training)?;
        assert_eq!(saved.classes(), &[7, 41, 90]);
        assert_eq!(saved.samples_seen(), 30);
        assert_eq!(saved.loss_curve(), whole.loss_curve());
        assert_eq!(saved.predict_proba(&x)?, whole.predict_proba(&x)?);
        let mut actual = to_value(&saved).unwrap();
        actual["network"]["options"]["max_iter"] = json!(6);
        assert_eq!(actual, to_value(&whole).unwrap());
    }
    Ok(())
}

#[test]
fn a_plateau_crosses_the_restart_and_reduces_the_rate() -> Result<()> {
    let x = array![[0.], [0.], [0.]];
    let y = array![2., 2., 2.];
    let mut regressor = MLPRegressor {
        options: MlpOptions {
            hidden_layer_sizes: vec![],
            learning_rate: 1.,
            max_iter: 2,
            tol: Some(100.),
            n_iter_no_change: 1,
            shuffle: false,
            ..Default::default()
        },
    };
    let training = MlpTraining {
        solver: MlpSolver::Sgd {
            momentum: 0.,
            nesterov: false,
            schedule: MlpSchedule::Adaptive,
        },
        ..Default::default()
    };
    let model = regressor.fit_with_training(&x, &y, None, training)?;
    let mut saved: MlpRegressorFit = from_value(to_value(model).unwrap()).unwrap();
    saved.warm_start(&x, &y)?;
    regressor.options.max_iter = 4;
    let whole = regressor.fit_with_training(&x, &y, None, training)?;
    assert_eq!(saved.loss_curve(), whole.loss_curve());
    let mut reloaded: MlpRegressorFit = from_value(to_value(saved).unwrap()).unwrap();
    // Only the bias changes: 2 + (4 - 2) / 5. Resetting the rate would give 4.
    reloaded.partial_fit(&x, &array![4., 4., 4.], None, &regressor.options)?;
    assert_eq!(reloaded.predict(&x)?, array![2.4, 2.4, 2.4]);
    Ok(())
}

#[test]
fn restore_checks_outputs_layer_shapes_permutations_and_optimizer_slots() -> Result<()> {
    let x = array![[-1.], [0.], [1.]];
    let training = MlpTraining {
        solver: ADAM,
        binary_logit: true,
        ..Default::default()
    };
    let classifier = MLPClassifier {
        options: MlpOptions {
            hidden_layer_sizes: vec![2],
            max_iter: 1,
            ..Default::default()
        },
    };
    let model = classifier.fit_with_training(&x, &array![7, 41, 7], None, training)?;
    let state = to_value(model).unwrap();
    let _: MlpClassifierFit = from_value(state.clone()).unwrap();
    assert!(from_value::<MlpRegressorFit>(state.clone()).is_err());
    for (path, replacement) in [
        ("/classes", json!([7, 7])),
        ("/classes", json!([41, 7])),
        ("/classes", json!([7, 41, 99])),
        ("/network/training/binary_logit", json!(false)),
        ("/network/layers", json!([])),
        ("/network/layers/1/weights/dim", json!([1, 2])),
        ("/network/options/hidden_layer_sizes", json!([4])),
        ("/network/options/batch_size", json!(0)),
        ("/network/order", json!([0, 1, 1])),
        ("/network/order", json!([1, 2, 3])),
        ("/network/order", json!([1, 0])),
        ("/network/rng/1", json!(625)),
        ("/network/patience/stale", json!(1)),
        ("/network/patience/tol", json!(0.)),
        ("/network/loss_curve", json!([])),
        ("/network/validation_scores", json!([0.8])),
        ("/network/samples", json!(2)),
        ("/network/optimizer/steps", json!(2)),
        ("/network/optimizer/steps", json!(4)),
        ("/network/optimizer/solver/Adam/beta_1", json!(0.5)),
        ("/network/optimizer/first", json!([])),
        ("/network/optimizer/second/0/weights/dim", json!([2, 1])),
        ("/network/optimizer/second/1/biases/data/0", json!(-0.5)),
    ] {
        let mut bad = state.clone();
        *bad.pointer_mut(path).unwrap() = replacement;
        assert!(from_value::<MlpClassifierFit>(bad).is_err(), "{path}");
    }
    Ok(())
}

#[test]
fn switching_from_validation_to_a_stream_keeps_the_right_monitor() -> Result<()> {
    let x = array![[1.], [0.], [3.], [4.], [2.], [5.]];
    let y = array![1., -2., 0., 1., -4., 0.];
    let mut regressor = MLPRegressor {
        options: MlpOptions {
            hidden_layer_sizes: vec![3],
            batch_size: 2,
            max_iter: 2,
            ..Default::default()
        },
    };
    let training = MlpTraining {
        solver: ADAM,
        validation_fraction: Some(0.3),
        ..Default::default()
    };
    let mut model = regressor.fit_with_training(&x, &y, None, training)?;
    let mut saved: MlpRegressorFit = from_value(to_value(&model).unwrap()).unwrap();
    model.warm_start(&x, &y)?;
    saved.warm_start(&x, &y)?;
    assert_eq!(to_value(&model).unwrap(), to_value(&saved).unwrap());

    regressor.options.shuffle = false;
    regressor.options.tol = Some(0.);
    model.partial_fit(&x, &y, None, &regressor.options)?;
    let mut saved: MlpRegressorFit = from_value(to_value(&model).unwrap()).unwrap();
    assert_eq!(saved.validation_scores().len(), 4);
    assert_eq!(saved.loss_curve().len(), 5);
    // Exactly one epoch has monitored training loss. Validation losses
    // cannot be used to explain a stale training epoch.
    let mut bad = to_value(&saved).unwrap();
    bad["network"]["patience"]["stale"] = json!(1);
    assert!(from_value::<MlpRegressorFit>(bad).is_err());
    model.partial_fit(&x, &y, None, &regressor.options)?;
    saved.partial_fit(&x, &y, None, &regressor.options)?;
    assert_eq!(to_value(model).unwrap(), to_value(saved).unwrap());
    Ok(())
}

#[test]
fn last_permutation_bounds_both_ends_of_the_optimizer_clock() -> Result<()> {
    let x = array![[0.], [1.], [2.], [3.], [4.]];
    let y = array![0, 1, 1, 0, 1];
    let mut options = MlpOptions {
        hidden_layer_sizes: vec![],
        batch_size: 1,
        max_iter: 1,
        shuffle: true,
        ..Default::default()
    };
    let training = MlpTraining {
        solver: ADAM,
        ..Default::default()
    };
    let model = MLPClassifier {
        options: options.clone(),
    }
    .fit_with_training(&array![[0.], [1.], [2.]], &array![0, 1, 0], None, training)?;
    options.batch_size = 2;
    for refit in [true, false] {
        let mut fit = model.clone();
        if refit {
            fit.refit(&x, &y, None, &options, training)?;
        } else {
            fit.partial_fit(&x, &y, None, &options)?;
        }
        let mut state = to_value(&fit).unwrap();
        // The most recent five rows require three updates, even for a
        // fresh optimizer. The original three rows can add at most three.
        assert_eq!(fit.samples_seen(), 8);
        assert_eq!(
            state["network"]["optimizer"]["steps"],
            if refit { 3 } else { 6 }
        );
        let _: MlpClassifierFit = from_value(state.clone()).unwrap();
        for impossible in [2, 7] {
            state["network"]["optimizer"]["steps"] = json!(impossible);
            assert!(from_value::<MlpClassifierFit>(state.clone()).is_err());
        }
    }
    Ok(())
}

#[test]
fn stale_tail_must_follow_the_last_possible_improvement() -> Result<()> {
    let fit = MLPRegressor {
        options: MlpOptions {
            hidden_layer_sizes: vec![],
            alpha: 0.,
            learning_rate: 1.,
            max_iter: 3,
            tol: Some(0.),
            ..Default::default()
        },
    }
    .fit(&array![[0.], [0.]], &array![2., 2.])?;
    let mut state = to_value(fit).unwrap();
    assert_eq!(state["network"]["loss_curve"][2], 0.);
    // At tolerance zero an exact tie resets patience.
    state["network"]["patience"]["stale"] = json!(1);
    assert!(from_value::<MlpRegressorFit>(state.clone()).is_err());
    // Even with positive tolerance, the observation just before the
    // stale tail may not beat the claimed best.
    state["network"]["loss_curve"] = json!([2., 0., 3.]);
    state["network"]["patience"]["best"] = json!(2.);
    state["network"]["patience"]["tol"] = json!(1.);
    state["network"]["options"]["tol"] = json!(1.);
    assert!(from_value::<MlpRegressorFit>(state).is_err());
    Ok(())
}
