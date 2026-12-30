use sklearn_rust::{
    Array2, Matrix, Result, Vector, array,
    csr::Features,
    neural_network::{Activation, MLPClassifier, MLPRegressor, MlpOptions, MlpTraining},
};

fn one_step() -> MlpOptions {
    MlpOptions {
        hidden_layer_sizes: vec![],
        alpha: 0.,
        max_iter: 1,
        learning_rate: 0.1,
        shuffle: false,
        seed: 5,
        ..Default::default()
    }
}

#[test]
fn two_affine_outputs_have_distinct_losses_and_independent_gradients() -> Result<()> {
    let x = array![[0., 0.], [0., 1.], [1., 0.], [1., 1.]];
    let labels = x.mapv(|v| v as usize);
    let weights = array![1., 2., 3., 5.];
    let w = weights.sum();
    // NumPy RandomState(5).uniform(-sqrt(1.5), sqrt(1.5), size=6).
    let initial = array![
        [-0.680974875839361, 0.9081049812998361],
        [-0.7183884207508615, 1.025383125211092]
    ];
    let offsets = array![-0.028386674178116772, 0.27371544599900033];
    let classes = MLPClassifier {
        options: one_step(),
    }
    .fit_multilabel_with_training(&x, &labels, Some(&weights), MlpTraining::default())?;
    let numbers = MLPRegressor {
        options: one_step(),
    }
    .fit_multiple_with_training(&x, &x, Some(&weights), MlpTraining::default())?;
    assert_eq!(classes.n_outputs(), 2);
    assert_eq!(numbers.n_outputs(), 2);
    let mut cross_entropy = 0.;
    let mut half_mse = 0.;
    for j in 0..2 {
        let mut class_gradient = [0.; 3];
        let mut response_gradient = [0.; 3];
        for i in 0..4 {
            let z: f64 = offsets[j] + x[[i, 0]] * initial[[0, j]] + x[[i, 1]] * initial[[1, j]];
            let p = 1. / (1. + (-z).exp());
            let t = x[[i, j]];
            cross_entropy -= weights[i] * (t * p.ln() + (1. - t) * (1. - p).ln());
            half_mse += weights[i] * (z - t).powi(2) / 4.;
            for (k, v) in [x[[i, 0]], x[[i, 1]], 1.].into_iter().enumerate() {
                class_gradient[k] += weights[i] * (p - t) * v;
                response_gradient[k] += weights[i] * (z - t) * v;
            }
        }
        for (layer, gradient) in [
            (&classes.layers()[0], class_gradient),
            (&numbers.layers()[0], response_gradient),
        ] {
            for i in 0..2 {
                let expected = initial[[i, j]] - 0.1 * gradient[i] / w;
                assert!((layer.weights[[i, j]] - expected).abs() < 1e-14);
            }
            let expected = offsets[j] - 0.1 * gradient[2] / w;
            assert!((layer.biases[j] - expected).abs() < 1e-14);
        }
    }
    assert!((classes.loss_curve()[0] - cross_entropy / w).abs() < 1e-14);
    assert!((numbers.loss_curve()[0] - half_mse / w).abs() < 1e-14);
    let p = classes.predict_proba(&x)?;
    assert!(p.row(3).sum() > 1.);
    assert_eq!(classes.predict(&x)?, p.mapv(|v| usize::from(v > 0.5)));
    Ok(())
}

#[test]
fn shared_hidden_layers_and_shuffle_survive_continuation() -> Result<()> {
    let x = Matrix::from_shape_fn(
        (69, 4),
        |(i, j)| if i % 4 == j { i as f64 / 70. } else { 0. },
    );
    let csr = Features::from(&x).to_csr()?;
    let y = Array2::from_shape_fn((69, 3), |(i, j)| usize::from(i % (j + 2) == 0));
    let t = y.mapv(|v| v as f64 * 3. - 1.);
    let options = MlpOptions {
        max_iter: 3,
        hidden_layer_sizes: vec![6, 5],
        batch_size: 8,
        seed: 41,
        activation: Activation::Tanh,
        tol: None,
        ..Default::default()
    };
    let whole = MlpOptions {
        max_iter: 6,
        ..options.clone()
    };
    let mut a = MLPClassifier {
        options: options.clone(),
    }
    .fit_multilabel(&csr, &y)?;
    let mut b = MLPRegressor { options }.fit_multiple(&csr, &t)?;
    a.warm_start(&csr, &y)?;
    b.warm_start(&csr, &t)?;
    let classifier = MLPClassifier {
        options: whole.clone(),
    }
    .fit_multilabel(&csr, &y)?;
    let regressor = MLPRegressor { options: whole }.fit_multiple(&csr, &t)?;
    assert_eq!(a.layers().len(), 3);
    assert_eq!(a.layers()[2].weights.dim(), (5, 3));
    assert_eq!(a.loss_curve(), classifier.loss_curve());
    assert_eq!(b.loss_curve(), regressor.loss_curve());
    assert_eq!(a.predict_proba(&x)?, classifier.predict_proba(&x)?);
    assert_eq!(b.predict(&x)?, regressor.predict(&x)?);
    assert_eq!(a.samples_seen(), 69 * 6);
    assert_eq!(b.samples_seen(), 69 * 6);
    Ok(())
}

#[test]
fn validation_uses_whole_indicator_rows_and_uniform_average_r2() -> Result<()> {
    let x = Matrix::zeros((20, 1));
    let options = MlpOptions {
        learning_rate: 1.,
        ..one_step()
    };
    let training = MlpTraining {
        validation_fraction: Some(0.25),
        ..Default::default()
    };
    let w = Vector::from_shape_fn(20, |i| 1. + (i % 5) as f64);
    let y = Array2::from_shape_fn((20, 3), |(i, j)| usize::from((i + j) % 3 == 0));
    let t = Matrix::from_shape_fn((20, 3), |(i, j)| (i + j) as f64);
    let c = MLPClassifier {
        options: options.clone(),
    }
    .fit_multilabel_with_training(&x, &y, Some(&w), training)?;
    let r = MLPRegressor { options }.fit_multiple_with_training(&x, &t, Some(&w), training)?;
    // The first six draws initialize the weights and biases. Then
    // RandomState(5).permutation(20) starts with the held-out row IDs.
    let held = [11, 3, 9, 8, 18];
    let mass: f64 = held.iter().map(|&i| w[i]).sum();
    let predictions = c.predict(&x)?;
    let correct: f64 = held
        .iter()
        .filter(|&&i| predictions.row(i) == y.row(i))
        .map(|&i| w[i])
        .sum();
    assert_eq!(c.validation_scores(), &[correct / mass]);
    let predictions = r.predict(&x)?;
    let mut score = 0.;
    for j in 0..3 {
        let mean = held.iter().map(|&i| w[i] * t[[i, j]]).sum::<f64>() / mass;
        let scatter = held
            .iter()
            .map(|&i| w[i] * (t[[i, j]] - mean).powi(2))
            .sum::<f64>();
        let error = held
            .iter()
            .map(|&i| w[i] * (t[[i, j]] - predictions[[i, j]]).powi(2))
            .sum::<f64>();
        score += 1. - error / scatter;
    }
    assert!((score / 3. - r.validation_scores()[0]).abs() < 1e-13);
    Ok(())
}

#[test]
fn invalid_targets_do_not_advance_a_fitted_network() -> Result<()> {
    let x = Matrix::zeros((3, 1));
    let y = array![[1, 0], [0, 0], [0, 1]];
    let t = y.mapv(|v| v as f64);
    let cfg = MLPClassifier {
        options: one_step(),
    };
    let reg = MLPRegressor {
        options: one_step(),
    };
    let mut a = cfg.fit_multilabel(&x, &y)?;
    let mut b = reg.fit_multiple(&x, &t)?;
    let saved = (a.predict_proba(&x)?, b.predict(&x)?);
    assert!(cfg.fit_multilabel(&x, &Array2::zeros((3, 1))).is_err());
    assert!(reg.fit_multiple(&x, &Matrix::zeros((3, 0))).is_err());
    for shape in [(0, 2), (2, 2), (3, 3), (3, 1)] {
        assert!(
            a.partial_fit(&x, &Array2::zeros(shape), None, &one_step())
                .is_err()
        );
        assert!(b.warm_start(&x, &Matrix::zeros(shape)).is_err());
    }
    assert!(a.warm_start(&x, &array![[1, 0], [2, 1], [1, 1]]).is_err());
    assert!(
        b.partial_fit(&x, &(t * f64::INFINITY), None, &one_step())
            .is_err()
    );
    assert_eq!(a.samples_seen(), 3);
    assert_eq!(b.samples_seen(), 3);
    assert_eq!((a.predict_proba(&x)?, b.predict(&x)?), saved);
    Ok(())
}

#[cfg(feature = "serde")]
mod checkpoint;

#[cfg(feature = "serde")]
#[test]
fn optimizer_and_output_kind_round_trip_with_the_matrix_width() -> checkpoint::Test {
    use checkpoint::reject;
    use serde_json::{from_value, json, to_value};
    use sklearn_rust::neural_network::{MlpMultiRegressorFit, MlpMultilabelFit, MlpSolver};
    let x = array![[1.], [2.], [3.], [4.]];
    let y = array![[1, 0], [0, 0], [1, 1], [0, 1]];
    let t = y.mapv(|v| v as f64);
    let training = MlpTraining {
        solver: MlpSolver::Adam {
            beta_1: 0.9,
            beta_2: 0.99,
            epsilon: 1e-7,
        },
        ..Default::default()
    };
    let mut a = MLPClassifier {
        options: one_step(),
    }
    .fit_multilabel_with_training(&x, &y, None, training)?;
    let mut b = MLPRegressor {
        options: one_step(),
    }
    .fit_multiple_with_training(&x, &t, None, training)?;
    let classifier = to_value(&a)?;
    let regression = to_value(&b)?;
    let mut c: MlpMultilabelFit = from_value(classifier.clone())?;
    let mut r: MlpMultiRegressorFit = from_value(regression.clone())?;
    for model in [&mut a, &mut c] {
        model.partial_fit(&x, &y, None, &one_step())?;
    }
    for model in [&mut b, &mut r] {
        model.partial_fit(&x, &t, None, &one_step())?;
    }
    assert_eq!(a.predict_proba(&x)?, c.predict_proba(&x)?);
    assert_eq!(b.predict(&x)?, r.predict(&x)?);
    reject::<MlpMultilabelFit>(&classifier, &[("/labels", json!(1)), ("/labels", json!(3))]);
    reject::<MlpMultiRegressorFit>(
        &regression,
        &[("/outputs", json!(0)), ("/outputs", json!(3))],
    );
    assert!(from_value::<MlpMultilabelFit>(regression).is_err());
    assert!(from_value::<MlpMultiRegressorFit>(classifier).is_err());
    Ok(())
}
