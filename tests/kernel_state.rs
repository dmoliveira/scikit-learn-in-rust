#![cfg(feature = "serde")]

mod checkpoint;
use checkpoint::{Test, reject};
use serde_json::{from_slice, from_value, json, to_value, to_vec};
use sklearn_rust::{
    Matrix, array,
    calibration::{CalibrationInput, CalibrationMap, CalibrationMethod},
    covariance::{CovarianceStats, EmpiricalCovariance, FittedCovariance, Shrinkage},
    csr::Features,
    decomposition::{KernelPCA, KernelProjection},
    discriminant_analysis::{
        Discriminant, LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis, Solver,
    },
    isotonic::{IsotonicModel, IsotonicRegression},
    kernel_approximation::{LandmarkMap, Nystroem},
    kernel_ridge::{Kernel, KernelFit, KernelRidge},
};

#[test]
fn singular_precision_does_not_turn_into_a_finite_density() -> Test {
    let x = array![[1., 10.], [2., 20.], [3., 30.]];
    let model = EmpiricalCovariance::new().fit(&x)?;
    let saved = to_value(&model)?;
    let restored: FittedCovariance = from_slice(&to_vec(&model)?)?;
    assert_eq!(restored.score(&x)?, f64::NEG_INFINITY);
    assert_eq!(restored.mahalanobis(&x)?, model.mahalanobis(&x)?);
    reject::<FittedCovariance>(
        &saved,
        &[
            ("/location", to_value(array![1.])?),
            ("/covariance/dim", json!([1, 4])),
            ("/precision/matrix/dim", json!([4, 1])),
            ("/precision/logdet", json!(f64::INFINITY.to_bits())),
            ("/precision/logdet", json!(f64::NAN.to_bits())),
            ("/shrinkage", json!(1.01)),
        ],
    );
    Ok(())
}

#[test]
fn unused_higher_moments_may_overflow_before_the_scatter() -> Test {
    let x = array![[-1e110, 0.], [1e110, 0.]];
    let mut live = CovarianceStats::from_batch(&x, false)?;
    let saved = to_value(&live)?;
    let mut restored: CovarianceStats = from_value(saved.clone())?;
    let tail = array![[0., 1.]];
    live.partial_fit(&tail)?;
    restored.partial_fit(&tail)?;
    let empirical = |stats: &CovarianceStats| stats.estimate(Shrinkage::Fixed(0.), false);
    assert_eq!(
        empirical(&live)?.covariance(),
        empirical(&restored)?.covariance()
    );
    assert!(restored.estimate(Shrinkage::LedoitWolf, false).is_err());
    reject::<CovarianceStats>(
        &saved,
        &[
            ("/count", json!(0)),
            ("/third", json!([0])),
            ("/scatter/data/0", json!(-1.)),
            ("/scatter/dim", json!([1, 4])),
            ("/fourth", json!((-1_f64).to_bits())),
        ],
    );
    let centered = CovarianceStats::from_batch(&x, true)?;
    reject::<CovarianceStats>(&to_value(&centered)?, &[("/mean/data/0", json!(1.))]);
    Ok(())
}

#[test]
fn a_zero_prior_sets_the_sign_of_binary_log_odds() -> Test {
    let x = array![[1., 3.], [2., 3.], [4., 3.], [5., 3.]];
    let y = array![4, 4, 9, 9];
    for (prior, odds) in [
        (array![0., 1.], f64::INFINITY),
        (array![1., 0.], f64::NEG_INFINITY),
    ] {
        let model = LinearDiscriminantAnalysis {
            solver: Solver::LeastSquares,
            priors: Some(prior),
            ..Default::default()
        }
        .fit(&x, &y)?;
        let saved = to_value(&model)?;
        let restored: Discriminant = from_value(saved.clone())?;
        assert_eq!(
            restored.decision_function(&x)?,
            Matrix::from_elem((4, 1), odds)
        );
        reject::<Discriminant>(
            &saved,
            &[
                ("/classes", json!([9, 4])),
                ("/priors/data", json!([0.5, 0.6])),
                ("/rule/Linear/intercept/0", json!((-odds).to_bits())),
                ("/rule/Linear/covariance", json!(null)),
                ("/rule/Linear/coef/1/dim", json!([2, 1])),
            ],
        );
    }
    Ok(())
}

#[test]
fn distinguish_absent_axes_from_an_empty_projection() -> Test {
    let x = array![[1., 2.], [1., 2.], [3., 4.], [3., 4.]];
    let y = array![4, 4, 9, 9];
    let lda = LinearDiscriminantAnalysis::new().fit(&x, &y)?;
    let saved = to_value(&lda)?;
    let restored: Discriminant = from_value(saved.clone())?;
    assert_eq!(restored.transform(&x)?.dim(), (4, 0));
    reject::<Discriminant>(
        &saved,
        &[
            ("/rule/Linear/n_components", json!(2)),
            ("/rule/Linear/scalings", json!(null)),
            ("/rule/Linear/scalings/dim", json!([3, 0])),
            ("/rule/Linear/xbar", json!(null)),
            (
                "/rule/Linear/explained_variance_ratio",
                to_value(array![1., 0.])?,
            ),
        ],
    );

    let qda = QuadraticDiscriminantAnalysis {
        reg_param: 0.25,
        store_covariance: true,
        ..Default::default()
    }
    .fit(&x, &y)?;
    let saved = to_value(&qda)?;
    let restored: Discriminant = from_value(saved.clone())?;
    assert_eq!(restored.predict(&x)?, y);
    reject::<Discriminant>(
        &saved,
        &[
            ("/rule/Quadratic/1/rotation/1/dim", json!([1, 4])),
            ("/rule/Quadratic/0/scaling/data/1", json!(0.)),
            ("/rule/Quadratic/0/covariance", json!(null)),
            ("/rule/Quadratic", json!([])),
        ],
    );
    Ok(())
}

#[test]
fn centered_kernel_coordinates_and_their_inverse_share_one_spectrum() -> Test {
    let x = array![[1., 2.], [2., 5.], [3., 1.], [7., 4.], [9., 1.]];
    let query = array![[-2., 0.], [4., 5.]];
    let fit = KernelPCA::new(3).with_inverse(0.4).fit(&x)?;
    let z = fit.transform(&query)?;
    assert!(z.column(2).iter().all(|&v| v == 0.));
    let state = to_value(&fit)?;
    assert!(state.get("coef").is_none());
    let copy: KernelProjection = from_value(state.clone())?;
    assert_eq!(copy.training_coordinates(), fit.training_coordinates());
    assert_eq!(copy.transform(&query)?, z);
    assert_eq!(copy.inverse_transform(&z)?, fit.inverse_transform(&z)?);
    reject::<KernelProjection>(
        &state,
        &[
            ("/eigenvalues/data/0", json!(-1.)),
            ("/eigenvalues/data/2", json!(1e8)),
            ("/eigenvectors/1/dim", json!([1, 15])),
            ("/offset", to_value(array![0., 0.])?),
            ("/offset/data/2", json!(1.)),
            ("/kernel", json!("Precomputed")),
            ("/basis/Dense/1/dim", json!([1, 10])),
            ("/inverse/1/dim", json!([1, 10])),
        ],
    );
    Ok(())
}

#[test]
fn kernel_width_is_still_checked_when_no_axes_survive() -> Test {
    let gram = Matrix::ones((4, 4));
    let fit = KernelPCA::default()
        .with_kernel(Kernel::Precomputed)
        .fit(&gram)?;
    let copy: KernelProjection = from_slice(&to_vec(&fit)?)?;
    assert_eq!(copy.transform(&Matrix::ones((2, 4)))?.dim(), (2, 0));
    assert!(copy.transform(&Matrix::ones((2, 3))).is_err());
    reject::<KernelProjection>(
        &to_value(fit)?,
        &[
            ("/basis/Precomputed", json!(0)),
            ("/kernel", json!("Linear")),
        ],
    );
    Ok(())
}

#[test]
fn landmark_order_refers_to_the_original_training_sample() -> Test {
    let x = array![[1., 2.], [0., 0.], [0., 1.], [4., 5.], [3., 1.]];
    let sparse = Features::from(&x).to_csr()?;
    let fit = Nystroem {
        kernel: Kernel::Chi2(0.4),
        components: 3,
        seed: 17,
    }
    .fit(&sparse)?;
    let state = to_value(&fit)?;
    let copy: LandmarkMap = from_value(state.clone())?;
    assert_eq!(copy.component_indices, fit.component_indices);
    assert!(copy.component_indices.iter().any(|&i| i >= 3));
    assert!(matches!(copy.components(), Features::Sparse(_)));
    assert_eq!(copy.transform(&x)?, fit.transform(&x)?);
    reject::<LandmarkMap>(
        &state,
        &[
            ("/component_indices", json!([0, 1, 5])),
            ("/component_indices", json!([0, 1, 1])),
            ("/component_indices", json!([1, 2])),
            ("/n_samples", json!(usize::MAX)),
            ("/basis/Sparse/3/0", json!(-1.)),
            ("/kernel", json!("Precomputed")),
            ("/normalization/1/dim", json!([1, 9])),
        ],
    );
    Ok(())
}

#[test]
fn sparse_rows_are_checked_before_the_first_kernel_evaluation() -> Test {
    let x = array![[1., 2.], [0., 0.], [0., 1.]];
    let y = array![1., 2., 4.];
    let sparse = Features::from(&x).to_csr()?;
    let fit = KernelRidge::new(0.5)
        .with_kernel(Kernel::Chi2(0.2))
        .fit(&sparse, &y)?;
    let saved = to_value(&fit)?;
    let restored: KernelFit = from_value(saved.clone())?;
    assert_eq!(restored.predict(&x)?, fit.predict(&x)?);
    reject::<KernelFit>(
        &saved,
        &[
            ("/basis/Sparse/0/0", json!(usize::MAX)),
            ("/basis/Sparse/1/2", json!(1)),
            ("/basis/Sparse/2/1", json!(0)),
            ("/basis/Sparse/2/1", json!(2)),
            ("/basis/Sparse/3/2", json!(-1.)),
            ("/kernel/Chi2", json!(-0.5)),
            ("/kernel", json!("Precomputed")),
            ("/dual_coef/1/dim", json!([1, 3])),
        ],
    );

    let gram = x.dot(&x.t());
    let fit = KernelRidge::new(0.5)
        .with_kernel(Kernel::Precomputed)
        .fit(&gram, &y)?;
    let saved = to_value(&fit)?;
    assert_eq!(saved["basis"], json!({"Precomputed": 3}));
    reject::<KernelFit>(
        &saved,
        &[
            ("/kernel", json!("Linear")),
            ("/basis/Precomputed", json!(2)),
        ],
    );
    Ok(())
}

#[test]
fn interpolation_requires_ordered_knots_and_monotone_heights() -> Test {
    let fit =
        IsotonicRegression::default().fit(&array![0., 1., 2., 3.], &array![1., 4., 0., 3.])?;
    let saved = to_value(&fit)?;
    let restored: IsotonicModel = from_value(saved.clone())?;
    assert_eq!(
        restored.predict(&array![0.5, 1.5, 2.5])?,
        array![1.5, 2., 2.5]
    );
    reject::<IsotonicModel>(
        &saved,
        &[
            ("/x/data/1", json!(0.)),
            ("/y/data/2", json!(1.)),
            ("/x", to_value(array![0.])?),
            ("/increasing", json!(false)),
            ("/bounds", json!("Ignore")),
        ],
    );
    Ok(())
}

#[test]
fn binary_calibration_reloads_one_clipped_probability_curve() -> Test {
    let fit = CalibrationMap::fit(
        CalibrationMethod::Isotonic,
        CalibrationInput::Probabilities,
        array![[0.25], [0.75]],
        &array![4, 9],
        &[4, 9],
    )?;
    let saved = to_value(&fit)?;
    let restored: CalibrationMap = from_value(saved.clone())?;
    assert_eq!(
        restored.predict_proba(array![[1., 0.], [0.5, 0.5], [0., 1.]])?,
        array![[1., 0.], [0.5, 0.5], [0., 1.]]
    );
    // Some valid general-purpose isotonic models cannot calibrate probabilities.
    let mut decreasing = saved["curves"][0]["Isotonic"].clone();
    decreasing["increasing"] = json!(false);
    decreasing["y"]["data"] = json!([1., 0.]);
    from_value::<IsotonicModel>(decreasing.clone())?;
    reject::<CalibrationMap>(
        &saved,
        &[
            ("/classes", json!(1)),
            ("/classes", json!(3)),
            ("/curves", json!([])),
            ("/method", json!("Sigmoid")),
            ("/curves/0/Isotonic", decreasing),
            ("/curves/0/Isotonic/bounds", json!("Nan")),
            ("/curves/0/Isotonic/x/data/0", json!(-0.25)),
            ("/curves/0/Isotonic/y/data/1", json!(1.25)),
        ],
    );
    Ok(())
}

#[test]
fn sigmoid_calibration_preserves_margin_units_and_class_count() -> Test {
    let scores = array![[-60., 2., 3.], [90., 0., 1.], [-30., -1., 2.]];
    let fit = CalibrationMap::fit(
        CalibrationMethod::Sigmoid,
        CalibrationInput::DecisionScores,
        scores.clone(),
        &array![8, 4, 9],
        &[4, 8, 9],
    )?;
    let restored: CalibrationMap = from_slice(&to_vec(&fit)?)?;
    assert_eq!(
        restored.predict_proba(scores.clone())?,
        fit.predict_proba(scores)?
    );
    reject::<CalibrationMap>(
        &to_value(&fit)?,
        &[
            ("/classes", json!(2)),
            ("/classes", json!(4)),
            ("/method", json!("Isotonic")),
            ("/curves/0/Sigmoid/scale", json!(0.)),
            ("/curves/2/Sigmoid/scale", json!(-1.)),
        ],
    );
    Ok(())
}
