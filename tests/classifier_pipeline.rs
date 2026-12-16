use sklearn_rust::{
    Labels, Matrix, Result, array,
    ensemble::{VotingClassifier, classifier_trainer, probability_trainer},
    linear_model::{LogisticRegression, RidgeClassifier},
    multiclass::{Classifier, ClassifierModel, OneVsRestClassifier},
    multioutput::MultiOutputClassifier,
    neighbors::{FittedKNeighborsClassifier, KNeighborsClassifier},
    pipeline::{ClassifierStep, FitEstimator, Pipeline, Predict, Standardize, WithResponses},
    preprocessing::StandardScaler,
    tree::DecisionTreeClassifier,
};
use std::{cell::Cell, rc::Rc};

fn data() -> (Matrix, Labels, Matrix) {
    (
        array![
            [-3., 10.],
            [-2., 14.],
            [-1., 20.],
            [1., 30.],
            [2., 40.],
            [3., 50.]
        ],
        array![7, 7, 7, 42, 42, 42],
        array![[-4., 6.], [4., 55.], [0.5, 25.]],
    )
}

fn check_native<C, M>(config: C) -> Result<()>
where
    C: Classifier + FitEstimator<Matrix, Labels, Fitted = M>,
    M: Predict<Matrix, Output = Labels>,
{
    let (x, y, query) = data();
    let scaler = StandardScaler::fit(&x)?;
    let explicit = Classifier::fit(&config, &scaler.transform(&x)?, &y)?;
    let expected = ClassifierModel::predict(&explicit, &scaler.transform(&query)?)?;
    let pipeline = Pipeline::new(Standardize, config).fit(&x, &y)?;
    assert_eq!(pipeline.predict(&query)?, expected);
    assert!(pipeline.predict(&Matrix::zeros((2, 3))).is_err());
    Ok(())
}

#[test]
fn native_classifiers_end_dense_pipelines() -> Result<()> {
    check_native(LogisticRegression::new())?;
    check_native(RidgeClassifier::default())?;
    check_native(KNeighborsClassifier::new().with_n_neighbors(1))?;
    check_native(DecisionTreeClassifier::new())?;
    Ok(())
}

// This model intentionally implements labels only and is not Send or Sync.
struct HardOnly {
    model: FittedKNeighborsClassifier,
    fits: Rc<Cell<usize>>,
}
impl ClassifierModel for HardOnly {
    fn predict(&self, x: &Matrix) -> Result<Labels> {
        assert!(self.fits.get() > 0);
        self.model.predict(x)
    }
}

fn assert_labels_only<M: ClassifierModel>(model: &M, query: &Matrix) {
    assert!(!M::HAS_DECISION_FUNCTION);
    assert!(model.decision_function(query).is_err());
    assert!(model.predict_proba(query).is_err());
}

#[test]
fn hard_prediction_closure_pipeline_nests_in_multioutput_without_thread_bounds() -> Result<()> {
    let (x, y, query) = data();
    let targets = sklearn_rust::Array2::from_shape_fn((x.nrows(), 2), |(i, j)| {
        if j == 0 {
            y[i]
        } else if y[i] == 7 {
            99
        } else {
            3
        }
    });
    let fits = Rc::new(Cell::new(0));
    let fit_count = Rc::clone(&fits);
    let train = move |x: &Matrix, y: &Labels| {
        fit_count.set(fit_count.get() + 1);
        Ok(HardOnly {
            model: KNeighborsClassifier::new().with_n_neighbors(1).fit(x, y)?,
            fits: Rc::clone(&fit_count),
        })
    };
    let pipeline = Pipeline::new(Standardize, ClassifierStep::new(train));
    let model = MultiOutputClassifier::new(pipeline).fit(&x, &targets)?;
    assert_eq!(fits.get(), 2);
    let scaler = StandardScaler::fit(&x)?;
    let train = scaler.transform(&x)?;
    let held_out = scaler.transform(&query)?;
    let actual = model.predict(&query)?;
    for j in 0..2 {
        let explicit = KNeighborsClassifier::new()
            .with_n_neighbors(1)
            .fit(&train, &targets.column(j).to_owned())?;
        assert_eq!(actual.column(j), explicit.predict(&held_out)?);
        assert_labels_only(&model.estimators()[j], &query);
    }
    assert!(model.predict_proba(&query).is_err());
    assert!(model.predict(&Matrix::zeros((2, 3))).is_err());
    Ok(())
}

#[test]
fn probabilistic_final_step_does_not_implicitly_advertise_pipeline_probabilities() -> Result<()> {
    let (x, y, query) = data();
    let pipeline = Pipeline::new(Standardize, LogisticRegression::new()).fit(&x, &y)?;
    assert!(
        pipeline
            .estimator
            .predict_proba(&pipeline.transformer.transform(&query)?)
            .is_ok()
    );
    assert_labels_only(&pipeline, &query);
    Ok(())
}

#[test]
fn one_vs_rest_uses_training_units_and_signed_margins_only_when_requested() -> Result<()> {
    let x = array![[8.], [12.]];
    let y = array![7, 42];
    let query = array![[9.], [10.], [11.], [22.]];
    let ridge = || Pipeline::new(Standardize, RidgeClassifier::default());
    let labels = OneVsRestClassifier::new(ridge()).fit(&x, &y)?;
    assert!(labels.predict(&query).is_err());

    let model = OneVsRestClassifier::new(WithResponses(ridge())).fit(&x, &y)?;
    // The two training features become -1 and +1, as do the binary targets.
    // With alpha=1 the slope is 2/(2+1); allow rounding in the linear solve.
    let margins = model.decision_function(&query)?;
    assert_eq!(margins.dim(), (4, 1));
    for (&score, expected) in margins.iter().zip([-1. / 3., 0., 1. / 3., 4.]) {
        assert!((score - expected).abs() < 1e-12);
    }
    assert_eq!(model.predict(&query)?, array![7, 7, 42, 42]);
    assert!(model.predict_proba(&query).is_err());
    assert!(model.decision_function(&Matrix::zeros((1, 2))).is_err());
    Ok(())
}

#[test]
fn probability_only_closure_keeps_the_positive_column_for_each_class() -> Result<()> {
    let (x, _, query) = data();
    let y = array![42, 42, 7, 7, 91, 91];
    let fits = Cell::new(0);
    let train = |x: &Matrix, y: &Labels| {
        fits.set(fits.get() + 1);
        KNeighborsClassifier::new().with_n_neighbors(1).fit(x, y)
    };
    let base = WithResponses(Pipeline::new(Standardize, train));
    let model = OneVsRestClassifier::new(base).fit(&x, &y)?;
    assert_eq!(fits.get(), 3);
    assert_eq!(model.classes(), &[7, 42, 91]);
    assert_eq!(model.predict(&query)?, array![42, 91, 7]);
    assert_eq!(
        model.predict_proba(&query)?,
        array![[0., 1., 0.], [0., 0., 1.], [1., 0., 0.]]
    );
    Ok(())
}

#[test]
fn the_same_scaled_classifier_serves_one_vs_rest_and_both_kinds_of_vote() -> Result<()> {
    let (x, y, query) = data();
    let scaled = || WithResponses(Pipeline::new(Standardize, LogisticRegression::new()));
    let scaler = StandardScaler::fit(&x)?;
    let direct = LogisticRegression::new().fit(&scaler.transform(&x)?, &y)?;
    let z = scaler.transform(&query)?;
    let expected = direct.predict_proba(&z)?;
    let ovr = OneVsRestClassifier::new(scaled()).fit(&x, &y)?;
    let hard = VotingClassifier::new(vec![
        classifier_trainer(scaled()),
        classifier_trainer(OneVsRestClassifier::new(scaled())),
    ])
    .fit(&x, &y)?;
    let soft = VotingClassifier::soft(vec![
        probability_trainer(scaled()),
        probability_trainer(OneVsRestClassifier::new(scaled())),
    ])
    .fit(&x, &y)?;
    assert_eq!(soft.classes(), &[7, 42]);
    assert_eq!(hard.predict(&query)?, direct.predict(&z)?);
    assert_eq!(soft.predict(&query)?, direct.predict(&z)?);
    assert_eq!(
        ovr.decision_function(&query)?,
        direct.decision_function(&z)?
    );
    // Binary OvR recovers P(0) by subtraction, so allow one rounding step.
    for (a, b) in soft.predict_proba(&query)?.iter().zip(&expected) {
        assert!((a - b).abs() <= f64::EPSILON);
    }
    let wrong = Matrix::zeros((2, 1));
    assert!(hard.predict(&wrong).is_err());
    assert!(soft.predict_proba(&wrong).is_err());
    let margin = WithResponses(Pipeline::new(Standardize, RidgeClassifier::default()));
    let unsupported = VotingClassifier::soft(vec![probability_trainer(margin)]).fit(&x, &y)?;
    assert_eq!(
        unsupported.predict_proba(&query),
        Err("classifier does not provide probabilities")
    );
    Ok(())
}
