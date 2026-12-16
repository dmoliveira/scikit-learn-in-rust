use super::{FitEstimator, FitTransform, FittedPipeline, Pipeline, Predict, Transform};
use crate::{
    Labels, Matrix, Result,
    multiclass::{Classifier, ClassifierModel},
};

/// Adapt an existing dense classifier or fit closure into a pipeline's final
/// step. Only label prediction is required; probability and margin support
/// are not inferred from the wrapped model.
///
/// ```
/// use sklearn_rust::{array, naive_bayes::GaussianNB,
///     pipeline::{ClassifierStep, FitEstimator, Predict}};
/// let x = array![[-3.], [-2.], [2.], [3.]];
/// let step = ClassifierStep::new(GaussianNB::fit);
/// let fitted = FitEstimator::fit(&step, &x, &array![7, 7, 9, 9])?;
/// assert_eq!(Predict::predict(&fitted, &array![[-4.], [4.]])?, array![7, 9]);
/// # Ok::<_, sklearn_rust::Error>(())
/// ```
pub struct ClassifierStep<C> {
    pub estimator: C,
}

/// The underlying classifier remains available for explicit capability use.
pub struct FittedClassifierStep<M> {
    pub estimator: M,
}

impl<C> ClassifierStep<C> {
    pub fn new(estimator: C) -> Self {
        Self { estimator }
    }
}

impl<C: Classifier> FitEstimator<Matrix, Labels> for ClassifierStep<C> {
    type Fitted = FittedClassifierStep<C::Model>;

    fn fit(&self, x: &Matrix, y: &Labels) -> Result<Self::Fitted> {
        Ok(FittedClassifierStep {
            estimator: Classifier::fit(&self.estimator, x, y)?,
        })
    }
}

impl<M: ClassifierModel> Predict<Matrix> for FittedClassifierStep<M> {
    type Output = Labels;

    fn predict(&self, x: &Matrix) -> Result<Labels> {
        ClassifierModel::predict(&self.estimator, x)
    }
}

// Concrete wrapper implementations keep the existing Fn blanket impl intact.
// They deliberately expose labels only. Meta-estimators requesting margins or
// probabilities still receive ClassifierModel's unsupported-capability error.
impl<T, E, Z, M> Classifier for Pipeline<T, E>
where
    T: FitTransform<Matrix, Output = Z>,
    E: FitEstimator<Z, Labels, Fitted = M>,
    M: Predict<Z, Output = Labels>,
{
    type Model = FittedPipeline<T::Fitted, M>;

    fn fit(&self, x: &Matrix, y: &Labels) -> Result<Self::Model> {
        Pipeline::fit(self, x, y)
    }
}

impl<T, E, Z> ClassifierModel for FittedPipeline<T, E>
where
    T: Transform<Matrix, Output = Z>,
    E: Predict<Z, Output = Labels>,
{
    fn predict(&self, x: &Matrix) -> Result<Labels> {
        FittedPipeline::predict(self, x)
    }
}

/// Opt a dense [`Pipeline`] into the final [`Classifier`]'s response contract.
/// Unlike the label-only bridge, this accepts a classifier fit closure directly.
/// Every response uses the same fitted transformer. Unsupported responses
/// return the underlying model's error; labels are never treated as scores.
///
/// ```
/// use sklearn_rust::{array, linear_model::RidgeClassifier,
///     multiclass::OneVsRestClassifier, pipeline::{Pipeline, Standardize, WithResponses}};
/// let step = WithResponses(Pipeline::new(Standardize, RidgeClassifier::default()));
/// let model = OneVsRestClassifier::new(step)
///     .fit(&array![[8.], [12.]], &array![7, 42])?;
/// assert_eq!(model.predict(&array![[9.], [11.]])?, array![7, 42]);
/// # Ok::<_, sklearn_rust::Error>(())
/// ```
pub struct WithResponses<P>(pub P);

impl<T, C> Classifier for WithResponses<Pipeline<T, C>>
where
    T: FitTransform<Matrix, Output = Matrix>,
    C: Classifier,
{
    type Model = WithResponses<FittedPipeline<T::Fitted, C::Model>>;

    fn fit(&self, x: &Matrix, y: &Labels) -> Result<Self::Model> {
        self.0
            .fit_with(x, |features| self.0.estimator.fit(features, y))
            .map(WithResponses)
    }
}

impl<T, M> ClassifierModel for WithResponses<FittedPipeline<T, M>>
where
    T: Transform<Matrix, Output = Matrix>,
    M: ClassifierModel,
{
    const HAS_DECISION_FUNCTION: bool = M::HAS_DECISION_FUNCTION;

    fn predict(&self, x: &Matrix) -> Result<Labels> {
        self.0.estimator.predict(&self.0.transformer.transform(x)?)
    }

    fn decision_function(&self, x: &Matrix) -> Result<Matrix> {
        self.0
            .estimator
            .decision_function(&self.0.transformer.transform(x)?)
    }

    fn predict_proba(&self, x: &Matrix) -> Result<Matrix> {
        self.0
            .estimator
            .predict_proba(&self.0.transformer.transform(x)?)
    }
}
