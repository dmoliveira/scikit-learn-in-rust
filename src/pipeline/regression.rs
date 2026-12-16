use super::{FitEstimator, FitTransform, FittedPipeline, Pipeline, Predict, Transform};
use crate::{
    Matrix, Result, Vector,
    multioutput::{Regressor, RegressorModel},
};

/// Use a dense [`Regressor`] or a fit closure as a pipeline's final step.
/// The fitted model need only implement [`RegressorModel`].
///
/// ```
/// use sklearn_rust::{array, Matrix, Vector, dummy::{DummyRegressor, Statistic},
///     pipeline::{Pipeline, RegressorStep, Standardize}};
/// let median = RegressorStep::new(|x: &Matrix, y: &Vector| {
///     DummyRegressor::fit(x, y, Statistic::Median)
/// });
/// let fit = Pipeline::new(Standardize, median)
///     .fit(&array![[1.], [2.], [3.]], &array![4., 7., 100.])?;
/// assert_eq!(fit.predict(&array![[10.]])?, array![7.]);
/// # Ok::<_, sklearn_rust::Error>(())
/// ```
pub struct RegressorStep<R> {
    pub estimator: R,
}

/// Fitted single-target model, available for inspection or reuse.
pub struct FittedRegressorStep<M> {
    pub estimator: M,
}

impl<R> RegressorStep<R> {
    pub fn new(estimator: R) -> Self {
        Self { estimator }
    }
}

impl<R: Regressor> FitEstimator<Matrix, Vector> for RegressorStep<R> {
    type Fitted = FittedRegressorStep<R::Model>;

    fn fit(&self, x: &Matrix, y: &Vector) -> Result<Self::Fitted> {
        Ok(FittedRegressorStep {
            estimator: self.estimator.fit(x, y)?,
        })
    }
}

impl<M: RegressorModel> Predict<Matrix> for FittedRegressorStep<M> {
    type Output = Vector;

    fn predict(&self, x: &Matrix) -> Result<Vector> {
        self.estimator.predict(x)
    }
}

// A blanket impl for every FitEstimator would overlap the fit-closure impl.
impl<T, E, Z, M> Regressor for Pipeline<T, E>
where
    T: FitTransform<Matrix, Output = Z>,
    E: FitEstimator<Z, Vector, Fitted = M>,
    M: Predict<Z, Output = Vector>,
{
    type Model = FittedPipeline<T::Fitted, M>;

    fn fit(&self, x: &Matrix, y: &Vector) -> Result<Self::Model> {
        Pipeline::fit(self, x, y)
    }
}

impl<T, E, Z> RegressorModel for FittedPipeline<T, E>
where
    T: Transform<Matrix, Output = Z>,
    E: Predict<Z, Output = Vector>,
{
    fn predict(&self, x: &Matrix) -> Result<Vector> {
        FittedPipeline::predict(self, x)
    }
}
