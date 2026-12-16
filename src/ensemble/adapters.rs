//! Adapt configurations at the point where heterogeneous ensembles need
//! boxed predictors. Only the fitted values cross prediction threads.
use super::{ProbabilityTrainer, Trainer};
use crate::{
    multiclass::{Classifier, ClassifierModel},
    multioutput::{Regressor, RegressorModel},
};

/// Fit a fresh hard-label predictor for voting or stacking on each call.
/// The configuration can be a serial fit closure. No scores are required.
pub fn classifier_trainer<C: Classifier + 'static>(classifier: C) -> Trainer<usize>
where
    C::Model: Send + Sync + 'static,
{
    Box::new(move |x, y| {
        let model = classifier.fit(x, y)?;
        Ok(Box::new(move |query| model.predict(query)))
    })
}

/// Request probabilities for soft voting, in sorted training-label order.
/// A label-only classifier returns its unsupported-response error at
/// prediction time. A margin is never substituted for a probability.
pub fn probability_trainer<C: Classifier + 'static>(classifier: C) -> ProbabilityTrainer
where
    C::Model: Send + Sync + 'static,
{
    Box::new(move |x, y| {
        let model = classifier.fit(x, y)?;
        Ok(Box::new(move |query| model.predict_proba(query)))
    })
}

/// Fit a fresh single-target predictor for voting or stacking on each call.
pub fn regressor_trainer<R: Regressor + 'static>(regressor: R) -> Trainer<f64>
where
    R::Model: Send + Sync + 'static,
{
    Box::new(move |x, y| {
        let model = regressor.fit(x, y)?;
        Ok(Box::new(move |query| model.predict(query)))
    })
}
