//! Several outputs share the hidden layers, optimizer and row order.
use super::{
    Layer, MLPClassifier, MLPRegressor, MlpOptions, MlpTraining, Network, Output, Targets,
    train::Resume,
};
use crate::{Array2, Matrix, Result, Vector, csr::Features};

/// One linear output per response. Each optimizer step combines the
/// contributions of all output columns at the shared hidden layers.
#[derive(Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct MlpMultiRegressorFit {
    network: Network,
    outputs: usize,
}

/// One independent sigmoid per label, in indicator-column order.
///
/// ```
/// use sklearn_rust::{array, neural_network::MLPClassifier};
/// let x = array![[0.], [1.], [2.], [3.]];
/// let y = array![[0, 0], [1, 0], [1, 1], [0, 1]];
/// let model = MLPClassifier::default().fit_multilabel(&x, &y)?;
/// let p = model.predict_proba(&x)?;
/// assert_eq!(model.predict(&x)?, p.mapv(|v| usize::from(v > 0.5)));
/// # Ok::<(), sklearn_rust::Error>(())
/// ```
#[derive(Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct MlpMultilabelFit {
    network: Network,
    labels: usize,
}

macro_rules! matrix_target {
    ($estimator:ident, $fit:ident, $plain:ident, $advanced:ident, $matrix:ty,
     $variant:ident, $width:ident, $minimum:expr) => {
        impl $estimator {
            /// Fit all target columns together with the default training controls.
            pub fn $plain<'a>(&self, x: impl Into<Features<'a>>, y: &$matrix) -> Result<$fit> {
                self.$advanced(x, y, None, MlpTraining::default())
            }

            /// Fit a matrix of targets with shared row weights and solver settings.
            pub fn $advanced<'a>(
                &self,
                x: impl Into<Features<'a>>,
                y: &$matrix,
                weights: Option<&Vector>,
                training: MlpTraining,
            ) -> Result<$fit> {
                let network = Network::fit(
                    x.into(),
                    Targets::$variant(y),
                    weights,
                    y.ncols(),
                    &self.options,
                    training,
                )?;
                Ok($fit {
                    network,
                    $width: y.ncols(),
                })
            }
        }

        impl $fit {
            pub fn n_outputs(&self) -> usize {
                self.$width
            }

            /// Continue with the original options, shuffle and optimizer state.
            pub fn warm_start<'a>(
                &mut self,
                x: impl Into<Features<'a>>,
                y: &$matrix,
            ) -> Result<()> {
                self.network
                    .resume(x.into(), Targets::$variant(y), None, Resume::Continue)
            }

            /// Run one epoch, keeping the optimizer and starting a fresh row order.
            pub fn partial_fit<'a>(
                &mut self,
                x: impl Into<Features<'a>>,
                y: &$matrix,
                weights: Option<&Vector>,
                options: &MlpOptions,
            ) -> Result<()> {
                self.network.resume(
                    x.into(),
                    Targets::$variant(y),
                    weights,
                    Resume::Partial(options),
                )
            }

            /// Restart the optimizer from the current parameters. A failed
            /// update leaves the fitted model and its history unchanged.
            pub fn refit<'a>(
                &mut self,
                x: impl Into<Features<'a>>,
                y: &$matrix,
                weights: Option<&Vector>,
                options: &MlpOptions,
                training: MlpTraining,
            ) -> Result<()> {
                self.network.resume(
                    x.into(),
                    Targets::$variant(y),
                    weights,
                    Resume::Refit(options, training),
                )
            }

            pub fn layers(&self) -> &[Layer] {
                &self.network.layers
            }
            pub fn loss_curve(&self) -> &[f64] {
                &self.network.loss_curve
            }
            pub fn validation_scores(&self) -> &[f64] {
                &self.network.validation_scores
            }
            pub fn samples_seen(&self) -> usize {
                self.network.samples
            }
        }

        #[cfg(feature = "serde")]
        impl<'de> serde::Deserialize<'de> for $fit {
            fn deserialize<D: serde::Deserializer<'de>>(
                d: D,
            ) -> std::result::Result<Self, D::Error> {
                use serde::de::Error;
                #[derive(serde::Deserialize)]
                #[serde(deny_unknown_fields)]
                struct Snapshot {
                    network: Network,
                    $width: usize,
                }
                let Snapshot { network, $width } = Snapshot::deserialize(d)?;
                if $width < $minimum {
                    return Err(D::Error::custom("invalid number of MLP outputs"));
                }
                network
                    .validate_snapshot($width)
                    .map_err(D::Error::custom)?;
                Ok(Self { network, $width })
            }
        }
    };
}

matrix_target!(
    MLPRegressor,
    MlpMultiRegressorFit,
    fit_multiple,
    fit_multiple_with_training,
    Matrix,
    Responses,
    outputs,
    1
);
matrix_target!(
    MLPClassifier,
    MlpMultilabelFit,
    fit_multilabel,
    fit_multilabel_with_training,
    Array2<usize>,
    Indicators,
    labels,
    2
);

impl MlpMultiRegressorFit {
    pub fn predict<'a>(&self, x: impl Into<Features<'a>>) -> Result<Matrix> {
        self.network.predict(x.into(), Output::Linear)
    }
}

impl MlpMultilabelFit {
    /// Marginal label probabilities. Their sum need not be one.
    pub fn predict_proba<'a>(&self, x: impl Into<Features<'a>>) -> Result<Matrix> {
        self.network.predict(x.into(), Output::Logistic)
    }

    /// An exact tie at probability one half is negative.
    pub fn predict<'a>(&self, x: impl Into<Features<'a>>) -> Result<Array2<usize>> {
        Ok(self.predict_proba(x)?.mapv(|p| usize::from(p > 0.5)))
    }
}
