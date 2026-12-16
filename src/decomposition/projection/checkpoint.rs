use super::{OnceLock, Projection, sparse::Centering};
use crate::{Matrix, Vector, check};
use serde::{Deserialize, Deserializer, Serializer, de::Error};

// Keep the distinction between PCA and uncentered SVD, but never persist
// the lazy sparse centering plan or construct it for dense-only callers.
pub(super) fn centered<S: Serializer>(
    plan: &Option<OnceLock<Centering>>,
    s: S,
) -> Result<S::Ok, S::Error> {
    s.serialize_bool(plan.is_some())
}

impl<'de> Deserialize<'de> for Projection {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(rename = "Projection", deny_unknown_fields)]
        struct State {
            #[serde(with = "crate::matrix_state::layout")]
            components: Matrix,
            mean: Vector,
            singular_values: Vector,
            explained_variance: Vector,
            #[serde(deserialize_with = "crate::nullable::vector")]
            explained_variance_ratio: Vector,
            noise_variance: f64,
            whiten: bool,
            centering: bool,
        }
        let state = State::deserialize(d)?;
        let (k, p) = state.components.dim();
        check(&state.components, state.mean.len()).map_err(D::Error::custom)?;
        if k > p
            || state.singular_values.len() != k
            || state.explained_variance.len() != k
            || state.explained_variance_ratio.len() != k
            || state.mean.iter().any(|v| !v.is_finite())
            || state
                .singular_values
                .iter()
                .chain(&state.explained_variance)
                .any(|&v| !v.is_finite() || v < 0.)
            || state
                .explained_variance_ratio
                .iter()
                .zip(&state.explained_variance)
                .any(|(&ratio, &var)| ratio < 0. || (ratio.is_nan() && var != 0.))
            || !state.noise_variance.is_finite()
            || state.noise_variance < 0.
            || (!state.centering
                && (state.whiten
                    || state.noise_variance != 0.
                    || state.mean.iter().any(|&m| m != 0.)))
        {
            return Err(D::Error::custom(
                "invalid projection dimensions or variances",
            ));
        }
        Ok(Self {
            components: state.components,
            mean: state.mean,
            singular_values: state.singular_values,
            explained_variance: state.explained_variance,
            explained_variance_ratio: state.explained_variance_ratio,
            noise_variance: state.noise_variance,
            whiten: state.whiten,
            centering: state.centering.then(OnceLock::new),
        })
    }
}
