//! Keep the sampled coordinates, not a recipe for drawing a new basis.
use super::{RandomFeatures, TensorSketch, sketch_shape};
use crate::{Array2, Matrix, Vector, check};
use serde::{Deserialize, Deserializer, de::Error};
use std::f64::consts::TAU;

impl<'de> Deserialize<'de> for RandomFeatures {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(rename = "RandomFeatures", deny_unknown_fields)]
        struct State {
            #[serde(deserialize_with = "crate::matrix_state::read")]
            weights: Matrix,
            offsets: Vector,
            gamma: Option<f64>,
            skew: Option<f64>,
        }
        let State {
            weights,
            offsets,
            gamma,
            skew,
        } = State::deserialize(d)?;
        check(&weights, offsets.len()).map_err(D::Error::custom)?;
        // A skew of zero (or less) is valid on a strictly positive shifted
        // domain. Only sparse transform requires a positive skew.
        let valid_map = match (gamma, skew) {
            (Some(g), None) => g.is_finite() && g >= 0.,
            (None, Some(s)) => s.is_finite(),
            _ => false,
        };
        if !valid_map || offsets.iter().any(|v| !(0.0..TAU).contains(v)) {
            return Err(D::Error::custom("invalid random feature parameters"));
        }
        Ok(Self {
            weights,
            offsets,
            gamma,
            skew,
        })
    }
}

impl<'de> Deserialize<'de> for TensorSketch {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(rename = "TensorSketch", deny_unknown_fields)]
        struct State {
            indices: Array2<usize>,
            #[serde(deserialize_with = "crate::matrix_state::read")]
            signs: Matrix,
            components: usize,
            p: usize,
            scale: f64,
            bias: f64,
        }
        let State {
            indices,
            signs,
            components,
            p,
            scale,
            bias,
        } = State::deserialize(d)?;
        let dim = sketch_shape(p, indices.nrows(), components, bias).map_err(D::Error::custom)?;
        if !scale.is_finite()
            || scale < 0.
            || !bias.is_finite()
            || bias < 0.
            || indices.dim() != dim
            || signs.dim() != dim
            || indices.iter().any(|&bucket| bucket >= components)
            || signs.iter().any(|s| s.abs() != 1.)
        {
            return Err(D::Error::custom("invalid polynomial sketch"));
        }
        // FFT plans and scratch buffers are local to each transform.
        Ok(Self {
            indices,
            signs,
            components,
            p,
            scale,
            bias,
        })
    }
}
