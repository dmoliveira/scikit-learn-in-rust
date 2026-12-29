//! Check each block before accepting it, then check the relationship between
//! blocks. A regression can have more components than target columns.
use super::{BlockScale, CrossSvd, PlsBlock, PlsModel};
use crate::{Matrix, Vector, check, matrix_state::layout};
use serde::{Deserialize, Deserializer, de::Error};

impl<'de> Deserialize<'de> for BlockScale {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(rename = "BlockScale", deny_unknown_fields)]
        struct State {
            mean: Vector,
            scale: Vector,
        }
        let State { mean, scale } = State::deserialize(d)?;
        if mean.is_empty()
            || mean.len() != scale.len()
            || mean.iter().any(|v| !v.is_finite())
            || scale.iter().any(|&v| !v.is_finite() || v <= 0.)
        {
            return Err(D::Error::custom("invalid paired center or scale"));
        }
        Ok(Self { mean, scale })
    }
}

impl<'de> Deserialize<'de> for CrossSvd {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(rename = "CrossSvd", deny_unknown_fields)]
        struct State {
            x: BlockScale,
            y: BlockScale,
            #[serde(with = "layout")]
            x_weights: Matrix,
            #[serde(with = "layout")]
            y_weights: Matrix,
        }
        let State {
            x,
            y,
            x_weights,
            y_weights,
        } = State::deserialize(d)?;
        let k = x_weights.ncols();
        for (block, weights) in [(&x, &x_weights), (&y, &y_weights)] {
            check(weights, k).map_err(D::Error::custom)?;
            if weights.nrows() != block.mean.len() || k > weights.nrows() {
                return Err(D::Error::custom("invalid paired SVD dimensions"));
            }
        }
        Ok(Self {
            x,
            y,
            x_weights,
            y_weights,
        })
    }
}

impl<'de> Deserialize<'de> for PlsBlock {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(rename = "PlsBlock", deny_unknown_fields)]
        struct State {
            scaling: BlockScale,
            #[serde(with = "layout")]
            weights: Matrix,
            #[serde(with = "layout")]
            loadings: Matrix,
            #[serde(with = "layout")]
            rotations: Matrix,
            #[serde(with = "layout")]
            scores: Matrix,
        }
        let State {
            scaling,
            weights,
            loadings,
            rotations,
            scores,
        } = State::deserialize(d)?;
        let (n, k) = scores.dim();
        check(&scores, k).map_err(D::Error::custom)?;
        if n < 2 || k > n {
            return Err(D::Error::custom("invalid paired score dimensions"));
        }
        for factor in [&weights, &loadings, &rotations] {
            check(factor, k).map_err(D::Error::custom)?;
            if factor.nrows() != scaling.mean.len() {
                return Err(D::Error::custom("invalid paired factor width"));
            }
        }
        Ok(Self {
            scaling,
            weights,
            loadings,
            rotations,
            scores,
        })
    }
}

impl<'de> Deserialize<'de> for PlsModel {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(rename = "PlsModel", deny_unknown_fields)]
        struct State {
            x: PlsBlock,
            y: PlsBlock,
            iterations: Vec<usize>,
        }
        let State { x, y, iterations } = State::deserialize(d)?;
        let k = x.scores.ncols();
        // Direct SVD has no iterations. NIPALS can stop as soon as the
        // residual block is constant, leaving the remaining axes zero.
        if x.scores.dim() != y.scores.dim()
            || k > x.weights.nrows()
            || iterations.len() > k
            || iterations.contains(&0)
        {
            return Err(D::Error::custom("inconsistent paired model"));
        }
        Ok(Self { x, y, iterations })
    }
}
