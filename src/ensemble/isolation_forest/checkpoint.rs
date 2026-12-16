//! Validate the entire partition before a fitted model can follow a child
//! index. A threshold alone is insufficient: missing routes and leaf masses
//! both contribute to the score.
use super::{FittedIsolationForest, Tree, depth_limit};
use serde::{Deserialize, Deserializer, de::Error};

impl<'de> Deserialize<'de> for FittedIsolationForest {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(rename = "FittedIsolationForest", deny_unknown_fields)]
        struct State {
            trees: Vec<Tree>,
            width: usize,
            bootstrap: bool,
            max_samples: usize,
            offset: f64,
        }
        let State {
            trees,
            width,
            bootstrap,
            max_samples,
            offset,
        } = State::deserialize(d)?;
        if trees.is_empty()
            || width == 0
            || max_samples == 0
            || !(-1. < offset && offset < 0.)
            || (max_samples == 1 && offset != -0.5)
        {
            return Err(D::Error::custom("invalid isolation forest settings"));
        }
        let limit = depth_limit(max_samples);
        for tree in &trees {
            tree.validate(width, max_samples, limit)
                .map_err(D::Error::custom)?;
        }
        Ok(Self {
            trees,
            width,
            bootstrap,
            max_samples,
            offset,
        })
    }
}
