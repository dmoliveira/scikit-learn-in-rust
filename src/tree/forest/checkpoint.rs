use super::{FittedForestClassifier, FittedForestRegressor, Forest, OutOfBag};
use crate::{
    Vector,
    tree::checkpoint::{TreeState, class_count, valid_prediction},
};
use serde::{Deserialize, Deserializer, de::Error};

#[derive(Deserialize)]
#[serde(rename = "Forest", deny_unknown_fields)]
struct ForestState {
    trees: Vec<TreeState>,
    importance: Vector,
    out_of_bag: Option<OutOfBag>,
}

impl ForestState {
    fn restore(self, classes: Option<usize>) -> crate::Result<Forest> {
        let Self {
            trees,
            importance,
            out_of_bag,
        } = self;
        if trees.is_empty() || importance.iter().any(|&v| !v.is_finite() || v < 0.) {
            return Err("invalid forest statistics");
        }
        if let Some(oob) = &out_of_bag {
            let n = oob.counts.len();
            let valid_score = match classes {
                Some(_) => (0.0..=1.).contains(&oob.score),
                None if n == 1 => oob.score.is_nan(),
                None => oob.score.is_finite() && oob.score <= 1.,
            };
            if n == 0 || oob.predictions.dim() != (n, classes.unwrap_or(1)) || !valid_score {
                return Err("invalid out-of-bag state");
            }
            for (&count, row) in oob.counts.iter().zip(oob.predictions.rows()) {
                let valid = if count == 0 {
                    row.iter().all(|&v| v == 0.)
                } else {
                    valid_prediction(row, classes)
                };
                if count > trees.len() || !valid {
                    return Err("invalid out-of-bag votes");
                }
            }
        }
        let trees = trees
            .into_iter()
            .map(|t| t.restore(classes))
            .collect::<crate::Result<Vec<_>>>()?;
        if trees
            .iter()
            .any(|tree| tree.n_features() != importance.len())
        {
            return Err("inconsistent forest feature count");
        }
        Ok(Forest {
            trees,
            importance,
            out_of_bag,
        })
    }
}

impl<'de> Deserialize<'de> for FittedForestClassifier {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(rename = "FittedForestClassifier", deny_unknown_fields)]
        struct State {
            forest: ForestState,
            classes: Vec<usize>,
        }
        let State { forest, classes } = State::deserialize(d)?;
        let k = class_count(&classes).map_err(D::Error::custom)?;
        let forest = forest.restore(Some(k)).map_err(D::Error::custom)?;
        Ok(Self { forest, classes })
    }
}

impl<'de> Deserialize<'de> for FittedForestRegressor {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        ForestState::deserialize(d)?
            .restore(None)
            .map(Self)
            .map_err(D::Error::custom)
    }
}
