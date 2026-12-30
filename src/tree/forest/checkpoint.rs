use super::{
    FittedForestClassifier, FittedForestRegressor, Forest, MultiForestClassifier,
    MultiForestRegressor, OutOfBag,
};
use crate::{
    Vector,
    tree::checkpoint::{TreeState, class_count, class_width, valid_prediction, valid_votes},
};
use ndarray::ArrayView1;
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
        self.restore_with(classes.unwrap_or(1), classes.is_some(), |row| {
            valid_prediction(row, classes)
        })
    }

    fn restore_with(
        self,
        width: usize,
        classifier: bool,
        valid: impl Fn(ArrayView1<'_, f64>) -> bool,
    ) -> crate::Result<Forest> {
        let Self {
            trees,
            importance,
            out_of_bag,
        } = self;
        if width == 0 || trees.is_empty() || importance.iter().any(|&v| !v.is_finite() || v < 0.) {
            return Err("invalid forest statistics");
        }
        if let Some(oob) = &out_of_bag {
            let n = oob.counts.len();
            let valid_score = match classifier {
                true => (0.0..=1.).contains(&oob.score),
                false if n == 1 => oob.score.is_nan(),
                false => oob.score.is_finite() && oob.score <= 1.,
            };
            if n == 0 || oob.predictions.dim() != (n, width) || !valid_score {
                return Err("invalid out-of-bag state");
            }
            for (&count, row) in oob.counts.iter().zip(oob.predictions.rows()) {
                let valid = if count == 0 {
                    row.iter().all(|&v| v == 0.)
                } else {
                    valid(row)
                };
                if count > trees.len() || !valid {
                    return Err("invalid out-of-bag votes");
                }
            }
        }
        let trees = trees
            .into_iter()
            .map(|t| t.restore_with(&valid))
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

impl<'de> Deserialize<'de> for MultiForestClassifier {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(rename = "MultiForestClassifier", deny_unknown_fields)]
        struct State {
            forest: ForestState,
            classes: Vec<Vec<usize>>,
        }
        let State { forest, classes } = State::deserialize(d)?;
        let width = class_width(&classes).map_err(D::Error::custom)?;
        let forest = forest
            .restore_with(width, true, |row| valid_votes(row, &classes, width))
            .map_err(D::Error::custom)?;
        Ok(Self { forest, classes })
    }
}

impl<'de> Deserialize<'de> for MultiForestRegressor {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(rename = "MultiForestRegressor", deny_unknown_fields)]
        struct State {
            forest: ForestState,
            outputs: usize,
        }
        let State { forest, outputs } = State::deserialize(d)?;
        let forest = forest
            .restore_with(outputs, false, |row| {
                row.len() == outputs && row.iter().all(|v| v.is_finite())
            })
            .map_err(D::Error::custom)?;
        Ok(Self { forest, outputs })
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
