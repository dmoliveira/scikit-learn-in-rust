//! A prediction needs aligned trees, class columns and finite vote weights.
use super::{FittedAdaBoostClassifier, FittedAdaBoostRegressor, Stages};
use crate::tree::checkpoint::{TreeState, class_count};
use serde::{Deserialize, Deserializer, de::Error};

#[derive(Deserialize)]
#[serde(rename = "Stages", deny_unknown_fields)]
struct State {
    trees: Vec<TreeState>,
    weights: Vec<f64>,
    errors: Vec<f64>,
}

impl State {
    fn restore(self, classes: Option<usize>) -> crate::Result<Stages> {
        let Self {
            trees,
            weights,
            errors,
        } = self;
        let n = trees.len();
        if n == 0
            || n != weights.len()
            || n != errors.len()
            || !weights.iter().sum::<f64>().is_finite()
        {
            return Err("invalid AdaBoost stage count or total weight");
        }
        let cutoff = classes.map_or(0.5, |k| (k - 1) as f64 / k as f64);
        for (i, (&weight, &loss)) in weights.iter().zip(&errors).enumerate() {
            // R2 keeps the first tree even if its error is at least 1/2.
            let rejected = classes.is_none() && n == 1 && loss >= 0.5;
            let valid = if rejected {
                weight == 0.
            } else if loss == 0. {
                weight == 1. && i + 1 == n
            } else {
                weight > 0. && loss < cutoff
            };
            if !(0.0..=1.0).contains(&loss) || !valid {
                return Err("invalid AdaBoost stage weight or loss");
            }
        }
        let trees = trees
            .into_iter()
            .map(|tree| tree.restore(classes))
            .collect::<crate::Result<Vec<_>>>()?;
        if trees
            .iter()
            .any(|tree| tree.n_features() != trees[0].n_features())
        {
            return Err("inconsistent AdaBoost feature counts");
        }
        Ok(Stages {
            trees,
            weights,
            errors,
        })
    }
}

impl<'de> Deserialize<'de> for FittedAdaBoostClassifier {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(rename = "FittedAdaBoostClassifier", deny_unknown_fields)]
        struct Classifier {
            stages: State,
            classes: Vec<usize>,
        }
        let Classifier { stages, classes } = Classifier::deserialize(d)?;
        let k = class_count(&classes).map_err(D::Error::custom)?;
        let stages = stages.restore(Some(k)).map_err(D::Error::custom)?;
        Ok(Self { stages, classes })
    }
}

impl<'de> Deserialize<'de> for FittedAdaBoostRegressor {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(rename = "FittedAdaBoostRegressor", deny_unknown_fields)]
        struct Regressor {
            stages: State,
        }
        let stages = Regressor::deserialize(d)?
            .stages
            .restore(None)
            .map_err(D::Error::custom)?;
        Ok(Self { stages })
    }
}
