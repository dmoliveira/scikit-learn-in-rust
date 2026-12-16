//! The output axis determines how predictions index the class vocabulary.
//! Check it on reload, before the first query can reach a solver.
use super::{Matrix, MultiLinearModel, RidgeDecision, Vector};
use serde::{Deserialize, Deserializer, de::Error};

pub(super) fn valid_outputs(coef: &Matrix, intercept: &Vector) -> bool {
    !coef.is_empty()
        && coef.nrows() == intercept.len()
        && coef.iter().chain(intercept).all(|v| v.is_finite())
}

pub(super) fn valid_classes(classes: &[usize], outputs: usize) -> bool {
    classes.len() >= 2
        && classes.windows(2).all(|pair| pair[0] < pair[1])
        && outputs == if classes.len() == 2 { 1 } else { classes.len() }
}

impl<'de> Deserialize<'de> for MultiLinearModel {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Snapshot {
            coef: Matrix,
            intercept: Vector,
        }
        let Snapshot { coef, intercept } = Snapshot::deserialize(d)?;
        if !valid_outputs(&coef, &intercept) {
            return Err(D::Error::custom("invalid linear response layout"));
        }
        Ok(Self { coef, intercept })
    }
}

impl<'de> Deserialize<'de> for RidgeDecision {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Snapshot {
            model: MultiLinearModel,
            classes: Vec<usize>,
        }
        let Snapshot { model, classes } = Snapshot::deserialize(d)?;
        if !valid_classes(&classes, model.coef.nrows()) {
            return Err(D::Error::custom("invalid ridge class layout"));
        }
        Ok(Self { model, classes })
    }
}
