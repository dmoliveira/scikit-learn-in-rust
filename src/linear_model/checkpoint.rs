//! Check fitted response layouts and link choices before the first query.
use super::{GlmFit, LinearModel, Link, Matrix, MultiLinearModel, RidgeDecision, Vector};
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

impl<'de> Deserialize<'de> for GlmFit {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Snapshot {
            model: LinearModel,
            power: f64,
            link: Link,
            n_iter: usize,
            converged: bool,
            gradient_norm: f64,
            loss: f64,
        }
        let s = Snapshot::deserialize(d)?;
        // Auto is a training instruction, never the fitted inverse link.
        if s.link == Link::Auto
            || !s.power.is_finite()
            || s.model.coef.is_empty()
            || s.model.coef.iter().any(|v| !v.is_finite())
            || !s.model.intercept.is_finite()
            || !s.loss.is_finite()
            || s.loss < 0.
            || !s.gradient_norm.is_finite()
            || s.gradient_norm < 0.
            || (!s.converged && s.gradient_norm == 0.)
        {
            return Err(D::Error::custom("invalid fitted GLM"));
        }
        Ok(Self {
            model: s.model,
            power: s.power,
            link: s.link,
            n_iter: s.n_iter,
            converged: s.converged,
            gradient_norm: s.gradient_norm,
            loss: s.loss,
        })
    }
}
