//! A stage has one scalar tree per raw score, including for classification.
use super::{
    BoostedTrees, FittedGradientBoostingClassifier, FittedGradientBoostingRegressor, Tree,
};
use crate::{
    Vector,
    tree::checkpoint::{TreeState, class_count},
};
use serde::{Deserialize, Deserializer, Serialize, Serializer, de::Error};

// Only the ordered trees belong in the record. Live iterators share the Arc.
pub(super) fn trees<S: Serializer>(trees: &[Tree], s: S) -> Result<S::Ok, S::Error> {
    trees.serialize(s)
}

#[derive(Deserialize)]
#[serde(rename = "BoostedTrees", deny_unknown_fields)]
struct Stages {
    trees: Vec<TreeState>,
    init: Vector,
    rate: f64,
    importance: Vector,
    train_score: Vector,
    oob: Option<(Vector, Vector)>,
}

impl Stages {
    fn restore(self, width: usize) -> crate::Result<BoostedTrees> {
        let Self {
            trees,
            init,
            rate,
            importance,
            train_score,
            oob,
        } = self;
        let n = train_score.len();
        let valid_loss = |v: &Vector| v.len() == n && v.iter().all(|&x| x.is_finite() && x >= 0.);
        if n == 0
            || n.checked_mul(width) != Some(trees.len())
            || init.len() != width
            || !init.iter().all(|v| v.is_finite())
            || !rate.is_finite()
            || rate <= 0.
            || importance.iter().any(|&v| !v.is_finite() || v < 0.)
            || !valid_loss(&train_score)
        {
            return Err("invalid gradient boosting stages");
        }
        if let Some((loss, change)) = &oob
            && (!valid_loss(loss) || change.len() != n || !change.iter().all(|v| v.is_finite()))
        {
            return Err("invalid out-of-bag boosting scores");
        }
        let trees = trees
            .into_iter()
            .map(|state| {
                // Classifier leaves also contain a single signed Newton step.
                let tree = state.restore(None)?;
                if tree.n_features() != importance.len() {
                    return Err("inconsistent boosting feature count");
                }
                Ok(tree)
            })
            .collect::<crate::Result<Vec<_>>>()?;
        Ok(BoostedTrees {
            trees: trees.into(),
            init,
            rate,
            importance,
            train_score,
            oob,
        })
    }
}

impl<'de> Deserialize<'de> for FittedGradientBoostingClassifier {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(rename = "FittedGradientBoostingClassifier", deny_unknown_fields)]
        struct State {
            model: Stages,
            classes: Vec<usize>,
        }
        let State { model, classes } = State::deserialize(d)?;
        let width = match class_count(&classes).map_err(D::Error::custom)? {
            1 => return Err(D::Error::custom("boosting requires at least two classes")),
            2 => 1,
            k => k,
        };
        let model = model.restore(width).map_err(D::Error::custom)?;
        Ok(Self { model, classes })
    }
}

impl<'de> Deserialize<'de> for FittedGradientBoostingRegressor {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        Stages::deserialize(d)?
            .restore(1)
            .map(Self)
            .map_err(D::Error::custom)
    }
}
