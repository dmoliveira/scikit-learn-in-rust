//! Validate local tree widths and the map to original feature columns.
use super::{FittedBaggingClassifier, FittedBaggingRegressor, Member};
use crate::tree::checkpoint::{TreeState, class_count};
use serde::{Deserialize, Deserializer, de::Error};

#[derive(Deserialize)]
#[serde(rename = "Member", deny_unknown_fields)]
struct MemberState {
    features: Option<Vec<usize>>,
    tree: TreeState,
}

fn restore(
    states: Vec<MemberState>,
    width: usize,
    classes: Option<usize>,
) -> crate::Result<Vec<Member>> {
    let Some(first) = states.first() else {
        return Err("empty bagging model");
    };
    let selected = first.features.as_ref().map(Vec::len);
    if width == 0 || selected.is_some_and(|p| p == 0 || p > width) {
        return Err("invalid bagging feature count");
    }
    states
        .into_iter()
        .map(|MemberState { features, tree }| {
            let tree = tree.restore(classes)?;
            if tree.n_features() != selected.unwrap_or(width)
                || features.as_ref().map(Vec::len) != selected
                || features
                    .as_ref()
                    .is_some_and(|ids| ids.iter().any(|&j| j >= width))
            {
                return Err("invalid bagging feature selection");
            }
            Ok(Member { features, tree })
        })
        .collect()
}

impl<'de> Deserialize<'de> for FittedBaggingClassifier {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(rename = "FittedBaggingClassifier", deny_unknown_fields)]
        struct State {
            members: Vec<MemberState>,
            width: usize,
            classes: Vec<usize>,
        }
        let State {
            members,
            width,
            classes,
        } = State::deserialize(d)?;
        let k = class_count(&classes).map_err(D::Error::custom)?;
        let members = restore(members, width, Some(k)).map_err(D::Error::custom)?;
        Ok(Self {
            members,
            width,
            classes,
        })
    }
}

impl<'de> Deserialize<'de> for FittedBaggingRegressor {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(rename = "FittedBaggingRegressor", deny_unknown_fields)]
        struct State {
            members: Vec<MemberState>,
            width: usize,
        }
        let State { members, width } = State::deserialize(d)?;
        let members = restore(members, width, None).map_err(D::Error::custom)?;
        Ok(Self { members, width })
    }
}
