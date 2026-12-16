//! Check the flat, depth-first layout before prediction can follow any indices.
use super::{FittedDecisionTreeClassifier, FittedDecisionTreeRegressor, Node, Tree};
use crate::Vector;
use serde::{Deserialize, Deserializer, de::Error};

pub(super) fn class_count(classes: &[usize]) -> crate::Result<usize> {
    if classes.is_empty() || !classes.is_sorted_by(|a, b| a < b) {
        return Err("expected distinct sorted tree classes");
    }
    Ok(classes.len())
}

pub(super) fn valid_prediction(row: ndarray::ArrayView1<'_, f64>, classes: Option<usize>) -> bool {
    match classes {
        Some(k) => {
            row.len() == k
                && row.iter().all(|v| (0.0..=1.).contains(v))
                && (row.sum() - 1.).abs() <= 1e-7
        }
        None => row.len() == 1 && row[0].is_finite(),
    }
}

#[derive(Deserialize)]
#[serde(rename = "Tree", deny_unknown_fields)]
pub(super) struct TreeState {
    nodes: Vec<Node>,
    importance: Vector,
    impurity_decrease: f64,
    depth: usize,
}

impl TreeState {
    pub(super) fn restore(self, classes: Option<usize>) -> crate::Result<Tree> {
        let Self {
            nodes,
            importance,
            impurity_decrease,
            depth,
        } = self;
        if nodes.is_empty()
            || importance.is_empty()
            || importance.iter().any(|&v| !v.is_finite() || v < 0.)
            || !impurity_decrease.is_finite()
            || impurity_decrease < 0.
        {
            return Err("invalid tree statistics");
        }
        // Every subtree must consume exactly its half-open range. Avoid both
        // recursion and allocating from an untrusted depth or child index.
        let mut pending = vec![(0, nodes.len(), 0)];
        let mut max_depth = 0;
        while let Some((i, end, level)) = pending.pop() {
            max_depth = max_depth.max(level);
            match &nodes[i] {
                &Node::Split {
                    feature,
                    threshold,
                    missing_left,
                    right,
                } => {
                    if feature >= importance.len()
                        || right <= i + 1
                        || right >= end
                        || !(threshold.abs() <= f32::MAX as f64
                            || (threshold == f64::INFINITY && !missing_left))
                    {
                        return Err("invalid tree split");
                    }
                    pending.push((right, end, level + 1));
                    pending.push((i + 1, right, level + 1));
                }
                Node::Leaf(values) => {
                    if i + 1 != end || !valid_prediction(values.view(), classes) {
                        return Err("invalid tree leaf");
                    }
                }
            }
        }
        if max_depth != depth {
            return Err("inconsistent tree depth");
        }
        Ok(Tree {
            nodes,
            importance,
            impurity_decrease,
            depth,
        })
    }
}

impl<'de> Deserialize<'de> for FittedDecisionTreeClassifier {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(rename = "FittedDecisionTreeClassifier", deny_unknown_fields)]
        struct State {
            tree: TreeState,
            classes: Vec<usize>,
        }
        let State { tree, classes } = State::deserialize(d)?;
        let k = class_count(&classes).map_err(D::Error::custom)?;
        let tree = tree.restore(Some(k)).map_err(D::Error::custom)?;
        Ok(Self { tree, classes })
    }
}

impl<'de> Deserialize<'de> for FittedDecisionTreeRegressor {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        TreeState::deserialize(d)?
            .restore(None)
            .map(Self)
            .map_err(D::Error::custom)
    }
}
