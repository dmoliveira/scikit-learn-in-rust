//! Check the flat, depth-first layout before prediction can follow any indices.
use super::{
    FittedDecisionTreeClassifier, FittedDecisionTreeRegressor, MultiTreeClassifier,
    MultiTreeRegressor, Node, Tree,
};
use crate::Vector;
use ndarray::{ArrayView1, Axis, Slice};
use serde::{Deserialize, Deserializer, de::Error};

pub(crate) fn class_count(classes: &[usize]) -> crate::Result<usize> {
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
pub(crate) struct TreeState {
    nodes: Vec<Node>,
    importance: Vector,
    impurity_decrease: f64,
    depth: usize,
}

impl TreeState {
    pub(crate) fn restore(self, classes: Option<usize>) -> crate::Result<Tree> {
        self.restore_with(|row| valid_prediction(row, classes))
    }
    pub(super) fn restore_with(
        self,
        valid: impl Fn(ArrayView1<'_, f64>) -> bool,
    ) -> crate::Result<Tree> {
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
                    if i + 1 != end || !valid(values.view()) {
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

pub(super) fn class_width(classes: &[Vec<usize>]) -> crate::Result<usize> {
    if classes.is_empty() {
        return Err("expected at least one output");
    }
    classes.iter().try_fold(0usize, |width, names| {
        width
            .checked_add(class_count(names)?)
            .ok_or("too many tree classes")
    })
}

pub(super) fn valid_votes(row: ArrayView1<'_, f64>, classes: &[Vec<usize>], width: usize) -> bool {
    let mut start = 0;
    row.len() == width
        && classes.iter().all(|names| {
            let end = start + names.len();
            let votes = row.slice_axis(Axis(0), Slice::from(start..end));
            start = end;
            valid_prediction(votes, Some(names.len()))
        })
}

impl<'de> Deserialize<'de> for MultiTreeClassifier {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(rename = "MultiTreeClassifier", deny_unknown_fields)]
        struct State {
            tree: TreeState,
            classes: Vec<Vec<usize>>,
        }
        let State { tree, classes } = State::deserialize(d)?;
        let width = class_width(&classes).map_err(D::Error::custom)?;
        let tree = tree
            .restore_with(|row| valid_votes(row, &classes, width))
            .map_err(D::Error::custom)?;
        Ok(Self { tree, classes })
    }
}

impl<'de> Deserialize<'de> for MultiTreeRegressor {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(rename = "MultiTreeRegressor", deny_unknown_fields)]
        struct State {
            tree: TreeState,
            outputs: usize,
        }
        let State { tree, outputs } = State::deserialize(d)?;
        let tree = tree
            .restore_with(|row| {
                outputs > 0 && row.len() == outputs && row.iter().all(|v| v.is_finite())
            })
            .map_err(D::Error::custom)?;
        Ok(Self { tree, outputs })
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
