//! Check the fitted routes as well as the flat transform before prediction.
use super::{BisectingClusters, Clusters, Matrix, Node};
use serde::{Deserialize, Deserializer, de::Error};

impl<'de> Deserialize<'de> for BisectingClusters {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(rename = "BisectingClusters", deny_unknown_fields)]
        struct Snapshot {
            leaves: Clusters,
            nodes: Vec<Node>,
            children: Matrix,
        }
        let Snapshot {
            leaves,
            nodes,
            children,
        } = Snapshot::deserialize(d)?;
        let model = Self {
            leaves,
            nodes,
            children,
        };
        if !model.valid_hierarchy() {
            return Err(D::Error::custom("invalid bisecting cluster hierarchy"));
        }
        Ok(model)
    }
}

impl BisectingClusters {
    fn valid_hierarchy(&self) -> bool {
        let (k, width) = self.centers.dim();
        // Clusters already checked k > 0. Each split creates exactly two
        // more nodes and needs at least one Lloyd iteration.
        let splits = k - 1;
        if self.iterations < splits
            || (splits == 0 && self.iterations != 0)
            || self.nodes.len() != 2 * splits + 1
            || self.children.dim() != (2 * splits, width)
            || self.children.iter().any(|v| !v.is_finite())
        {
            return false;
        }
        // Children are appended in pairs. Check that every pair has one
        // parent and that leaves, in left-to-right order, reproduce the
        // exact centers used by transform. Avoid recursion on deep trees.
        let mut claimed = vec![false; splits];
        let mut pending = vec![0];
        let mut label = 0;
        while let Some(id) = pending.pop() {
            match self.nodes[id] {
                Node::Split(left) => {
                    if left <= id
                        || left >= self.children.nrows()
                        || left.is_multiple_of(2)
                        || std::mem::replace(&mut claimed[left / 2], true)
                    {
                        return false;
                    }
                    pending.extend([left + 1, left]);
                }
                Node::Leaf(j) => {
                    if j != label
                        || j >= k
                        || (id != 0 && self.centers.row(j) != self.children.row(id - 1))
                    {
                        return false;
                    }
                    label += 1;
                }
            }
        }
        label == k
    }
}
