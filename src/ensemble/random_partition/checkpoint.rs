use super::{Node, Tree};

impl Tree {
    pub(in crate::ensemble) fn validate(
        &self,
        width: usize,
        samples: usize,
        depth_limit: usize,
    ) -> crate::Result<()> {
        if self.nodes.is_empty() {
            return Err("empty partition");
        }
        // Check that each subtree consumes its complete range. Neither
        // the claimed depth nor an input index controls allocation.
        let mut pending = vec![(0, self.nodes.len(), 0)];
        let mut unseen = samples;
        let mut leaves = 0;
        while let Some((i, end, depth)) = pending.pop() {
            match self.nodes[i] {
                Node::Leaf { count, id } => {
                    if end != i + 1 || count == 0 || count > unseen || id != leaves {
                        return Err("invalid partition leaf");
                    }
                    unseen -= count;
                    leaves += 1;
                }
                Node::Split {
                    feature,
                    threshold,
                    right,
                    ..
                } => {
                    if feature >= width
                        || !threshold.is_finite()
                        || depth >= depth_limit
                        || right <= i + 1
                        || right >= end
                    {
                        return Err("invalid partition split");
                    }
                    pending.push((right, end, depth + 1));
                    pending.push((i + 1, right, depth + 1));
                }
            }
        }
        if unseen != 0 || leaves != self.leaves {
            return Err("inconsistent partition size");
        }
        Ok(())
    }
}
