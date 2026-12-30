//! Fixed-alpha cost-complexity pruning during depth-first construction.
//! A completed subtree occupies the tail of the flat tree. Replacing it
//! with a leaf leaves every earlier index valid, including its parent's
//! right child. Only ancestors still on the path need a fallback prediction.
use super::{Node, Tree, Vector};

#[derive(Default)]
struct Subtree {
    gain: f64,
    depth: usize,
}

struct Parent {
    id: usize,
    prediction: Vector,
    left: Option<Subtree>,
    first_gain: usize,
}

pub(super) struct Pruner {
    alpha: f64,
    mass: f64,
    path: Vec<Parent>,
    // Roll back gains in the same order as nodes. Subtracting from the
    // running importances could lose a small gain on a retained split.
    gains: Vec<(usize, f64)>,
}

impl Pruner {
    pub fn new(alpha: f64, mass: f64) -> Self {
        Self {
            alpha,
            mass,
            path: Vec::new(),
            gains: Vec::new(),
        }
    }

    pub fn split(&mut self, id: usize, prediction: Vector, feature: usize, gain: f64) {
        self.path.push(Parent {
            id,
            prediction,
            left: None,
            first_gain: self.gains.len(),
        });
        self.gains.push((feature, gain.max(0.)));
    }

    pub fn finish_leaf(&mut self, tree: &mut Tree) {
        let mut current = Subtree::default();
        while let Some(parent) = self.path.last_mut() {
            let Some(left) = parent.left.take() else {
                parent.left = Some(current);
                return;
            };
            // Each child already minimizes loss / mass + alpha * leaves.
            // Each retained split saves its gain and costs one extra leaf.
            // Summing these gains preserves tiny class improvements that
            // would disappear in parent loss minus total leaf loss.
            let parent = self.path.pop().unwrap();
            let gain = self.gains[parent.first_gain].1 + left.gain + current.gain;
            let extra = (self.gains.len() - parent.first_gain) as f64;
            let improvement = gain / self.mass;
            let cost = if improvement.is_infinite() {
                (gain / extra) / self.mass
            } else {
                improvement / extra
            };
            if cost <= self.alpha {
                tree.nodes.truncate(parent.id);
                tree.nodes.push(Node::Leaf(parent.prediction));
                self.gains.truncate(parent.first_gain);
                current = Subtree::default();
            } else {
                current = Subtree {
                    gain,
                    depth: 1 + left.depth.max(current.depth),
                };
            }
        }
        tree.depth = current.depth;
    }

    pub fn finish(self, tree: &mut Tree) {
        debug_assert!(self.path.is_empty());
        debug_assert_eq!(tree.nodes.len(), 2 * self.gains.len() + 1);
        if tree.nodes.len() < tree.nodes.capacity() / 2 {
            tree.nodes.shrink_to_fit();
        }
        for (feature, gain) in self.gains {
            tree.importance[feature] += gain;
        }
    }
}
