use crate::Matrix;
use rand::{Rng, RngCore, rngs::StdRng, seq::SliceRandom};

pub(super) enum Node {
    Leaf {
        count: usize,
        id: usize,
    },
    Split {
        feature: usize,
        threshold: f64,
        right: usize,
    },
}

pub(super) struct Tree {
    nodes: Vec<Node>,
    pub leaves: usize,
}

pub(super) struct Hit {
    pub rank: usize,
    pub node: usize,
    pub depth: usize,
    pub count: usize,
}

impl Tree {
    pub fn fit(x: &Matrix, rows: Vec<usize>, max_depth: usize, rng: &mut StdRng) -> Self {
        let mut features = Vec::with_capacity(x.ncols());
        Self::build(x, rows, |rows, depth| {
            // The original seeded stream includes a shuffle even at a leaf.
            features.clear();
            features.extend(0..x.ncols());
            features.shuffle(rng);
            if depth >= max_depth || rows.len() < 2 {
                return None;
            }
            for &feature in &features {
                let (min, max) = rows
                    .iter()
                    .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &i| {
                        (a.min(x[[i, feature]]), b.max(x[[i, feature]]))
                    });
                if min >= max {
                    continue;
                }
                let u: f64 = rng.random();
                let mut threshold = min * (1. - u) + max * u;
                // Rounding can put a threshold at the upper endpoint.
                if threshold >= max || threshold < min || !threshold.is_finite() {
                    threshold = min;
                }
                return Some((feature, threshold));
            }
            None
        })
    }

    /// Preserve the Python binding's ferrolearn-tree 0.5 draw order, including
    /// repeated constant features and thresholds that fail to split the rows.
    pub fn with_replacement(
        x: &Matrix,
        max_depth: usize,
        min_samples_split: usize,
        rng: &mut StdRng,
    ) -> Self {
        Self::build(x, (0..x.nrows()).collect(), |rows, depth| {
            if depth >= max_depth || rows.len() < min_samples_split {
                return None;
            }
            for _ in 0..2 * x.ncols() {
                let feature = rng.next_u64() as usize % x.ncols();
                // The first value initializes both bounds. A leading NaN
                // therefore consumes a draw but cannot produce a valid cut.
                let first = x[[rows[0], feature]];
                let (mut min, mut max, mut missing) = (first, first, false);
                for &i in &rows[1..] {
                    let v = x[[i, feature]];
                    if v < min {
                        min = v;
                    }
                    if v > max {
                        max = v;
                    }
                    missing |= v.is_nan();
                }
                if min >= max {
                    continue;
                }
                let u = rng.next_u64() as f64 / u64::MAX as f64;
                let threshold = min + u * (max - min);
                // NaNs always route right. Without one we need a value
                // strictly above the cut, even after rounding.
                if min <= threshold && (threshold < max || missing) {
                    return Some((feature, threshold.min(f64::MAX)));
                }
            }
            None
        })
    }

    // Keep a single stable row permutation and scratch buffer, even for
    // unbounded depth. A split's left child is next in preorder; fill its
    // right index when the entire left subtree has been emitted.
    fn build(
        x: &Matrix,
        mut rows: Vec<usize>,
        mut choose: impl FnMut(&[usize], usize) -> Option<(usize, f64)>,
    ) -> Self {
        let mut nodes = Vec::new();
        let mut leaves = 0;
        let mut scratch = Vec::with_capacity(rows.len());
        let mut pending = vec![(rows.as_mut_slice(), 0, None::<usize>)];
        while let Some((rows, depth, parent)) = pending.pop() {
            let index = nodes.len();
            if let Some(parent) = parent {
                let Node::Split { right, .. } = &mut nodes[parent] else {
                    unreachable!()
                };
                *right = index;
            }
            if let Some((feature, threshold)) = choose(rows, depth) {
                scratch.clear();
                let mut mid = 0;
                for i in 0..rows.len() {
                    let row = rows[i];
                    if x[[row, feature]] <= threshold {
                        rows[mid] = row;
                        mid += 1;
                    } else {
                        scratch.push(row);
                    }
                }
                debug_assert!(mid > 0 && mid < rows.len());
                let (left, right) = rows.split_at_mut(mid);
                right.copy_from_slice(&scratch);
                nodes.push(Node::Split {
                    feature,
                    threshold,
                    right: 0,
                });
                pending.push((right, depth + 1, Some(index)));
                pending.push((left, depth + 1, None));
            } else {
                nodes.push(Node::Leaf {
                    count: rows.len(),
                    id: leaves,
                });
                leaves += 1;
            }
        }
        Self { nodes, leaves }
    }

    pub fn leaf_nodes(&self) -> impl Iterator<Item = usize> + '_ {
        self.nodes
            .iter()
            .enumerate()
            .filter_map(|(i, node)| matches!(node, Node::Leaf { .. }).then_some(i))
    }

    pub fn apply(&self, x: &Matrix, row: usize) -> Hit {
        let (mut index, mut depth) = (0, 0);
        loop {
            match self.nodes[index] {
                Node::Leaf { count, id } => {
                    return Hit {
                        rank: id,
                        node: index,
                        depth,
                        count,
                    };
                }
                Node::Split {
                    feature,
                    threshold,
                    right,
                } => {
                    index = if x[[row, feature]] <= threshold {
                        index + 1
                    } else {
                        right
                    };
                    depth += 1;
                }
            }
        }
    }
}
