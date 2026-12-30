use crate::{Matrix, Result, Vector, array_all, check_shape, csr::CsrMatrix};
use rand::{Rng, RngCore, rngs::StdRng, seq::SliceRandom};

#[cfg(feature = "serde")]
mod checkpoint;

pub(super) fn check_missing(x: &Matrix, width: usize) -> Result<()> {
    check_shape(x, width)?;
    if !array_all(x.view(), |v| !v.is_infinite()) {
        return Err("X must not contain infinity");
    }
    Ok(())
}

// A split needs a single coordinate, including implicit zeros. In particular
// do not filter the feature draws down to stored columns: doing so changes
// the random stream, even when the dropped columns never produce a split.
pub(super) trait Table {
    fn dimensions(&self) -> (usize, usize);
    fn at(&self, i: usize, j: usize) -> f64;
    fn validate(&self, width: usize) -> Result<()>;
    // An empty column still consumes its feature draw. Only the scan
    // can be skipped, before testing thresholds or drawing a NaN route.
    fn empty_column(&self, _feature: usize) -> bool {
        false
    }
}

impl Table for Matrix {
    fn dimensions(&self) -> (usize, usize) {
        self.dim()
    }
    fn at(&self, i: usize, j: usize) -> f64 {
        self[[i, j]]
    }
    fn validate(&self, width: usize) -> Result<()> {
        check_missing(self, width)
    }
}

impl<const ALLOW_NAN: bool> Table for CsrMatrix<ALLOW_NAN> {
    fn dimensions(&self) -> (usize, usize) {
        self.shape()
    }
    fn at(&self, i: usize, j: usize) -> f64 {
        self.value(i, j)
    }
    fn validate(&self, width: usize) -> Result<()> {
        // Construction checked nonempty shape, row indices and infinities.
        if self.shape().1 != width {
            return Err("expected matching feature count");
        }
        Ok(())
    }
}

// None means there was no missing reading at this node. In that case
// only the completed partition tells us which child has more rows.
struct Cut {
    feature: usize,
    threshold: f64,
    missing_left: Option<bool>,
}

#[derive(Clone, Copy)]
pub(super) struct LeafLimits<'a> {
    pub min_split: usize,
    pub min_leaf: usize,
    pub min_weight: f64,
    pub weights: Option<&'a Vector>,
}

impl LeafLimits<'_> {
    pub const UNRESTRICTED: Self = Self {
        min_split: 2,
        min_leaf: 1,
        min_weight: 0.,
        weights: None,
    };

    // Grow on positive weights, but route every row in build() so that the
    // saved leaf counts still partition the original training population.
    fn candidates<'a>(&self, rows: &'a [usize], active: &'a mut Vec<usize>) -> Option<&'a [usize]> {
        let rows = if let Some(w) = self.weights {
            active.clear();
            active.extend(rows.iter().copied().filter(|&i| w[i] > 0.));
            active.as_slice()
        } else {
            rows
        };
        (rows.len() >= self.min_split && rows.len() / 2 >= self.min_leaf).then_some(rows)
    }

    fn accepts(&self, x: &impl Table, rows: &[usize], cut: &Cut) -> bool {
        if self.min_leaf == 1 && self.min_weight == 0. {
            return true;
        }
        let mut counts = [0; 2];
        let mut mass = [0.; 2];
        for &i in rows {
            let left = goes_left(
                x.at(i, cut.feature),
                cut.threshold,
                cut.missing_left.unwrap_or(false),
            );
            let side = usize::from(left);
            counts[side] += 1;
            // Summing the two children independently preserves tiny weights
            // that would disappear when subtracting from the parent.
            mass[side] += self.weights.map_or(1., |w| w[i]);
        }
        counts.into_iter().all(|n| n >= self.min_leaf)
            && mass.into_iter().all(|w| w >= self.min_weight)
    }
}

// In the shuffled search, retry a rounded upper endpoint at the minimum.
// The historical Python sampler instead rejects the cut and draws again.
#[derive(Clone, Copy)]
enum Draw {
    Shuffled,
    WithReplacement,
}

fn replacement_threshold(min: f64, max: f64, rng: &mut StdRng) -> f64 {
    let u = rng.next_u64() as f64 / u64::MAX as f64;
    let span = max - min;
    if span.is_infinite() {
        // The finite endpoints have opposite signs. Their weighted sum
        // stays in range without consuming another random draw.
        min * (1. - u) + max * u
    } else {
        // Preserve the rounding of existing seeded partitions.
        min + u * span
    }
}

fn isolation_cut(
    x: &impl Table,
    rows: &[usize],
    feature: usize,
    rng: &mut StdRng,
    draw: Draw,
) -> Option<Cut> {
    if x.empty_column(feature) {
        return None;
    }
    let mut min = f64::INFINITY;
    let mut max = f64::NEG_INFINITY;
    let mut missing = false;
    for &i in rows {
        let value = x.at(i, feature);
        min = min.min(value);
        max = max.max(value);
        missing |= value.is_nan();
    }
    if min > max || (min == max && !missing) {
        return None;
    }
    let missing_left = missing.then(|| rng.random());
    // With one observed value, only a right-going NaN can create two
    // nonempty children at this threshold.
    if min == max && missing_left == Some(true) {
        return None;
    }
    let threshold = match draw {
        Draw::Shuffled => {
            let u: f64 = rng.random();
            let t = min * (1. - u) + max * u;
            if t >= min && t < max { t } else { min }
        }
        Draw::WithReplacement => {
            let t = replacement_threshold(min, max, rng);
            if !t.is_finite() || t < min || (t >= max && missing_left != Some(false)) {
                return None;
            }
            t
        }
    };
    Some(Cut {
        feature,
        threshold,
        missing_left,
    })
}

fn goes_left(v: f64, threshold: f64, missing_left: bool) -> bool {
    if v.is_nan() {
        missing_left
    } else {
        v <= threshold
    }
}

#[derive(Clone)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(deny_unknown_fields)
)]
pub(super) enum Node {
    Leaf {
        count: usize,
        id: usize,
    },
    Split {
        feature: usize,
        threshold: f64,
        missing_left: bool,
        right: usize,
    },
}

#[derive(Clone)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(deny_unknown_fields)
)]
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
    pub fn fit(
        x: &impl Table,
        rows: Vec<usize>,
        max_depth: usize,
        rng: &mut StdRng,
        features: &mut Vec<usize>,
        subset: Option<&[usize]>,
        limits: LeafLimits<'_>,
    ) -> Self {
        let width = x.dimensions().1;
        let mut active = Vec::new();
        Self::build(x, rows, |rows, depth| {
            // The original seeded stream includes a shuffle even at a leaf.
            features.clear();
            if let Some(ids) = subset {
                features.extend_from_slice(ids);
            } else {
                features.extend(0..width);
            }
            features.shuffle(rng);
            if depth >= max_depth {
                return None;
            }
            let rows = limits.candidates(rows, &mut active)?;
            features
                .iter()
                .filter_map(|&j| isolation_cut(x, rows, j, rng, Draw::Shuffled))
                .find(|cut| limits.accepts(x, rows, cut))
        })
    }

    pub fn bootstrap(
        x: &impl Table,
        size: usize,
        max_depth: usize,
        rng: &mut StdRng,
        subset: Option<&[usize]>,
    ) -> Self {
        let (n, p) = x.dimensions();
        let width = subset.map_or(p, <[usize]>::len);
        let rows = (0..size).map(|_| rng.next_u64() as usize % n).collect();
        Self::build(x, rows, |rows, depth| {
            if depth >= max_depth || rows.len() < 2 {
                return None;
            }
            (0..2 * width).find_map(|_| {
                let j = rng.next_u64() as usize % width;
                let j = subset.map_or(j, |ids| ids[j]);
                isolation_cut(x, rows, j, rng, Draw::WithReplacement)
            })
        })
    }

    /// Preserve the Python binding's ferrolearn-tree 0.5 draw order, including
    /// repeated constant features and thresholds that fail to split the rows.
    pub fn with_replacement(
        x: &impl Table,
        max_depth: usize,
        limits: LeafLimits<'_>,
        rng: &mut StdRng,
    ) -> Self {
        let (n, width) = x.dimensions();
        let mut active = Vec::new();
        Self::build(x, (0..n).collect(), |rows, depth| {
            if depth >= max_depth {
                return None;
            }
            let rows = limits.candidates(rows, &mut active)?;
            for _ in 0..2 * width {
                let feature = rng.next_u64() as usize % width;
                if x.empty_column(feature) {
                    continue;
                }
                // The first value initializes both bounds. A leading NaN
                // therefore consumes a draw but cannot produce a valid cut.
                let first = x.at(rows[0], feature);
                let (mut min, mut max, mut missing) = (first, first, false);
                for &i in &rows[1..] {
                    let v = x.at(i, feature);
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
                let threshold = replacement_threshold(min, max, rng);
                // NaNs always route right. Without one we need a value
                // strictly above the cut, even after rounding.
                if min <= threshold && (threshold < max || missing) {
                    let cut = Cut {
                        feature,
                        threshold: threshold.min(f64::MAX),
                        missing_left: Some(false),
                    };
                    if limits.accepts(x, rows, &cut) {
                        return Some(cut);
                    }
                }
            }
            None
        })
    }

    // Keep a single stable row permutation and scratch buffer, even for
    // unbounded depth. A split's left child is next in preorder; fill its
    // right index when the entire left subtree has been emitted.
    fn build(
        x: &impl Table,
        mut rows: Vec<usize>,
        mut choose: impl FnMut(&[usize], usize) -> Option<Cut>,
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
            if let Some(Cut {
                feature,
                threshold,
                missing_left,
            }) = choose(rows, depth)
            {
                scratch.clear();
                let mut mid = 0;
                for i in 0..rows.len() {
                    let row = rows[i];
                    if goes_left(x.at(row, feature), threshold, missing_left.unwrap_or(false)) {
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
                    missing_left: missing_left.unwrap_or(left.len() > right.len()),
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

    // Only isolation trees have a logarithmic depth bound. Each level
    // exchanges the row and scratch slices; siblings use disjoint ranges.
    pub(super) fn isolation_leaves(
        &self,
        x: &impl Table,
        node: usize,
        depth: usize,
        rows: &mut [usize],
        scratch: &mut [usize],
        visit: &mut impl FnMut(usize, usize, &[usize]),
    ) {
        match self.nodes[node] {
            Node::Leaf { count, .. } => visit(depth, count, rows),
            Node::Split {
                feature,
                threshold,
                missing_left,
                right,
            } => {
                // Write to both free ends, then retain only the selected
                // copy. The final row has just one free slot.
                let (mut lo, mut hi) = (0, rows.len());
                for &i in rows.iter() {
                    let left = goes_left(x.at(i, feature), threshold, missing_left);
                    scratch[lo] = i;
                    scratch[hi - 1] = i;
                    lo += usize::from(left);
                    hi -= usize::from(!left);
                }
                if lo > 0 {
                    self.isolation_leaves(
                        x,
                        node + 1,
                        depth + 1,
                        &mut scratch[..lo],
                        &mut rows[..lo],
                        visit,
                    );
                }
                if hi < rows.len() {
                    self.isolation_leaves(
                        x,
                        right,
                        depth + 1,
                        &mut scratch[hi..],
                        &mut rows[hi..],
                        visit,
                    );
                }
            }
        }
    }

    pub fn apply(&self, x: &impl Table, row: usize) -> Hit {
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
                    missing_left,
                    right,
                } => {
                    index = if goes_left(x.at(row, feature), threshold, missing_left) {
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
