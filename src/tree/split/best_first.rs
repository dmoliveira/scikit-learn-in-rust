//! With a leaf limit, each split competes with all other available cuts.
//! Evaluate it once and keep only its disjoint slice of the row permutation.
use super::{Builder, Objective, Result, Search, Split, Vector};
use std::{cmp::Ordering, collections::BinaryHeap};

struct Candidate<'a> {
    id: usize,
    depth: usize,
    rows: &'a mut [usize],
    split: Split,
}

// The gain already includes the node weight. As in histogram boosting,
// earlier candidates win ties. The common root mass need not be divided out.
impl Ord for Candidate<'_> {
    fn cmp(&self, other: &Self) -> Ordering {
        self.split
            .gain
            .total_cmp(&other.split.gain)
            .then(other.id.cmp(&self.id))
    }
}
impl PartialOrd for Candidate<'_> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl PartialEq for Candidate<'_> {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other).is_eq()
    }
}
impl Eq for Candidate<'_> {}

struct Branch {
    prediction: Vector,
    // The two children are allocated together when this cut wins.
    children: Option<(Split, usize)>,
}

pub(super) fn grow(
    search: &mut Search<'_, impl Objective>,
    builder: &mut Builder,
    rows: &mut [usize],
    limit: usize,
) -> Result<()> {
    let mut nodes = Vec::new();
    let mut pending = BinaryHeap::new();
    // Bound storage by reachable nodes, even when the limit is usize::MAX.
    let mut children = vec![rows];
    let mut depth = 0;
    for leaves in 1..=limit {
        for rows in children.drain(..) {
            let (stats, split) = search.evaluate(rows, depth, 0, leaves < limit)?;
            if let Some(split) = split {
                pending.push(Candidate {
                    id: nodes.len(),
                    depth,
                    rows,
                    split,
                });
            }
            nodes.push(Branch {
                prediction: search.y.prediction(stats),
                children: None,
            });
        }
        if leaves == limit {
            break;
        }
        let Some(winner) = pending.pop() else { break };
        let (left, right) = search.partition(winner.rows, &winner.split)?;
        let first = nodes.len();
        let branch = &mut nodes[winner.id];
        branch.children = Some((winner.split, first));
        if builder.pruning.is_none() {
            branch.prediction = Vector::default(0);
        }
        depth = winner.depth + 1;
        children.extend([left, right]);
    }

    // The heap order is temporary. Store final node IDs in traversal order
    // so prediction, checkpoint validation and pruning share one convention.
    let mut stack = vec![(0usize, 0, None)];
    while let Some((i, depth, parent)) = stack.pop() {
        let node = &mut nodes[i];
        let children = node.children.take();
        let split = children.as_ref().map(|(s, _)| s);
        let id = builder.push(parent, depth, split, || {
            std::mem::take(&mut node.prediction)
        });
        if let Some((_, left)) = children {
            stack.push((left + 1, depth + 1, Some(id)));
            stack.push((left, depth + 1, None));
        }
    }
    Ok(())
}
