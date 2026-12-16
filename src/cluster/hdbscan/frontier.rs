//! Prim's algorithm on spatial blocks of unvisited rows. Each block caches
//! its cheapest edge and an upper bound for edges that can still improve.
use super::super::agglomerative::Edge;
use crate::{Matrix, Vector, euclidean};
use ndarray::ArrayView1;

const BLOCK: usize = 32;

// The exhaustive scan reports overflow even on edges that cannot win.
// Keep that path for extreme inputs. This bound leaves a factor of four
// in the squared sum even if every coordinate has the maximum difference.
pub(super) fn can_prune(x: &Matrix) -> bool {
    let limit = (f64::MAX / x.ncols() as f64).sqrt() / 4.;
    x.iter().all(|v| v.abs() <= limit)
}

struct Block {
    bounds: Vec<(f64, f64)>,
    pending: Vec<Edge>,
    cheapest: usize,
    largest: f64,
}

// In the exhaustive scan, rows are visited in increasing ID order. Make
// the same choice even after spatial partitioning and swap_remove.
fn precedes(a: Edge, b: Edge) -> bool {
    a.2 < b.2 || (a.2 == b.2 && a.1 < b.1)
}

// A remote destination can keep a whole block in range. Stop as soon as
// this particular row's partial squared distance rules out an improvement.
// As in the box test, a subnormal sum must take the scalar recovery path.
fn bounded_distance(a: ArrayView1<'_, f64>, b: ArrayView1<'_, f64>, old: f64) -> f64 {
    let cutoff = old.next_up().powi(2);
    let mut sum = 0.;
    for (&x, &y) in a.iter().zip(b) {
        sum += (x - y).powi(2);
        if sum > cutoff && sum.is_normal() {
            return old;
        }
    }
    if sum.is_normal() {
        sum.sqrt()
    } else {
        euclidean(a, b)
    }
}

impl Block {
    fn new(x: &Matrix, rows: &[usize]) -> Self {
        let mut bounds = vec![(f64::INFINITY, f64::NEG_INFINITY); x.ncols()];
        for &i in rows {
            for ((lo, hi), &v) in bounds.iter_mut().zip(x.row(i)) {
                *lo = lo.min(v);
                *hi = hi.max(v);
            }
        }
        Self {
            bounds,
            pending: rows.iter().map(|&i| (0, i, f64::INFINITY)).collect(),
            cheapest: 0,
            largest: f64::INFINITY,
        }
    }

    fn out_of_reach(&self, row: ArrayView1<'_, f64>, radius: f64) -> bool {
        if !self.largest.is_finite() {
            return false;
        }
        if radius >= self.largest {
            return true;
        }
        // The initial box still contains all remaining rows. Accumulate
        // the distance to that box in the same order as the point norm.
        // Allow for sqrt rounding and never prune on underflowed squares.
        let cutoff = self.largest.next_up().powi(2);
        let mut lower = 0.;
        for (&v, &(lo, hi)) in row.iter().zip(&self.bounds) {
            let gap = (lo - v).max(v - hi).max(0.);
            lower += gap * gap;
            if lower > cutoff && lower.is_normal() {
                return true;
            }
        }
        false
    }

    fn relax(&mut self, x: &Matrix, core: &Vector, source: usize) -> Edge {
        let row = x.row(source);
        let radius = core[source];
        if self.out_of_reach(row, radius) {
            return self.pending[self.cheapest];
        }
        self.largest = 0.;
        let mut best = (0, usize::MAX, f64::INFINITY);
        for (slot, edge) in self.pending.iter_mut().enumerate() {
            let j = edge.1;
            let floor = radius.max(core[j]);
            if floor < edge.2 {
                let weight = floor.max(bounded_distance(row, x.row(j), edge.2));
                // A tie retains the earliest source, regardless of its ID.
                if weight < edge.2 {
                    *edge = (source, j, weight);
                }
            }
            // A target already at its own core radius has its final
            // parent. It can win this round but cannot keep a box open.
            if edge.2 > core[j] {
                self.largest = self.largest.max(edge.2);
            }
            if precedes(*edge, best) {
                self.cheapest = slot;
                best = *edge;
            }
        }
        best
    }
}

pub(super) fn tree(x: &Matrix, core: &Vector, mut order: Vec<usize>) -> Vec<Edge> {
    let mut source = 0;
    order.retain(|&id| id != source);
    let mut blocks: Vec<_> = order.chunks(BLOCK).map(|ids| Block::new(x, ids)).collect();
    let mut result = Vec::with_capacity(order.len());
    drop(order);
    while !blocks.is_empty() {
        let mut best = (0, usize::MAX, f64::INFINITY);
        let mut winner = 0;
        for (i, block) in blocks.iter_mut().enumerate() {
            let edge = block.relax(x, core, source);
            if precedes(edge, best) {
                best = edge;
                winner = i;
            }
        }
        result.push(best);
        source = best.1;
        let block = &mut blocks[winner];
        block.pending.swap_remove(block.cheapest);
        if block.pending.is_empty() {
            blocks.swap_remove(winner);
        } else {
            // The cached minimum left the block. Force one full refresh.
            block.largest = f64::INFINITY;
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cluster::agglomerative::spanning_tree;

    #[test]
    fn prim_keeps_the_same_parent_and_destination_before_sorting() {
        // Equal-weight edges can collapse to the same children after a
        // union. Compare the actual directed edges, in extraction order.
        let n = 197;
        let x = Matrix::from_shape_fn((n, 7), |(i, j)| {
            ((i * (7 + j) + j * j) % (3 + j)) as f64 / (1 + j) as f64
        });
        for core in [
            Vector::zeros(n),
            Vector::from_shape_fn(n, |i| (i % 5) as f64),
            Vector::from_elem(n, 10.),
        ] {
            let expected = spanning_tree(n, |i, j| {
                Ok(core[i].max(core[j]).max(euclidean(x.row(i), x.row(j))))
            })
            .unwrap();
            for step in [1, 71, n - 1] {
                let order = (0..n).map(|i| i * step % n).collect();
                assert_eq!(tree(&x, &core, order), expected);
            }
        }
    }
}
