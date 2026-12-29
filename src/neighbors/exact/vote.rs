//! Voting on a nonempty neighborhood in increasing distance order.
use super::{ArrayViewMut1, Labels, Weights, argmax, weighted};
use crate::binary_units::{common_unit, integer, rounded_ratio};
use num_bigint::BigInt;

pub(super) fn tally(
    edges: &[(usize, f64)],
    weights: Weights,
    encoded: &Labels,
    mut votes: ArrayViewMut1<f64>,
    probabilities: bool,
) -> usize {
    for (i, w) in weighted(edges, weights) {
        votes[encoded[i]] += w;
    }
    let winner = argmax(votes.view());
    let nearest = edges[0].1;
    if weights == Weights::Distance && nearest > 0. && nearest != edges.last().unwrap().1 {
        // One division and at most n additions of nonnegative weights per
        // class. Recount if rounding could change the order of the leaders.
        // Uniform weights and zero-distance matches are integer counts.
        let best = votes[winner];
        let bound = best * (4. * f64::EPSILON * edges.len() as f64);
        if votes
            .iter()
            .enumerate()
            .any(|(j, &v)| j != winner && best - v <= bound)
        {
            return recount(edges, encoded, votes, probabilities);
        }
    }
    if probabilities {
        votes /= votes.sum();
    }
    winner
}

#[cold]
fn recount(
    edges: &[(usize, f64)],
    encoded: &Labels,
    mut votes: ArrayViewMut1<f64>,
    probabilities: bool,
) -> usize {
    // Use the same binary unit for every distance. Even the farthest
    // neighbor gets 2^128 units of weight. The accumulator width depends
    // on the range of distances, without multiplying their denominators.
    let unit = common_unit(edges.iter().map(|&(_, d)| d)).unwrap();
    let scale = integer(edges.last().unwrap().1, unit) << 128_usize;
    let mut sums = vec![BigInt::default(); votes.len()];
    for &(i, d) in edges {
        sums[encoded[i]] += &scale / integer(d, unit);
    }
    // Each division discarded strictly less than one unit. Totals whose
    // intervals overlap the maximum share first place in class ID order.
    let best = sums.iter().max().unwrap();
    let lower = best - edges.len();
    let winner = sums.iter().position(|v| v > &lower).unwrap();
    if probabilities {
        let mass = sums.iter().sum::<BigInt>();
        for (p, sum) in votes.iter_mut().zip(&sums) {
            let v = if sum > &lower { best } else { sum };
            *p = rounded_ratio(v.clone(), mass.clone(), 0).unwrap();
        }
    }
    winner
}
