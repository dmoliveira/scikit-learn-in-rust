//! Numeric responses for a nonempty, distance-ordered neighborhood.
use super::{Weights, weighted};
use crate::{
    Result,
    binary_units::{integer, rounded_ratio},
    reduction::roundoff,
};
use num_bigint::BigInt;

#[derive(Default)]
struct Sum {
    high: f64,
    low: f64,
}

impl Sum {
    fn add(&mut self, x: f64) {
        let next = self.high + x;
        self.low += roundoff(self.high, x, next);
        self.high = next;
    }

    fn total(self) -> f64 {
        self.high + self.low
    }
}

pub(crate) fn neighbor_mean(
    edges: &[(usize, f64)],
    weights: Weights,
    value: impl Fn(usize) -> f64,
) -> Result<f64> {
    // In distance mode, exact matches exclude all other observations.
    let edges = if weights == Weights::Distance && edges[0].1 == 0. {
        &edges[..edges.partition_point(|&(_, d)| d == 0.)]
    } else {
        edges
    };
    let first = value(edges[0].0);
    if edges[1..].iter().all(|&(i, _)| value(i) == first) {
        return Ok(first);
    }

    // Divide once, after accumulation. Even a constant subnormal can be
    // lost if we multiply every observation by its normalized share.
    let uniform = weights == Weights::Uniform || edges[0].1 == edges[edges.len() - 1].1;
    let mut sum = Sum::default();
    let mut mass = Sum::default();
    let mut magnitude = 0.;
    for (i, w) in weighted(edges, weights) {
        let y = value(i);
        let term = y * w;
        if !uniform && (!w.is_normal() || (y != 0. && !term.is_normal())) {
            return wide_mean(edges, uniform, value);
        }
        sum.add(term);
        mass.add(w);
        magnitude += term.abs();
    }
    let numerator = sum.total();
    // A compensated sum can still lose its own correction. Unequal
    // distances also introduce first-order rounding in the products and
    // quotients; retry before cancellation amplifies that by 12 bits.
    let threshold = if uniform {
        f64::EPSILON.sqrt()
    } else {
        1. / 4096.
    };
    if numerator.is_finite() && magnitude.is_finite() && numerator.abs() >= magnitude * threshold {
        return Ok(numerator / mass.total());
    }
    wide_mean(edges, uniform, value)
}

#[cold]
fn wide_mean(edges: &[(usize, f64)], uniform: bool, value: impl Fn(usize) -> f64) -> Result<f64> {
    // Every finite f64 is an integer of fewer than 2^2098 units of 2^-1074.
    // Keep the uniform sum exact. For unequal distances, fixed-point
    // reciprocals avoid a product of denominators growing with the row
    // count. Even the largest distance gets at least 2^2110 weight units,
    // so truncation shifts a mean of finite targets by less than 2^-1084.
    const UNIT: i32 = -1074;
    let mut sum = BigInt::default();
    let mass = if uniform {
        for &(i, _) in edges {
            sum += integer(value(i), UNIT);
        }
        BigInt::from(edges.len())
    } else {
        let scale = BigInt::from(1) << (2098 + 2110_usize);
        let mut mass = BigInt::default();
        for &(i, d) in edges {
            let w = &scale / integer(d, UNIT);
            sum += integer(value(i), UNIT) * &w;
            mass += w;
        }
        mass
    };
    rounded_ratio(sum, mass, UNIT).ok_or("nonfinite neighbor average")
}
