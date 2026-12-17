//! Rank all distinct training midpoints without rounding a target sum.
use super::archive::Row;
use anyhow::{Result, ensure};
use num_rational::BigRational as Exact;
use serde::Serialize;

#[derive(Debug, PartialEq, Serialize)]
pub(super) struct Ties {
    pub candidates: usize,
    pub optima: usize,
}

pub(super) fn check(
    x: &[Row],
    y: &[f64],
    weights: &[u32],
    rows: &[usize],
    cuts: [(usize, f64); 2],
) -> Result<Ties> {
    let mut samples: Vec<_> = rows
        .iter()
        .map(|&i| {
            let mass = Exact::from_integer(weights[i].into());
            let sum = Exact::from_float(y[i]).unwrap() * &mass;
            (i, mass, sum)
        })
        .collect();
    let total: Exact = samples.iter().map(|s| &s.1).sum();
    let sum: Exact = samples.iter().map(|s| &s.2).sum();
    let mut candidates = 0;
    let mut best = Exact::default();
    let mut winners = Vec::new();
    for j in 0..8 {
        samples.sort_unstable_by(|a, b| x[a.0][j].total_cmp(&x[b.0][j]));
        let (mut left, mut mass) = (Exact::default(), Exact::default());
        for pair in samples.windows(2) {
            left += &pair[0].2;
            mass += &pair[0].1;
            let (a, b) = (x[pair[0].0][j], x[pair[1].0][j]);
            if a == b {
                continue;
            }
            candidates += 1;
            // CART reduction times the fixed parent mass. Complementing
            // a split negates the difference but preserves its square.
            let difference = &total * &left - &mass * &sum;
            let gain = difference.pow(2) / (&mass * (&total - &mass));
            if gain > best {
                winners.clear();
                best = gain;
            } else if gain < best {
                continue;
            }
            winners.push((j, a.midpoint(b)));
        }
    }
    ensure!(
        cuts.iter().all(|c| winners.contains(c)),
        "changed cut is not an exact optimum"
    );
    Ok(Ties {
        candidates,
        optima: winners.len(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nearly_constant_targets_still_have_a_unique_best_partition() -> Result<()> {
        // All three targets round to the same binary32 value. Columns
        // zero and one can isolate the high target on opposite sides.
        let mut x = [[0.; 8]; 3];
        for (i, row) in x.iter_mut().enumerate() {
            row[0] = i as f64;
            row[1] = 2. - row[0];
        }
        let test = |cut| {
            check(
                &x,
                &[1., 1., 1_f64.next_up()],
                &[3, 3, 2],
                &[0, 1, 2],
                [(0, 1.5), cut],
            )
        };
        assert_eq!(
            test((1, 0.5))?,
            Ties {
                candidates: 4,
                optima: 2
            }
        );
        assert!(test((1, 1.5)).is_err());
        Ok(())
    }
}
