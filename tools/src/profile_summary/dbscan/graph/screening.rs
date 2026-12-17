//! Count possible ordered pairs and then check the cuts against the
//! independently reconstructed graph, including the inhibitory neighbors.
use super::{Row, WIDTH};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Default)]
pub(in super::super) struct Screen {
    pub pairs: usize,
    pub lost: usize,
    pub changed: usize,
}

fn value(row: &Row, col: usize) -> i32 {
    row.iter().find(|&&(j, _)| j == col).map_or(0, |&(_, v)| v)
}

pub(super) fn compare(rows: &[Row], graph: &[Vec<usize>], weights: &[i32]) -> [Screen; 4] {
    // Scan every coordinate, including absent zeros. On these integer
    // fixtures the widest column is the last one tied for maximum range.
    let columns: Vec<BTreeSet<_>> = (0..WIDTH)
        .map(|j| rows.iter().map(|row| value(row, j)).collect())
        .collect();
    let axis = (0..WIDTH)
        .max_by_key(|&j| columns[j].last().unwrap() - columns[j].first().unwrap())
        .unwrap();
    let projected: Vec<_> = rows.iter().map(|row| value(row, axis)).collect();
    let cuts: Vec<_> = columns
        .iter()
        .map(|column| {
            let magnitudes = column.iter().map(|v| v.abs());
            let inner = magnitudes.clone().filter(|&v| v <= 1).max();
            let outer = magnitudes.filter(|&v| v > 1).min();
            match (inner, outer) {
                // Projection only, zero-only, strict gap, and the
                // deliberately unsafe rule that also cuts at equality.
                (Some(a), Some(b)) => [false, a == 0, b - a > 1, b - a >= 1],
                _ => [false; 4],
            }
        })
        .collect();
    std::array::from_fn(|rule| {
        let keys: Vec<_> = rows
            .iter()
            .map(|row| {
                row.iter()
                    .find(|&&(j, v)| cuts[j][rule] && v.abs() > 1)
                    .map(|&(j, _)| j)
            })
            .collect();
        let mut counts = BTreeMap::new();
        for (&key, &v) in keys.iter().zip(&projected) {
            *counts.entry((key, v)).or_insert(0_usize) += 1;
        }
        let mut result = Screen::default();
        for (&(key, v), &n) in &counts {
            for x in v - 1..=v + 1 {
                result.pairs += n * counts.get(&(key, x)).copied().unwrap_or(0);
            }
        }
        for (i, neighbors) in graph.iter().enumerate() {
            let (mut full, mut kept) = (0, 0);
            for &j in neighbors {
                full += weights[j];
                if keys[i] == keys[j] && (projected[i] - projected[j]).abs() <= 1 {
                    kept += weights[j];
                } else {
                    result.lost += 1;
                }
            }
            result.changed += usize::from((full >= 3) != (kept >= 3));
        }
        result
    })
}
