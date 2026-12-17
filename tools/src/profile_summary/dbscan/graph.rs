//! Exact, unfiltered radius graph. Keep stored zeros in the input and
//! component hashes even though they contribute nothing to the distances.
use super::super::fingerprint::{compressed, hex};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::sync::LazyLock;

mod screening;
pub(super) use screening::Screen;

pub(super) const GROUPS: usize = 192;
pub(super) const ROWS: usize = 5 * GROUPS;
pub(super) const WIDTH: usize = GROUPS + 1;
pub(super) const NAMES: [&str; 3] = ["axis", "one_hot", "boundary"];
pub(super) static GRAPHS: LazyLock<[Graph; 3]> = LazyLock::new(|| NAMES.map(reconstruct));
static CHAIN: LazyLock<Graph> = LazyLock::new(|| reconstruct("chain"));

pub(super) fn layouts(gap: bool) -> impl Iterator<Item = (&'static str, &'static Graph)> {
    NAMES
        .into_iter()
        .zip(GRAPHS.iter())
        .chain(gap.then(|| ("chain", &*CHAIN)))
}

type Row = [(usize, i32); 3];

#[derive(Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub(super) struct Storage {
    pub components: String,
    pub input_bytes: usize,
    pub output_bytes: usize,
}

#[derive(Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub(super) struct Buffers {
    pub csr: Storage,
    pub dense: Storage,
}

pub(super) struct Graph {
    pub source: String,
    pub buffers: Buffers,
    pub partition: String,
    pub edges: usize,
    pub masses: Vec<i32>,
    pub clusters: usize,
    pub core: usize,
    pub noise: usize,
    pub screens: [Screen; 4],
}

fn rows(layout: &str) -> Vec<Row> {
    (0..ROWS)
        .map(|i| {
            let group = i / 5;
            let value = [0, 0, 1, 2, 5][i % 5];
            let mut row = if layout == "axis" {
                [(0, 8 * (group + 1) as i32), (1, 0), (GROUPS, value)]
            } else if layout == "chain" {
                [(group, 8), ((group + 1) % GROUPS, value), (GROUPS, 0)]
            } else {
                [
                    (group, 8),
                    ((group + 1) % GROUPS, i32::from(layout == "boundary")),
                    (GROUPS, value),
                ]
            };
            // The last group's second coordinate wraps back to column zero.
            row.sort_unstable_by_key(|&(column, _)| column);
            row
        })
        .collect()
}

fn neighbors(rows: &[Row]) -> Vec<Vec<usize>> {
    // Squared coordinates are at most 1536². Even the sum of two
    // squared norms fits in i32, including the extra reading.
    let norm: Vec<i32> = rows
        .iter()
        .map(|row| row.iter().map(|&(_, v)| v * v).sum())
        .collect();
    let mut graph: Vec<_> = (0..rows.len()).map(|i| vec![i]).collect();
    for (i, row) in rows.iter().enumerate() {
        for (j, other) in rows[..i].iter().enumerate() {
            let mut dot = 0;
            for &(col, v) in row {
                for &(k, w) in other {
                    if col == k {
                        dot += v * w;
                    }
                }
            }
            if norm[i] + norm[j] - 2 * dot <= 1 {
                graph[i].push(j);
                graph[j].push(i);
            }
        }
    }
    graph
}

fn reconstruct(layout: &str) -> Graph {
    let rows = rows(layout);
    let weights: Vec<i32> = (0..ROWS).map(|i| [1, 1, 1, -1, 3][i % 5]).collect();
    let graph = neighbors(&rows);
    let masses: Vec<i32> = graph
        .iter()
        .map(|ids| ids.iter().map(|&i| weights[i]).sum())
        .collect();
    let core: Vec<_> = (0..ROWS).filter(|&i| masses[i] >= 3).collect();
    let mut labels = vec![-1_i64; ROWS];
    let mut clusters = 0;
    for &root in &core {
        if labels[root] != -1 {
            continue;
        }
        labels[root] = clusters;
        let mut pending = vec![root];
        while let Some(i) = pending.pop() {
            for &j in &graph[i] {
                if labels[j] == -1 {
                    // A border row joins the cluster but cannot extend it.
                    labels[j] = clusters;
                    if masses[j] >= 3 {
                        pending.push(j);
                    }
                }
            }
        }
        clusters += 1;
    }

    let mut partition = Sha256::new();
    partition.update(format!("<i8:({ROWS},):"));
    for label in &labels {
        partition.update(label.to_le_bytes());
    }
    partition.update(format!("<i8:({},):", core.len()));
    for &i in &core {
        partition.update((i as i64).to_le_bytes());
    }

    let stored = |i: usize| rows[i].map(|(j, value)| (j, f64::from(value)));
    let (input_bytes, mut source) = compressed((0..ROWS).map(stored), false);
    source.update(format!("<f8:({ROWS},):"));
    for &weight in &weights {
        source.update(f64::from(weight).to_le_bytes());
    }
    let (output_bytes, csr) = compressed(core.iter().copied().map(stored), false);
    let mut dense = Sha256::new();
    dense.update(format!("<f8:({}, {WIDTH}):", core.len()));
    for &i in &core {
        let mut bytes = [0; WIDTH * 8];
        for (j, value) in stored(i) {
            bytes[j * 8..j * 8 + 8].copy_from_slice(&value.to_le_bytes());
        }
        dense.update(bytes);
    }
    Graph {
        source: hex(source),
        buffers: Buffers {
            csr: Storage {
                components: hex(csr),
                input_bytes,
                output_bytes,
            },
            dense: Storage {
                components: hex(dense),
                input_bytes: ROWS * WIDTH * 8,
                output_bytes: core.len() * WIDTH * 8,
            },
        },
        partition: hex(partition),
        edges: graph.iter().map(Vec::len).sum(),
        masses,
        clusters: clusters as usize,
        core: core.len(),
        noise: labels.iter().filter(|&&label| label == -1).count(),
        screens: screening::compare(&rows, &graph, &weights),
    }
}
