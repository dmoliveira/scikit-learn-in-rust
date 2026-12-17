//! Replay seed 42 on the exact training split. Match nodes by the set of
//! training rows reaching them, independently of child order or node IDs.
mod archive;
mod report;
#[cfg(test)]
mod tests;
mod ties;

use anyhow::{Context, Result, ensure};
use archive::{Capture, Housing, Node, TEST, TREES};
use clap::Parser;
use serde::Serialize;
use sklearn_bench::builds::hash_values;
use std::{collections::BTreeMap, env, path::Path};

const ROOT: &str = "docs/research/curves-e3e5f13";

#[derive(Parser)]
#[command(
    name = "cargo xtask forest-replay",
    about = "Verify the archived housing trees and follow a test row across two hosts."
)]
struct Args {
    /// Zero-based held-out row, from 0 to 1999.
    #[arg(default_value_t = 1)]
    query: usize,
}

struct Group {
    path: String,
    split: Option<(usize, f64)>,
    queries: Vec<usize>,
}

struct Replay {
    groups: BTreeMap<Vec<usize>, Group>,
    votes: Vec<f64>,
}

fn partition(rows: &[usize], x: &[archive::Row], cut: (usize, f64)) -> (Vec<usize>, Vec<usize>) {
    rows.iter().copied().partition(|&i| x[i][cut.0] <= cut.1)
}

fn replay(nodes: &[Node], weights: &[u32], data: &Housing) -> Result<Replay> {
    let train: Vec<_> = (0..weights.len()).filter(|&i| weights[i] > 0).collect();
    let mut stack = vec![(
        0,
        String::new(),
        train,
        (0..data.q.len()).collect::<Vec<_>>(),
    )];
    let mut visited = vec![false; nodes.len()];
    let mut votes = vec![0.; data.q.len()];
    let mut groups = BTreeMap::new();
    while let Some((id, path, rows, queries)) = stack.pop() {
        let node = nodes.get(id).context("missing child")?;
        ensure!(
            !visited[id] && path.len() <= 10 && !rows.is_empty(),
            "invalid partition at {path}"
        );
        visited[id] = true;
        let mut sum = 0.;
        let mut mass = 0.;
        for &i in &rows {
            let w = f64::from(weights[i]);
            sum += w * data.y[i];
            mass += w;
        }
        ensure!(
            (sum / mass - node.value).abs() < 1e-10,
            "wrong training mean at {path}"
        );
        if let Some(cut) = node.split {
            let (left, right) = partition(&rows, &data.x, cut);
            let (a, b) = partition(&queries, &data.q, cut);
            stack.push((node.children[0], format!("{path}L"), left, a));
            stack.push((node.children[1], format!("{path}R"), right, b));
        } else {
            for &i in &queries {
                votes[i] = node.value;
            }
        }
        let group = Group {
            path,
            split: node.split,
            queries,
        };
        ensure!(
            groups.insert(rows, group).is_none(),
            "duplicate training group"
        );
    }
    ensure!(visited.into_iter().all(|v| v), "unreachable nodes");
    Ok(Replay { groups, votes })
}

#[derive(Serialize)]
struct Change {
    tree: usize,
    paths: [String; 2],
    train: usize,
    queries: usize,
    cuts: [(usize, f64); 2],
    exact: ties::Ties,
    nested: bool,
    reversed_children: bool,
    switched: Vec<usize>,
    #[serde(skip)]
    sample: Vec<(usize, u32)>,
}

fn changes(
    tree: usize,
    data: &Housing,
    weights: &[u32],
    a: &Replay,
    b: &Replay,
) -> Result<Vec<Change>> {
    ensure!(
        a.groups.keys().eq(b.groups.keys()),
        "different training groups in tree {tree}"
    );
    let mut changed = Vec::new();
    for (rows, left) in &a.groups {
        let right = &b.groups[rows];
        if left.split == right.split {
            continue;
        }
        let cuts = [
            left.split.context("Linux stopped early")?,
            right.split.context("macOS stopped early")?,
        ];
        let different =
            |x: &archive::Row| (x[cuts[0].0] <= cuts[0].1) != (x[cuts[1].0] <= cuts[1].1);
        let flipped = different(&data.x[rows[0]]);
        ensure!(
            rows.iter().all(|&i| different(&data.x[i]) == flipped),
            "unmatched child sets"
        );
        // A query which already diverged at an ancestor cannot appear in
        // both lists. Rejoining on training membership keeps nested changes.
        let common: Vec<_> = left
            .queries
            .iter()
            .copied()
            .filter(|i| right.queries.binary_search(i).is_ok())
            .collect();
        changed.push(Change {
            tree,
            paths: [left.path.clone(), right.path.clone()],
            train: rows.len(),
            queries: common.len(),
            cuts,
            exact: ties::check(&data.x, &data.y, weights, rows, cuts)?,
            reversed_children: flipped,
            switched: common
                .into_iter()
                .filter(|&i| different(&data.q[i]) != flipped)
                .collect(),
            nested: false,
            sample: rows.iter().take(6).map(|&i| (i, weights[i])).collect(),
        });
    }
    changed.sort_by(|a, b| a.paths[0].cmp(&b.paths[0]));
    for i in 0..changed.len() {
        changed[i].nested = changed[..i]
            .iter()
            .any(|parent| changed[i].paths[0].starts_with(&parent.paths[0]));
    }
    Ok(changed)
}

fn rmse(a: &[f64], b: &[f64]) -> f64 {
    (a.iter().zip(b).map(|(u, v)| (u - v).powi(2)).sum::<f64>() / a.len() as f64).sqrt()
}

struct ForestPair {
    predictions: [Vec<f64>; 2],
    votes: Vec<[f64; 2]>,
    changed: Vec<Change>,
    leaves: usize,
}

fn compare(data: &Housing, [linux, apple]: &[Capture; 2], query: usize) -> Result<ForestPair> {
    let mut predictions = [vec![0.; TEST], vec![0.; TEST]];
    let mut changed = Vec::new();
    let mut votes = Vec::new();
    let mut leaves = 0;
    for i in 0..TREES {
        let weights = &linux.counts[i];
        ensure!(weights == &apple.counts[i], "unmatched draw counts");
        let a =
            replay(&linux.trees[i], weights, data).with_context(|| format!("Linux tree {i}"))?;
        let b =
            replay(&apple.trees[i], weights, data).with_context(|| format!("macOS tree {i}"))?;
        leaves += a.groups.values().filter(|g| g.split.is_none()).count();
        changed.extend(changes(i, data, weights, &a, &b)?);
        votes.push([a.votes[query], b.votes[query]]);
        for (sum, tree) in predictions.iter_mut().zip([a, b]) {
            for (total, value) in sum.iter_mut().zip(tree.votes) {
                *total += value;
            }
        }
    }
    for (pred, host) in predictions.iter_mut().zip([linux, apple]) {
        for value in pred.iter_mut() {
            *value /= TREES as f64;
        }
        let first = &host.original[0];
        ensure!(
            first.predictions_sha256 == hash_values(pred.iter().copied())
                && (rmse(pred, &data.truth) - first.rmse).abs() < 1e-12,
            "prediction evidence disagrees"
        );
    }
    Ok(ForestPair {
        predictions,
        votes,
        changed,
        leaves,
    })
}

fn verify(root: &Path, query: usize) -> Result<String> {
    ensure!(query < TEST, "expected a query from 0 to {}", TEST - 1);
    let data = Housing::load(root)?;
    let traces = root.join("traces");
    let hosts = archive::captures(&traces, &data.y)?;
    let pair = compare(&data, &hosts, query)?;
    let saved = std::fs::File::open(traces.join("comparison.json"))?;
    report::check(&hosts, &pair, serde_json::from_reader(saved)?)?;
    pair.explain(query, &data.q[query])
}

pub fn run() -> Result<()> {
    let args = Args::parse_from(env::args().skip(1));
    print!("{}", verify(Path::new(ROOT), args.query)?);
    Ok(())
}
