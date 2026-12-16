//! Compare exact k-NN builds on digits or verified IDX images. The check uses
//! an independent full sort and includes ties, distances and the final vote.
use anyhow::{Error, Result, ensure};
use clap::{Parser, ValueEnum};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use sklearn_bench::{Case, Job, Phase, builds, cache, idx, measure};
use sklearn_rust::{Axis, neighbors::KNeighborsClassifier};
use std::collections::BTreeMap;

mod paired;

const K: usize = 5;
const SEED: u32 = 42;

#[derive(Parser)]
struct Args {
    #[command(flatten)]
    pairs: paired::Options,
    /// Use normalized 28 × 28 pixels instead of the published digits split.
    #[arg(long, value_enum)]
    images: Option<Images>,
    /// Compare 32 and 256 queries against all 60,000 training rows.
    #[arg(long, requires = "images")]
    full: bool,
}

#[derive(Clone, Copy, Serialize, Deserialize, ValueEnum)]
#[serde(rename_all = "kebab-case")]
enum Images {
    Mnist,
    FashionMnist,
}

impl Images {
    fn dataset(self) -> &'static cache::Dataset {
        match self {
            Self::Mnist => &cache::MNIST,
            Self::FashionMnist => &cache::FASHION,
        }
    }
}

#[derive(Serialize, Deserialize)]
struct Batch {
    #[serde(skip_serializing_if = "Option::is_none")]
    images: Option<Images>,
    train: usize,
    queries: usize,
    scaled: bool,
    repeats: usize,
}

#[derive(Serialize, Deserialize)]
struct Trial {
    predict: Phase,
    correct: usize,
    inputs_sha256: String,
    graph_and_labels_sha256: String,
}

fn worker(batch: Batch) -> Result<Trial> {
    let (_, _, _, train, test, features) = Case::Digits.spec();
    let job = Job {
        case: Case::Digits,
        train,
        test,
        features,
        seed: SEED,
        threads: 1,
        repeats: batch.repeats,
        batch_rows: None,
        average: None,
    };
    let ((mut x, y), (mut held_out, truth)) = if let Some(images) = batch.images {
        let data = images.dataset();
        (
            idx::load(data, true, batch.train)?,
            idx::load(data, false, test)?,
        )
    } else {
        (job.split(true)?, job.split(false)?)
    };
    if batch.images.is_none() && batch.scaled {
        // Dividing by a power of two preserves the ordering and the ties.
        x /= 16.;
        held_out /= 16.;
    }
    let ids: Vec<_> = (0..batch.queries).map(|i| i % test).collect();
    let q = held_out.select(Axis(0), &ids);
    let labels = y.mapv(|v| v as usize);
    let model = KNeighborsClassifier::new()
        .with_n_neighbors(K)
        .fit(&x, &labels)
        .map_err(Error::msg)?;
    let (predict, voted) = measure(batch.queries, batch.repeats, || {
        model.predict(&q).map_err(Error::msg)
    })?;

    // Keep the oracle and its allocations outside the measured passes. Each
    // distinct query needs only one sort, even for the cycling 4096-row batch.
    let mut oracle = Vec::new();
    let mut digest = Sha256::new();
    let graph = model.kneighbors(&q).map_err(Error::msg)?;
    let mut correct = 0;
    for (i, &id) in ids.iter().enumerate() {
        if i < test {
            let query = q.row(i);
            let mut all: Vec<_> = x
                .rows()
                .into_iter()
                .enumerate()
                .map(|(j, row)| {
                    let sum: f64 = row.iter().zip(query).map(|(a, b)| (a - b).powi(2)).sum();
                    (j, sum.sqrt())
                })
                .collect();
            all.sort_unstable_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
            let mut counts = [0; 10];
            for &(j, _) in &all[..K] {
                counts[labels[j]] += 1;
            }
            let winner = (0..10).rev().max_by_key(|&j| counts[j]).unwrap();
            oracle.push((all[..K].to_vec(), winner));
        }
        ensure!(
            graph[i] == oracle[id].0 && voted[i] == oracle[id].1,
            "query {i} disagrees with full sort"
        );
        for &(j, distance) in &graph[i] {
            digest.update((j as u64).to_le_bytes());
            digest.update(distance.to_le_bytes());
        }
        digest.update((voted[i] as u64).to_le_bytes());
        correct += usize::from(voted[i] == truth[id] as usize);
    }
    ensure!(
        batch.images.is_some() || batch.queries != test || correct == 351,
        "published accuracy changed"
    );
    Ok(Trial {
        predict,
        correct,
        inputs_sha256: builds::hash_values(x.iter().chain(&y).chain(&q).chain(&truth).copied()),
        graph_and_labels_sha256: paired::hex(digest),
    })
}

fn main() -> Result<()> {
    if paired::worker(worker)? {
        return Ok(());
    }
    let Args {
        pairs,
        images,
        full,
    } = Args::parse();
    if let Some(images) = images {
        images.dataset().verify()?;
    }
    let train = if full { 60_000 } else { Case::Digits.spec().3 };
    let counts: &[usize] = if full {
        &[32, 256]
    } else {
        &[1, 32, 360, 4096]
    };
    let batch = |queries, scaled| Batch {
        images,
        train,
        queries,
        scaled,
        repeats: pairs.repeats.get(),
    };
    let mut jobs: Vec<_> = counts.iter().map(|&n| batch(n, images.is_some())).collect();
    if images.is_none() {
        jobs.push(batch(360, true));
    }
    let mut known = BTreeMap::new();
    pairs.run(
        &jobs,
        serde_json::json!({"seed":SEED, "k":K, "system":builds::system()?}),
        |build, round, job, trial: &Trial| {
            let hashes = (
                trial.inputs_sha256.clone(),
                trial.graph_and_labels_sha256.clone(),
            );
            ensure!(
                known
                    .entry((job.queries, job.scaled))
                    .or_insert_with(|| hashes.clone())
                    == &hashes,
                "inputs, neighbor IDs, distances or labels changed"
            );
            println!(
                "{build} round {round} · {} queries scaled={} · {:.5} ms · {}/{} correct",
                job.queries, job.scaled, trial.predict.median_ms, trial.correct, job.queries
            );
            Ok(())
        },
    )
}
