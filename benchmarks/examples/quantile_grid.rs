//! Compare forward and inverse ranks on the same unseen measurements.
//! Training, construction of the test set and agreement checks are untimed.
use anyhow::{Error, Result, ensure};
use clap::Parser;
use rand::{Rng, SeedableRng, rngs::StdRng};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use sklearn_bench::{
    Phase,
    builds::{hash_values, system},
    measure,
};
use sklearn_rust::{
    Matrix,
    preprocessing::{QuantileOutput, QuantileTransformer},
};
use std::collections::BTreeMap;

mod paired;

const TRAIN: u64 = 392;
const TEST: u64 = 393;
const COLUMNS: usize = 17;
const SAMPLES: usize = 16_385;

#[derive(Parser)]
struct Args {
    /// Independent query rows.
    #[arg(long, default_value_t = 32_769)]
    rows: usize,
    #[command(flatten)]
    pairs: paired::Options,
}

#[derive(Serialize, Deserialize)]
struct Job {
    rows: usize,
    landmarks: usize,
    normal: bool,
    repeats: usize,
}

#[derive(Serialize, Deserialize)]
struct Trial {
    forward: Phase,
    inverse: Phase,
    inputs_sha256: String,
    results_sha256: String,
}

fn readings(n: usize, seed: u64) -> Matrix {
    let mut rng = StdRng::seed_from_u64(seed);
    Matrix::from_shape_fn((n, COLUMNS), |(_, j)| {
        let v: f64 = rng.random_range(-2.0..2.0);
        if j % 3 == 0 { v.round() } else { v }
    })
}

fn worker(job: Job) -> Result<Trial> {
    let x = readings(SAMPLES, TRAIN);
    let mut q = readings(job.rows, TEST);
    q.row_mut(0).fill(-9.);
    q.row_mut(1).fill(9.);
    let mut inputs = Sha256::new();
    for rows in [&x, &q] {
        inputs.update(bytemuck::cast_slice::<f64, u8>(rows.as_slice().unwrap()));
    }
    let model = QuantileTransformer {
        output_distribution: if job.normal {
            QuantileOutput::Normal
        } else {
            QuantileOutput::Uniform
        },
        subsample: None,
        ..QuantileTransformer::new(job.landmarks)
    }
    .fit(&x)
    .map_err(Error::msg)?;
    drop(x);
    let (forward, z) = measure(job.rows, job.repeats, || {
        model.transform(&q).map_err(Error::msg)
    })?;
    let (inverse, back) = measure(job.rows, job.repeats, || {
        model.inverse_transform(&z).map_err(Error::msg)
    })?;

    let levels = model.quantiles();
    ensure!(levels.dim() == (job.landmarks, COLUMNS));
    ensure!(back.dim() == q.dim() && z.dim() == q.dim());
    // Normal tails clip in two units: 1e-7 of a reading on the way in
    // and 1e-7 of a rank on the way back. Convert that rank distance to
    // reading units using the first and last fitted intervals separately.
    let last = job.landmarks - 1;
    let edges = levels
        .columns()
        .into_iter()
        .map(|col| {
            let width = |gap: f64| {
                if job.normal {
                    1e-7 * (gap * last as f64).max(1.)
                } else {
                    0.
                }
            };
            (
                col[0],
                col[last],
                width(col[1] - col[0]),
                width(col[last] - col[last - 1]),
            )
        })
        .collect::<Vec<_>>();
    for ((i, j), &v) in q.indexed_iter() {
        let (lo, hi, lower, upper) = edges[j];
        let expected = if v - lo < lower {
            lo
        } else if hi - v < upper {
            hi
        } else {
            v
        };
        let tolerance = if job.normal { 1e-9 } else { 1e-12 };
        ensure!(
            (back[[i, j]] - expected).abs() <= tolerance,
            "query {i}, feature {j}: {} vs {expected}",
            back[[i, j]]
        );
    }
    let results_sha256 = hash_values(
        levels
            .iter()
            .chain(model.references())
            .chain(&z)
            .chain(&back)
            .copied(),
    );
    Ok(Trial {
        forward,
        inverse,
        inputs_sha256: paired::hex(inputs),
        results_sha256,
    })
}

fn main() -> Result<()> {
    if paired::worker(worker)? {
        return Ok(());
    }
    let args = Args::parse();
    ensure!((2..=1_000_000).contains(&args.rows));
    let jobs =
        [(17, false), (1000, false), (8193, false), (1000, true)].map(|(landmarks, normal)| Job {
            rows: args.rows,
            landmarks,
            normal,
            repeats: args.pairs.repeats.get(),
        });
    let mut controls = BTreeMap::new();
    args.pairs.run(
        &jobs,
        serde_json::json!({"seeds":[TRAIN, TEST], "training_rows":SAMPLES, "holdout":args.rows,
                           "columns":COLUMNS, "system":system()?}),
        |build, round, job, trial: &Trial| {
            let hashes = (trial.inputs_sha256.clone(), trial.results_sha256.clone());
            let case = (job.landmarks, job.normal);
            ensure!(
                *controls.entry(case).or_insert_with(|| hashes.clone()) == hashes,
                "inputs or results changed in {build} round {round}"
            );
            println!(
                "{build} round {round}, {} landmarks, normal={}: forward {:.3} ms, inverse {:.3} ms",
                job.landmarks, job.normal, trial.forward.median_ms, trial.inverse.median_ms
            );
            Ok(())
        },
    )
}
