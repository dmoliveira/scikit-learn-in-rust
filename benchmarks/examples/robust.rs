//! Compare RobustScaler fits with shuffled readings, repeated ticks and an
//! ordered control. Verify every statistic and query outside the timers.
use anyhow::{Error, Result, ensure};
use clap::Parser;
use input::{HELD, PATTERNS, Pattern, TRAIN, WIDTH, probes, training};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use sklearn_bench::{Phase, builds, measure};
use sklearn_rust::{Matrix, preprocessing::RobustScaler};
use std::collections::BTreeMap;

#[path = "robust/input.rs"]
mod input;
mod paired;

#[derive(Parser)]
struct Args {
    #[command(flatten)]
    pairs: paired::Options,
}

#[derive(Clone, Copy, Serialize, Deserialize)]
struct Job {
    pattern: Pattern,
    repeats: usize,
}

#[derive(Serialize, Deserialize)]
struct Trial {
    fit: Phase,
    transform: Phase,
    inverse: Phase,
    runner_sources_sha256: String,
    inputs_sha256: String,
    outputs_sha256: String,
}

fn check_statistics(x: &Matrix, model: &RobustScaler) -> Result<()> {
    for (j, col) in x.columns().into_iter().enumerate() {
        let mut values: Vec<_> = col.iter().copied().filter(|v| !v.is_nan()).collect();
        values.sort_by(f64::total_cmp);
        let quarter = |q: usize| {
            let n = q * (values.len() - 1);
            let a = values[n / 4];
            let b = values[n.div_ceil(4)];
            (a * (4 - n % 4) as f64 + b * (n % 4) as f64) / 4.
        };
        let span = quarter(3) - quarter(1);
        ensure!(model.center()[j] == quarter(2), "incorrect median at {j}");
        ensure!(
            model.scale()[j] == if span == 0. { 1. } else { span },
            "incorrect divisor at {j}"
        );
    }
    Ok(())
}

fn worker(job: Job) -> Result<Trial> {
    let train = training(job.pattern);
    let (fit, model) = measure(TRAIN, job.repeats, || {
        RobustScaler::fit(&train).map_err(Error::msg)
    })?;
    let x = probes(false);
    let (transform, encoded) = measure(HELD, job.repeats, || {
        model.transform(&x).map_err(Error::msg)
    })?;
    let z = probes(true);
    let (inverse, decoded) = measure(HELD, job.repeats, || {
        model.inverse_transform(&z).map_err(Error::msg)
    })?;
    check_statistics(&train, &model)?;
    ensure!(encoded.dim() == x.dim() && decoded.dim() == z.dim());
    for ((i, j), &reading) in x.indexed_iter() {
        let (m, s) = (model.center()[j], model.scale()[j]);
        ensure!(encoded[[i, j]] == (reading - m) / s, "encoding ({i},{j})");
        ensure!(decoded[[i, j]] == z[[i, j]] * s + m, "decoding ({i},{j})");
    }
    let sources = Sha256::new()
        .chain_update(include_bytes!("robust.rs"))
        .chain_update(include_bytes!("robust/input.rs"))
        .chain_update(include_bytes!("paired/mod.rs"))
        .chain_update(include_bytes!("../src/builds.rs"))
        .chain_update(include_bytes!("../src/lib.rs"));
    let outputs = model
        .center()
        .iter()
        .chain(model.scale())
        .chain(&encoded)
        .chain(&decoded);
    Ok(Trial {
        fit,
        transform,
        inverse,
        runner_sources_sha256: paired::hex(sources),
        inputs_sha256: builds::hash_values(train.iter().chain(&x).chain(&z).copied()),
        outputs_sha256: builds::hash_values(outputs.copied()),
    })
}

fn main() -> Result<()> {
    if paired::worker(worker)? {
        return Ok(());
    }
    let pairs = Args::parse().pairs;
    let jobs = PATTERNS.map(|pattern| Job {
        pattern,
        repeats: pairs.repeats.get(),
    });
    let mut common = None;
    let mut answers = BTreeMap::new();
    pairs.run(
        &jobs,
        serde_json::json!({
            "study": "robust-v1", "host": builds::system()?,
            "rows": TRAIN, "holdout": HELD, "features": WIDTH,
        }),
        |build, round, job, trial: &Trial| {
            ensure!(
                common.get_or_insert_with(|| trial.runner_sources_sha256.clone())
                    == &trial.runner_sources_sha256,
                "worker sources changed"
            );
            let evidence = (trial.inputs_sha256.clone(), trial.outputs_sha256.clone());
            ensure!(
                answers
                    .entry(job.pattern)
                    .or_insert_with(|| evidence.clone())
                    == &evidence,
                "inputs or results changed between workers"
            );
            println!(
                "{build} round {round} {:?}: fit {:.4} ms",
                job.pattern, trial.fit.median_ms
            );
            Ok(())
        },
    )
}
