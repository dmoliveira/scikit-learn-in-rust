//! Matched default TF-IDF fits and independent sparse document transforms.
//! Count construction, hashing and direct formula checks are outside the clock.
use anyhow::{Error, Result, ensure};
use clap::Parser;
use rand::{Rng, SeedableRng, rngs::StdRng};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use sklearn_bench::{Phase, builds::system, measure};
use sklearn_rust::{csr::CsrMatrix, feature_extraction::TfidfTransformer};
use std::collections::BTreeMap;

mod paired;

const TRAIN: u64 = 342;
const TEST: u64 = 343;
const HOLDOUT: usize = 32_769;

#[derive(Parser)]
struct Args {
    #[arg(long, default_value_t = 65_536)]
    rows: usize,
    #[command(flatten)]
    pairs: paired::Options,
}

#[derive(Serialize, Deserialize)]
struct Job {
    rows: usize,
    width: usize,
    terms: usize,
    repeats: usize,
}

#[derive(Serialize, Deserialize)]
struct Trial {
    fit: Phase,
    transform: Phase,
    inputs_sha256: String,
    results_sha256: String,
    train_stored: usize,
    query_stored: usize,
}

fn counts(job: &Job, rows: usize, seed: u64, hash: &mut Sha256) -> Result<CsrMatrix> {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut offsets = Vec::with_capacity(rows + 1);
    let mut columns = Vec::with_capacity(rows * job.terms);
    let mut values = Vec::with_capacity(rows * job.terms);
    let bank = job.width / job.terms;
    offsets.push(0);
    for i in 0..rows {
        if i % 31 != 0 {
            for b in 0..job.terms {
                // One distinct term per bank. Reserve the last column of
                // each bank for the holdout, where it occurs every 17 rows.
                let j = if seed == TEST && i % 17 == 0 {
                    bank - 1
                } else {
                    rng.random_range(0..bank - 1)
                };
                columns.push(b * bank + j);
                values.push(f64::from(rng.random_range(1..=16)));
            }
        }
        offsets.push(columns.len());
    }
    hash.update(bytemuck::cast_slice::<_, u8>(&offsets));
    hash.update(bytemuck::cast_slice::<_, u8>(&columns));
    hash.update(bytemuck::cast_slice::<_, u8>(&values));
    CsrMatrix::new((rows, job.width), offsets, columns, values).map_err(Error::msg)
}

fn worker(job: Job) -> Result<Trial> {
    let mut inputs = Sha256::new();
    let x = counts(&job, job.rows, TRAIN, &mut inputs)?;
    let train_stored = x.nnz();
    let (fit, model) = measure(job.rows, job.repeats, || {
        TfidfTransformer::fit(&x).map_err(Error::msg)
    })?;
    let mut df = vec![0_usize; job.width];
    for i in 0..job.rows {
        for (j, _) in x.row(i) {
            df[j] += 1;
        }
    }
    drop(x);
    let query = counts(&job, HOLDOUT, TEST, &mut inputs)?;
    let (transform, out) = measure(HOLDOUT, job.repeats, || {
        model.transform_sparse(&query).map_err(Error::msg)
    })?;
    let mut results = Sha256::new();
    let idf = |j: usize| 1. + ((job.rows + 1) as f64 / (df[j] + 1) as f64).ln();
    ensure!(model.idf().len() == job.width && out.shape() == query.shape());
    for (j, &w) in model.idf().iter().enumerate() {
        ensure!((w - idf(j)).abs() < 1e-14);
        results.update(w.to_le_bytes());
    }
    for i in 0..HOLDOUT {
        let norm = query
            .row(i)
            .map(|(j, v)| (v * idf(j)).powi(2))
            .sum::<f64>()
            .sqrt();
        ensure!(query.row(i).count() == out.row(i).count());
        for ((j, v), (k, z)) in query.row(i).zip(out.row(i)) {
            ensure!(j == k && (v * idf(j) / norm - z).abs() < 1e-14);
            results.update(z.to_le_bytes());
        }
    }
    Ok(Trial {
        fit,
        transform,
        inputs_sha256: paired::hex(inputs),
        results_sha256: paired::hex(results),
        train_stored,
        query_stored: query.nnz(),
    })
}

fn main() -> Result<()> {
    if paired::worker(worker)? {
        return Ok(());
    }
    let args = Args::parse();
    ensure!((1_024..=1_000_000).contains(&args.rows));
    let jobs = [(4096, 4), (65_536, 32)].map(|(width, terms)| Job {
        rows: args.rows,
        width,
        terms,
        repeats: args.pairs.repeats.get(),
    });
    let mut controls = BTreeMap::new();
    args.pairs.run(
        &jobs,
        serde_json::json!({"seeds":[TRAIN, TEST], "holdout":HOLDOUT, "system":system()?}),
        |build, round, job, t: &Trial| {
            let hashes = (t.inputs_sha256.clone(), t.results_sha256.clone());
            ensure!(*controls.entry(job.width).or_insert_with(|| hashes.clone()) == hashes);
            println!(
                "{build} round {round}, {} terms: fit {:.3} ms, transform {:.3} ms",
                job.terms, t.fit.median_ms, t.transform.median_ms
            );
            Ok(())
        },
    )
}
