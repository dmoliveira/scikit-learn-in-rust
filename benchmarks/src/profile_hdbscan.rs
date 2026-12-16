//! Compare complete fits, without charging either worker for scoring.
use anyhow::{Error, Result, ensure};
use clap::Parser;
use serde_json::{Value, json};
use sklearn_bench::{
    builds::{Builds, hash_values, hashes},
    hdbscan::{Job, MIN_CLUSTER, MIN_SAMPLES, Trial},
    measure,
};
use sklearn_rust::cluster::HDBSCAN;
use std::{
    collections::{BTreeMap, BTreeSet},
    env,
    fs::File,
    io::{self, Write},
    num::NonZeroUsize,
    process::Command,
};

#[derive(Parser)]
#[command(name = "cargo xtask profile-hdbscan")]
struct Options {
    /// Run 1k, 2k and 4k rows at 2 and 10 features instead of the 200-row smoke case.
    #[arg(long)]
    scaling: bool,
    #[arg(long, default_value_t = 226)]
    seed: u32,
    /// Independent timed fits per worker, following a separate RSS pass.
    #[arg(long, default_value = "5")]
    repeats: NonZeroUsize,
    /// Pairs of fresh workers; reverse execution order each round.
    #[arg(long, default_value = "2")]
    rounds: NonZeroUsize,
    #[command(flatten)]
    builds: Builds,
}

fn native(job: Job) -> Result<Trial> {
    let (prepare, x, inputs_sha256) = job.prepare()?;
    let (fit, model) = measure(job.rows, job.repeats, || {
        HDBSCAN {
            min_samples: Some(MIN_SAMPLES),
            ..HDBSCAN::new(MIN_CLUSTER)
        }
        .fit(&x)
        .map_err(Error::msg)
    })?;
    Ok(Trial {
        prepare,
        fit,
        inputs_sha256,
        labels: model.labels.to_vec(),
        probabilities: model.probabilities.to_vec(),
        versions: None,
    })
}

pub fn worker() -> Result<()> {
    let job = serde_json::from_reader(io::stdin().lock())?;
    serde_json::to_writer(io::stdout().lock(), &native(job)?)?;
    Ok(())
}

// Each new member makes one pair with each previous member. Count these
// in each partition and their intersection, without forming an n × n array.
fn pairs<T: Ord>(keys: impl Iterator<Item = T>) -> u64 {
    let mut counts = BTreeMap::new();
    let mut total = 0;
    for key in keys {
        let n = counts.entry(key).or_insert(0_u64);
        total += *n;
        *n += 1;
    }
    total
}

fn partition(a: &[isize], b: &[isize]) -> (u64, f64) {
    let n = a.len() as u64;
    let left = pairs(a.iter());
    let right = pairs(b.iter());
    let joint = pairs(a.iter().zip(b));
    let different = left + right - 2 * joint;
    // Clear the common denominator before rounding. Even at 4,000 rows
    // the products fit exactly in both u64 and the 53-bit f64 mantissa.
    let total = n * (n - 1) / 2;
    let chance = 2 * left * right;
    let ari = if different == 0 {
        1.
    } else {
        ((2 * joint * total) as f64 - chance as f64) / ((left + right) * total - chance) as f64
    };
    (different, ari)
}

fn outcome(t: &Trial, groups: &[isize]) -> Result<Value> {
    ensure!(t.labels.len() == groups.len() && t.probabilities.len() == groups.len());
    let mut clusters = BTreeSet::new();
    let mut noise = 0;
    for (&label, &p) in t.labels.iter().zip(&t.probabilities) {
        ensure!((0.0..=1.).contains(&p) && label >= -1, "invalid membership");
        if label == -1 {
            ensure!(p == 0., "noise with positive membership");
            noise += 1;
        } else {
            clusters.insert(label);
        }
    }
    Ok(json!({
        "clusters": clusters.len(), "noise": noise,
        "generated_ari": partition(&t.labels, groups).1,
        "labels_sha256": hash_values(t.labels.iter().map(|&v| v as f64)),
        "probabilities_sha256": hash_values(t.probabilities.iter().copied())
    }))
}

fn agreement(a: &Trial, b: &Trial) -> Value {
    let (changed, ari) = partition(&a.labels, &b.labels);
    let noise = a
        .labels
        .iter()
        .zip(&b.labels)
        .filter(|&(i, j)| (*i == -1) != (*j == -1))
        .count();
    let delta = a
        .probabilities
        .iter()
        .zip(&b.probabilities)
        .map(|(p, q)| (p - q).abs());
    json!({
        "different_pairs": changed, "ari": ari, "noise_changes": noise,
        "probability_changes_above_1e_10": delta.clone().filter(|&d| d > 1e-10).count(),
        "max_probability_change": delta.fold(0., f64::max)
    })
}

pub fn run() -> Result<()> {
    let args = Options::parse_from(env::args().skip(1));
    let Some(mut builds) = args.builds.prepare()? else {
        return Ok(());
    };
    // By default compare the pin to Rust. --baseline instead compares a
    // frozen Rust binary with the current one on exactly the same inputs.
    let reference = builds.len() == 1;
    if reference {
        builds.insert(0, ("baseline", crate::prepare(false)?));
    }
    let before = hashes(&builds)?;
    ensure!(
        before[0]["sha256"] != before[1]["sha256"],
        "identical workers"
    );
    let mut shapes = if args.scaling {
        vec![
            (1000, 2),
            (2000, 2),
            (4000, 2),
            (1000, 10),
            (2000, 10),
            (4000, 10),
        ]
    } else {
        vec![(200, 2)]
    };
    let mut checks = BTreeMap::new();
    let baseline = if reference {
        "scikit-learn"
    } else {
        "frozen Rust"
    };
    println!(
        "One thread · {baseline} → Rust · {} fits per worker",
        args.repeats
    );
    let mut runs = Vec::new();
    let mut order = [0, 1];
    for round in 1..=args.rounds.get() {
        for &(rows, features) in &shapes {
            let job = Job {
                rows,
                features,
                seed: args.seed,
                repeats: args.repeats.get(),
            };
            let groups = job.groups();
            let expected = hash_values(job.data().iter().copied());
            let mut outputs = BTreeMap::new();
            let mut check = json!({
                "job": job, "inputs_sha256": expected,
                "one_cluster_ari": partition(&groups, &vec![0; rows]).1
            });
            for i in order {
                let (build, path) = &builds[i];
                let mut command = Command::new(path);
                if reference && i == 0 {
                    crate::reference_env(&mut command)?;
                }
                crate::limit_threads(&mut command, 1);
                let trial: Trial = crate::invoke_worker(command.arg("__hdbscan"), &job)?;
                ensure!(trial.inputs_sha256 == expected, "different feature rows");
                ensure!(trial.versions.is_some() == (reference && i == 0));
                let scores = outcome(&trial, &groups)?;
                check[*build] = scores.clone();
                if let Some(versions) = &trial.versions {
                    check["reference"] = json!(versions);
                }
                runs.push(json!({
                    "job": job, "round": round, "build": build,
                    "result": {"prepare": trial.prepare, "fit": trial.fit,
                               "inputs_sha256": expected, "outcome": scores}
                }));
                outputs.insert(i, trial);
            }
            let (a, b) = (&outputs[&0], &outputs[&1]);
            let comparison = agreement(a, b);
            println!(
                "{rows} × {features} round {round}: {:.3} → {:.3} ms fit; {} changed pairs, {} noise changes, max Δp {}",
                a.fit.median_ms,
                b.fit.median_ms,
                comparison["different_pairs"],
                comparison["noise_changes"],
                comparison["max_probability_change"]
            );
            check["agreement"] = comparison;
            if !reference {
                ensure!(
                    check["baseline"] == check["current"],
                    "native output changed"
                );
            }
            if let Some(first) = checks.get(&(features, rows)) {
                ensure!(first == &check, "evidence changed between rounds");
            } else {
                checks.insert((features, rows), check);
            }
        }
        order.reverse();
        shapes.reverse();
    }
    ensure!(hashes(&builds)? == before, "worker changed during the run");
    if let Some(path) = args.builds.output {
        let report = json!({
            "system": crate::report::system()?, "threads": 1, "builds": before,
            "baseline": baseline, "current": "Rust",
            "metric": "euclidean", "method": "eom", "min_cluster_size": MIN_CLUSTER,
            "min_samples": MIN_SAMPLES, "outlier_fraction": 0.05,
            "checks": checks.into_values().collect::<Vec<_>>(), "runs": runs
        });
        writeln!(
            File::create_new(path)?,
            "{}",
            serde_json::to_string_pretty(&report)?
        )?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn partition_ignores_ids_but_detects_crossed_pairs() {
        assert_eq!(partition(&[1, 1, 4, 4], &[7, 7, -1, -1]), (0, 1.));
        assert_eq!(partition(&[1, 1, 4, 4], &[0, 1, 0, 1]), (4, -0.5));
        assert_eq!(partition(&[1, 1, 4, 4], &[0; 4]), (4, 0.));
    }

    #[test]
    fn small_blobs_recover_more_than_one_group() -> Result<()> {
        let job = Job {
            rows: 200,
            features: 2,
            seed: 226,
            repeats: 1,
        };
        let trial = native(job)?;
        let groups = job.groups();
        assert_eq!(groups.iter().filter(|&&g| g < 0).count(), 10);
        let scores = outcome(&trial, &groups)?;
        assert_eq!(scores["clusters"], 5);
        assert!(scores["generated_ari"].as_f64().unwrap() > 0.8);
        Ok(())
    }
}
