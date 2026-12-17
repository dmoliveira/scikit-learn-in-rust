//! Same-build controls for frozen comparisons. Replay the observed
//! schedule, including case shuffles, instead of regenerating it from a seed.
use super::{ratios, sha256, side, summarize, worker_hashes};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    fs::{self, File},
    io::Write,
    path::Path,
    process::{Command, Stdio},
};

mod check;
mod dictionary;
mod impute;
mod installed;
mod query;

#[derive(Clone, Copy, PartialEq)]
pub enum Study {
    Weights,
    Impute,
    Query,
    Dictionary,
}

impl Study {
    fn wrapper(self) -> Option<&'static str> {
        match self {
            Self::Query => Some("_vocabulary.py"),
            Self::Dictionary => Some("feature_extraction.py"),
            Self::Weights | Self::Impute => None,
        }
    }

    fn schedule(self, report: &Value) -> Result<()> {
        match self {
            Self::Weights => weight_schedule(report),
            Self::Impute => impute::schedule(report),
            Self::Query => query::schedule(report),
            Self::Dictionary => dictionary::schedule(report),
        }
    }

    fn same_answers(self, a: &Value, b: &Value) -> bool {
        match self {
            Self::Weights => a["results_sha256"] == b["results_sha256"],
            Self::Impute => impute::same_answers(a, b),
            Self::Query => query::same_answers(a, b),
            Self::Dictionary => dictionary::same_answers(a, b),
        }
    }

    pub fn run(self, args: &[&str]) -> Result<()> {
        match args {
            ["--check"] if self == Self::Impute => impute::archive(),
            ["--check"] if self == Self::Query => query::archive(),
            ["--check"] if self == Self::Dictionary => dictionary::archive(),
            ["--check", pairs, aa, bb] => check::show(self, pairs, aa, bb),
            [input, driver, lib, output] if self.wrapper().is_some() => {
                replay(self, input, driver, Some(lib), output)
            }
            [input, worker, output] if *input != "--check" && self.wrapper().is_none() => {
                replay(self, input, worker, None, output)
            }
            _ => {
                let (name, check) = match self {
                    Self::Weights => ("weight-repeat", "PAIRS AA BB"),
                    Self::Impute => ("impute-repeat", "[PAIRS AA BB]"),
                    Self::Query => anyhow::bail!(
                        "usage: cargo xtask query-repeat PAIRS DRIVER LIB OUT | --check [PAIRS AA BB]"
                    ),
                    Self::Dictionary => anyhow::bail!(
                        "usage: cargo xtask dictionary-repeat PAIRS DRIVER LIB OUT | --check [PAIRS AA BB]"
                    ),
                };
                anyhow::bail!("usage: cargo xtask {name} PAIRS WORKER OUT | --check {check}")
            }
        }
    }
}

fn digest(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

// Only accept the nonzero, single-threaded sample_weight protocol. Never
// forward arbitrary job settings from a different kind of profile.
fn weight_schedule(report: &Value) -> Result<()> {
    ensure!(
        report["zero"] == false && report["threads"] == 1 && report.get("artifact").is_none(),
        "expected a single-threaded nonzero weight study"
    );
    ensure!(
        report["order_seed"].as_u64().is_some(),
        "missing order seed"
    );
    let runs = report["runs"].as_array().context("missing runs")?;
    let mut cases = BTreeMap::new();
    let mut settings = None;
    let (pairs, tail) = runs.as_chunks::<2>();
    ensure!(tail.is_empty(), "incomplete pair");
    for (i, [a, b]) in pairs.iter().enumerate() {
        let job = &a["job"];
        let round = a["round"].as_u64().context("missing round")?;
        let first = side(a)?;
        ensure!(
            round == (i / 6 + 1) as u64
                && a["round"] == b["round"]
                && first != side(b)?
                && *job == b["job"],
            "expected adjacent workers for the same job and round"
        );
        let task = job["task"].as_str().context("missing task")?;
        let weights = job["weights"].as_str().context("missing weights")?;
        let rows = job["rows"].as_u64().context("missing rows")?;
        let repeats = job["repeats"].as_u64().context("missing repeat count")?;
        ensure!(
            matches!(task, "Summary" | "Deviance" | "Update")
                && matches!(weights, "Mixed" | "LastOnly")
                && (1_000..=5_000_000).contains(&rows)
                && repeats > 0
                && job.as_object().is_some_and(|fields| fields.len() == 4)
                && *settings.get_or_insert((rows, repeats)) == (rows, repeats),
            "unexpected weight fixture"
        );
        let hash = sha256(&a["result"]["results_sha256"])?;
        for row in [a, b] {
            check_rate(&row["result"]["operation"], rows)?;
        }
        let (expected, order) = cases
            .entry((task, weights))
            .or_insert_with(|| (hash, Vec::new()));
        ensure!(
            *expected == hash && b["result"]["results_sha256"] == hash,
            "weight results changed"
        );
        order.extend([(round, first), (round, 1 - first)]);
    }
    ensure!(
        cases.len() == 6
            && runs.len().is_multiple_of(12)
            && cases
                .values()
                .all(|(_, order)| ratios::balanced(order, runs.len() / 12)),
        "expected all six weight cases with reversed order in consecutive rounds"
    );
    Ok(())
}

pub(super) fn check_rate(phase: &Value, rows: u64) -> Result<()> {
    let time = phase["median_ms"].as_f64().context("missing median")?;
    let rate = phase["rows_per_second"]
        .as_f64()
        .context("missing throughput")?;
    ensure!(
        (time * rate / (rows as f64 * 1e3) - 1.).abs() < 1e-12,
        "throughput disagrees with worker timing"
    );
    Ok(())
}

pub(super) fn identity(report: &Value) -> Result<String> {
    let repeat = &report["repeat"];
    ensure!(
        report.get("builds").is_none(),
        "ambiguous repeatability report"
    );
    let source = sha256(&repeat["source_sha256"])?;
    let hash = worker_hashes(repeat)?[side(repeat)?];
    ensure!(
        sha256(&repeat["worker_sha256"])? == hash,
        "wrong repeat worker"
    );
    // Older weight archives have no study tag.
    let study = match repeat.get("study") {
        None => Study::Weights,
        Some(tag) if tag == "impute_mean" => Study::Impute,
        Some(tag) if tag == "dense-query-v1" || tag == "dense-query-absent-v1" => Study::Query,
        Some(tag) if tag == "dictionary-v1" => Study::Dictionary,
        _ => anyhow::bail!("unknown repeatability study"),
    };
    study.schedule(report)?;
    let kind = if study.wrapper().is_some() {
        "extension"
    } else {
        "executable"
    };
    Ok(format!(
        "one {kind} `{}` in both slots · source report `{}`",
        &hash[..12],
        &source[..12]
    ))
}

fn replay(study: Study, input: &str, worker: &str, lib: Option<&str>, output: &str) -> Result<()> {
    ensure!(!Path::new(output).try_exists()?, "choose a new report file");
    let bytes = fs::read(input)?;
    let mut report: Value = serde_json::from_slice(&bytes)?;
    let worker = Path::new(worker).canonicalize()?;
    let runner_hash = digest(&fs::read(&worker)?);
    let extension = lib.map(|path| Path::new(path).canonicalize()).transpose()?;
    let hash = if let Some(path) = &extension {
        ensure!(
            report["runner_sha256"] == runner_hash,
            "different extension driver"
        );
        digest(&fs::read(path)?)
    } else {
        runner_hash.clone()
    };
    let index = worker_hashes(&report)?
        .iter()
        .position(|&h| h == hash)
        .context("worker was not measured in the source comparison")?;
    study.schedule(&report)?;
    summarize(&report)?;
    let build = ["baseline", "current"][index];
    let builds = report.as_object_mut().unwrap().remove("builds").unwrap();
    report["repeat"] = json!({
        "builds": builds, "build": build,
        "source_sha256": digest(&bytes), "worker_sha256": hash,
    });
    if study != Study::Weights {
        report["repeat"]["study"] = if study == Study::Impute {
            json!("impute_mean")
        } else {
            report["study"].clone()
        };
        // A copied schedule is evidence of the original host only.
        let host = report.as_object_mut().unwrap().remove("host").unwrap();
        report["repeat"]["source_host"] = host;
    }
    let wrapper_path = extension
        .as_ref()
        .zip(study.wrapper())
        .map(|(path, name)| path.with_file_name(name));
    let wrapper = if let Some(path) = &wrapper_path {
        let wrapper = digest(&fs::read(path)?);
        ensure!(
            report["runs"]
                .as_array()
                .unwrap()
                .iter()
                .any(|r| r["build"] == build && r["result"]["wrapper_sha256"] == wrapper),
            "different installed wrapper"
        );
        Some(wrapper)
    } else {
        None
    };
    for row in report["runs"].as_array_mut().unwrap() {
        let mut child = Command::new(&worker)
            .arg("__worker")
            .env("RAYON_NUM_THREADS", "1")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()?;
        let stdin = child.stdin.take().unwrap();
        if let Some(path) = &extension {
            serde_json::to_writer(stdin, &(path, &hash, &row["job"]))?;
        } else {
            serde_json::to_writer(stdin, &row["job"])?;
        }
        let result = child.wait_with_output()?;
        ensure!(
            result.status.success(),
            "repeat worker failed: {}",
            result.status
        );
        let fresh: Value = serde_json::from_slice(&result.stdout)?;
        ensure!(
            study.same_answers(&fresh, &row["result"])
                && wrapper
                    .as_ref()
                    .is_none_or(|w| fresh["wrapper_sha256"] == *w),
            "repeat result differs from the original pair"
        );
        row["result"] = fresh;
    }
    ensure!(
        runner_hash == digest(&fs::read(&worker)?),
        "worker changed during replay"
    );
    if let (Some(path), Some(module), Some(wrapper)) = (&extension, wrapper_path, wrapper) {
        ensure!(
            hash == digest(&fs::read(path)?) && wrapper == digest(&fs::read(module)?),
            "extension or wrapper changed during replay"
        );
    }
    let summary = summarize(&report)?;
    let mut file = File::create_new(output)?;
    serde_json::to_writer_pretty(&mut file, &report)?;
    writeln!(file)?;
    println!("{summary}");
    Ok(())
}

#[test]
fn a_repeat_must_identify_one_of_the_two_original_workers() -> Result<()> {
    let bytes = include_bytes!("../../../docs/profiles/weights-deviance-ubuntu-154.json");
    let mut report: Value = serde_json::from_slice(bytes)?;
    let builds = report.as_object_mut().unwrap().remove("builds").unwrap();
    report["repeat"] = json!({
        "source_sha256": digest(bytes), "builds": builds,
        "worker_sha256": builds[0]["sha256"], "build": "baseline"
    });
    let shown = summarize(&report)?;
    assert!(shown.contains("Repeatability only") && shown.contains("Slot A | Slot B"));
    assert!(shown.contains("Slot A first | Slot B first | First / second"));
    assert!(!shown.contains("favors the current build"));
    for (path, change) in [
        ("/repeat/build", json!("current")),
        ("/repeat/worker_sha256", json!("f".repeat(64))),
        ("/runs/0/result/results_sha256", json!("1".repeat(64))),
        ("/runs/0/result/operation/rows_per_second", json!(1)),
    ] {
        let mut bad = report.clone();
        *bad.pointer_mut(path).unwrap() = change;
        assert!(summarize(&bad).is_err(), "{path}");
    }
    // Still one of each slot in every pair, but the first block no longer reverses.
    report["runs"].as_array_mut().unwrap().swap(0, 1);
    assert!(summarize(&report).is_err());
    Ok(())
}
