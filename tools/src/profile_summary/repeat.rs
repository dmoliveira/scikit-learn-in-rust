//! A/A control for a frozen sample_weight comparison. Replay the observed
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

fn digest(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

// Only accept the nonzero, single-threaded sample_weight protocol. Never
// forward arbitrary job settings from a different kind of profile.
fn schedule(report: &Value) -> Result<()> {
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
            let phase = &row["result"]["operation"];
            let time = phase["median_ms"].as_f64().context("missing median")?;
            let rate = phase["rows_per_second"]
                .as_f64()
                .context("missing throughput")?;
            ensure!(
                (time * rate / (rows as f64 * 1e3) - 1.).abs() < 1e-12,
                "throughput disagrees with worker timing"
            );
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
    schedule(report)?;
    Ok(format!(
        "one executable `{}` in both slots · source report `{}`",
        &hash[..12],
        &source[..12]
    ))
}

pub fn weight_repeat(args: &[&str]) -> Result<()> {
    if let ["--check", pairs, aa, bb] = args {
        return check::show(pairs, aa, bb);
    }
    let [input, worker, output] = args else {
        anyhow::bail!("usage: cargo xtask weight-repeat PAIRS WORKER OUT | --check PAIRS AA BB");
    };
    ensure!(*input != "--check", "expected --check PAIRS AA BB");
    ensure!(!Path::new(output).try_exists()?, "choose a new report file");
    let bytes = fs::read(input)?;
    let mut report: Value = serde_json::from_slice(&bytes)?;
    let worker = Path::new(worker).canonicalize()?;
    let hash = digest(&fs::read(&worker)?);
    let index = worker_hashes(&report)?
        .iter()
        .position(|&h| h == hash)
        .context("worker was not measured in the source comparison")?;
    schedule(&report)?;
    summarize(&report)?;
    let build = ["baseline", "current"][index];
    let builds = report.as_object_mut().unwrap().remove("builds").unwrap();
    report["repeat"] = json!({
        "builds": builds, "build": build,
        "source_sha256": digest(&bytes), "worker_sha256": hash,
    });
    for row in report["runs"].as_array_mut().unwrap() {
        let mut child = Command::new(&worker)
            .arg("__worker")
            .env("RAYON_NUM_THREADS", "1")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()?;
        serde_json::to_writer(child.stdin.take().unwrap(), &row["job"])?;
        let result = child.wait_with_output()?;
        ensure!(
            result.status.success(),
            "weight worker failed: {}",
            result.status
        );
        let fresh: Value = serde_json::from_slice(&result.stdout)?;
        ensure!(
            fresh["results_sha256"] == row["result"]["results_sha256"],
            "repeat result differs from the original pair"
        );
        row["result"] = fresh;
    }
    ensure!(
        hash == digest(&fs::read(&worker)?),
        "worker changed during replay"
    );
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
