//! A correct-looking control can still come from a different runner.
//! Bind the observations to the exact input bytes and actual launch order.
use super::{digest, schedule, side, summarize, worker_hashes};
use crate::profile_summary::median;
use anyhow::{Context, Result, ensure};
use serde_json::Value;
use std::{collections::BTreeMap, fmt::Write, fs};

pub(super) fn show(pairs: &str, aa: &str, bb: &str) -> Result<()> {
    let bytes = fs::read(pairs)?;
    let source = serde_json::from_slice(&bytes)?;
    let controls = [
        serde_json::from_slice(&fs::read(aa)?)?,
        serde_json::from_slice(&fs::read(bb)?)?,
    ];
    print!("{}", compare(&source, &digest(&bytes), &controls)?);
    Ok(())
}

fn compare(source: &Value, hash: &str, controls: &[Value; 2]) -> Result<String> {
    let workers = worker_hashes(source)?;
    schedule(source)?;
    let rows = source["runs"].as_array().context("missing runs")?;
    // Reuse the full checks on trials, medians, memory and worker identity.
    summarize(source)?;
    for (index, control) in controls.iter().enumerate() {
        summarize(control)?;
        let repeat = &control["repeat"];
        ensure!(
            repeat["source_sha256"] == hash
                && repeat["builds"] == source["builds"]
                && repeat["worker_sha256"] == workers[index],
            "expected A/A then B/B from this exact A/B report"
        );
        let replay = control["runs"].as_array().context("missing replay")?;
        ensure!(
            source["order_seed"] == control["order_seed"] && rows.len() == replay.len(),
            "different schedule"
        );
        for (i, (a, b)) in rows.iter().zip(replay).enumerate() {
            ensure!(
                a["round"] == b["round"]
                    && a["job"] == b["job"]
                    && a["build"] == b["build"]
                    && a["result"]["results_sha256"] == b["result"]["results_sha256"],
                "job, slot or numerical result changed at worker {}",
                i + 1
            );
        }
    }

    let mut cases = BTreeMap::<_, [Vec<f64>; 3]>::new();
    for (slot, report) in [source, &controls[0], &controls[1]].into_iter().enumerate() {
        let runs = report["runs"].as_array().context("missing runs")?;
        for pair in runs.as_chunks::<2>().0 {
            let job = &pair[0]["job"];
            let key = (
                job["task"].as_str().context("missing task")?,
                job["weights"].as_str().context("missing weights")?,
            );
            let time = |i: usize| {
                pair[i]["result"]["operation"]["median_ms"]
                    .as_f64()
                    .context("missing median")
            };
            let a = side(&pair[0])?;
            cases.entry(key).or_default()[slot].push(time(a)? / time(1 - a)?);
        }
    }
    let mut out = format!(
        "Seed {} · {} workers per report · matched A/B, A/A and B/B schedules and results\n\
         Median within-round ratios; only A/B compares builds. Above 1 favors B.\n\n\
         | Task | Weights | B faster | A/B | A/A | B/B |\n|---|---|---:|---:|---:|---:|\n",
        source["order_seed"],
        rows.len()
    );
    for ((task, weights), times) in cases {
        let wins = times[0].iter().filter(|&&r| r > 1.).count();
        let rounds = times[0].len();
        let [ab, aa, bb] = times.map(median);
        writeln!(
            out,
            "| {task} | {weights} | {wins}/{rounds} | {ab:.4} | {aa:.4} | {bb:.4} |"
        )?;
    }
    Ok(out)
}

#[test]
fn a_valid_control_from_another_allocation_or_case_order_is_not_a_match() -> Result<()> {
    let load = |suffix: &str| -> Result<Vec<u8>> {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../docs/profiles");
        Ok(fs::read(
            root.join(format!("weights-control-{suffix}-154.json")),
        )?)
    };
    let bytes = load("1-ab")?;
    let source = serde_json::from_slice(&bytes)?;
    let hash = digest(&bytes);
    let mut controls = [
        serde_json::from_slice(&load("1-aa")?)?,
        serde_json::from_slice(&load("1-bb")?)?,
    ];
    assert!(compare(&source, &hash, &controls)?.contains("Update | Mixed | 5/10 | 1.0003"));
    let rows = controls[0]["runs"].as_array_mut().unwrap();
    rows.swap(0, 2);
    rows.swap(1, 3);
    assert!(
        compare(&source, &hash, &controls)
            .unwrap_err()
            .to_string()
            .contains("worker 1")
    );
    controls[0] = serde_json::from_slice(&load("2-aa")?)?;
    assert!(compare(&source, &hash, &controls).is_err());
    Ok(())
}
