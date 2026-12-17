//! A correct-looking control can still come from a different runner.
//! Bind the observations to the exact input bytes and actual launch order.
use super::{Study, digest, impute, installed, side, summarize, worker_hashes};
use crate::profile_summary::median;
use anyhow::{Context, Result, ensure};
use serde_json::Value;
use std::{collections::BTreeMap, fmt::Write, fs};

pub(super) fn show(study: Study, pairs: &str, aa: &str, bb: &str) -> Result<()> {
    let files = [fs::read(pairs)?, fs::read(aa)?, fs::read(bb)?];
    print!("{}", read(study, &files)?.text);
    Ok(())
}

#[derive(Debug)]
pub(super) struct Comparison {
    pub text: String,
    pub row_loss: Option<bool>,
}

pub(super) fn read(study: Study, [ab, aa, bb]: &[Vec<u8>; 3]) -> Result<Comparison> {
    let source = serde_json::from_slice(ab)?;
    let controls = [serde_json::from_slice(aa)?, serde_json::from_slice(bb)?];
    compare(study, &source, &digest(ab), &controls)
}

fn compare(study: Study, source: &Value, hash: &str, controls: &[Value; 2]) -> Result<Comparison> {
    let workers = worker_hashes(source)?;
    study.schedule(source)?;
    let rows = source["runs"].as_array().context("missing runs")?;
    // Reuse the full checks on trials, medians, memory and worker identity.
    summarize(source)?;
    for (index, control) in controls.iter().enumerate() {
        summarize(control)?;
        let repeat = &control["repeat"];
        ensure!(
            repeat["source_sha256"] == hash
                && repeat["builds"] == source["builds"]
                && repeat["worker_sha256"] == workers[index]
                && (study == Study::Weights || repeat["source_host"] == source["host"]),
            "expected A/A then B/B from this exact A/B report"
        );
        let replay = control["runs"].as_array().context("missing replay")?;
        if study.wrapper().is_some() {
            let slot = rows
                .iter()
                .find(|r| r["build"] == repeat["build"])
                .context("missing slot")?;
            ensure!(
                source["study"] == control["study"]
                    && source["runner_sha256"] == control["runner_sha256"]
                    && source["runner_sources_sha256"] == control["runner_sources_sha256"]
                    && slot["result"]["wrapper_sha256"] == replay[0]["result"]["wrapper_sha256"],
                "different extension driver or wrapper"
            );
        }
        ensure!(
            source["order_seed"] == control["order_seed"] && rows.len() == replay.len(),
            "different schedule"
        );
        for (i, (a, b)) in rows.iter().zip(replay).enumerate() {
            ensure!(
                a["round"] == b["round"]
                    && a["job"] == b["job"]
                    && a["build"] == b["build"]
                    && study.same_answers(&a["result"], &b["result"]),
                "job, slot or numerical result changed at worker {}",
                i + 1
            );
        }
    }

    let (columns, phases): (_, &[_]) = match study {
        Study::Weights => ("Task | Weights", &["operation"]),
        Study::Impute => ("Layout | Phase", &["fit", "transform"]),
        Study::Query => ("Output | Columns", &["transform"]),
        Study::Dictionary => ("Output | Phase", &["fit", "transform"]),
    };
    let mut cases = BTreeMap::<_, [Vec<f64>; 3]>::new();
    for (slot, report) in [source, &controls[0], &controls[1]].into_iter().enumerate() {
        let runs = report["runs"].as_array().context("missing runs")?;
        for pair in runs.as_chunks::<2>().0 {
            let job = &pair[0]["job"];
            let a = side(&pair[0])?;
            for &phase in phases {
                let key = match study {
                    Study::Weights => (
                        job["task"].as_str().context("missing task")?,
                        job["weights"].as_str().context("missing weights")?,
                    ),
                    Study::Impute => (job["layout"].as_str().context("missing layout")?, phase),
                    Study::Dictionary => (
                        if job["sparse"] == true {
                            "CSR, 4,096"
                        } else {
                            "Dense, 16"
                        },
                        phase,
                    ),
                    Study::Query => (
                        job["output"].as_str().context("missing output")?,
                        match job["width"].as_u64() {
                            Some(32) => "32",
                            Some(512) => "512",
                            Some(8192) => "8192",
                            _ => anyhow::bail!("unexpected query width"),
                        },
                    ),
                };
                let time = |i: usize| {
                    pair[i]["result"][phase]["median_ms"]
                        .as_f64()
                        .context("missing median")
                };
                cases.entry(key).or_default()[slot].push(time(a)? / time(1 - a)?);
            }
        }
    }
    let mut out = format!(
        "Seed {} · {} workers per report · matched A/B, A/A and B/B schedules and results\n\
         Median within-round ratios; only A/B compares builds. Above 1 favors B.\n",
        source["order_seed"],
        rows.len()
    );
    let header = if study.wrapper().is_some() {
        out.push_str("Brackets span the middle 95% of all 3,125 block resamples. A clear change must pass 1 and both same-build ranges.\n");
        " A/B | A/A | B/B | B vs A |\n|---|---|---:|---:|---:|---:|---|"
    } else {
        " A/B | A/A | B/B |\n|---|---|---:|---:|---:|---:|"
    };
    writeln!(out, "\n| {columns} | B faster |{header}")?;
    let mut assessment = None;
    for ((case, setting), times) in cases {
        if (case, setting) == ("Rows", "fit") {
            assessment = Some(impute::assessment(&times));
        }
        let wins = times[0].iter().filter(|&&r| r > 1.).count();
        let rounds = times[0].len();
        let comparison = if study.wrapper().is_some() {
            installed::comparison(times)
        } else {
            let [ab, aa, bb] = times.map(median);
            format!("{ab:.4} | {aa:.4} | {bb:.4}")
        };
        writeln!(
            out,
            "| {case} | {setting} | {wins}/{rounds} | {comparison} |"
        )?;
    }
    let row_loss = assessment.map(|(loss, explanation)| {
        out.push_str(&explanation);
        loss
    });
    Ok(Comparison {
        text: out,
        row_loss,
    })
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
    assert!(
        compare(Study::Weights, &source, &hash, &controls)?
            .text
            .contains("Update | Mixed | 5/10 | 1.0003")
    );
    let rows = controls[0]["runs"].as_array_mut().unwrap();
    rows.swap(0, 2);
    rows.swap(1, 3);
    assert!(
        compare(Study::Weights, &source, &hash, &controls)
            .unwrap_err()
            .to_string()
            .contains("worker 1")
    );
    controls[0] = serde_json::from_slice(&load("2-aa")?)?;
    assert!(compare(Study::Weights, &source, &hash, &controls).is_err());
    Ok(())
}
