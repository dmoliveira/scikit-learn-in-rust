//! An installed vocabulary has two moving parts: the wrapper and the
//! extension. A control must load the chosen pair in both schedule slots.
use super::{Study, check, digest, installed, ratios, sha256};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{collections::BTreeMap, fmt::Write};

#[cfg(test)]
mod tests;

// The archive hash covers the three original files, including all trials,
// in A/B, A/A, B/B order. A fresh replay has its own measurements.
const ARCHIVES: &[(&str, &str, &str)] = &[
    (
        "d731c24",
        "mixed",
        "2c95ed73504dd7f3f5e7de8f582e735b032c4bb9207cbd41cb36d6fa09c51ba7",
    ),
    (
        "d731c24",
        "absent",
        "65b7e717619e0b75fe536ea3b32d8b0b4b5365283b9fc55c54aa9df18cefc729",
    ),
    (
        "c31f5c0",
        "mixed",
        "047d29a4dd303dfc2914bcfa1a66052828a52b1bdca2bcf0d61a9dfc4b26ee9a",
    ),
    (
        "c31f5c0",
        "absent",
        "f3e17eb740af98bd0fd2444070afaadfa4bd6fee8bf0613296085b74eeb3f5f5",
    ),
];

fn triplet(revision: &str, fixture: &str) -> Result<[Vec<u8>; 3]> {
    installed::triplet(&format!("query-{revision}-{fixture}"))
}

pub(super) fn archive() -> Result<()> {
    let mut out = String::new();
    for &(revision, fixture, expected) in ARCHIVES {
        let files = triplet(revision, fixture)?;
        ensure!(
            digest(&files.concat()) == expected,
            "changed {revision} {fixture} query archive"
        );
        let checked = check::read(Study::Query, &files)?;
        writeln!(out, "## {revision} · {fixture}\n\n{}", checked.text)?;
    }
    print!("{out}");
    Ok(())
}

pub(super) fn same_answers(a: &Value, b: &Value) -> bool {
    [
        "inputs_sha256",
        "vocabulary_sha256",
        "query_sha256",
        "csr_sha256",
        "query_entries",
        "max_abs_error",
        "shared_modules_sha256",
        "versions",
    ]
    .iter()
    .all(|key| a[key] == b[key])
}

pub(super) fn schedule(report: &Value) -> Result<()> {
    let mut wheels = installed::Wheels::new(report)?;
    let (widths, queries, expected): (&[(u64, u64)], u64, &str) = match report["study"].as_str() {
        Some("dense-query-v1") => {
            ensure!(
                report["rows"] == 32768
                    && report["fields"] == 8
                    && report["seeds"] == json!([552, 553]),
                "different document generator"
            );
            (
                &[(32, 46995), (512, 51109)],
                8193,
                "f6b5c8e545ca0e1d272bc55842d116022172026ecd3879f66cd79ceba3cbb591",
            )
        }
        Some("dense-query-absent-v1") => {
            ensure!(
                report["rows"] == 8192 && report["query"] == "alternating blank and unknown",
                "different all-absent fixture"
            );
            (
                &[(8192, 0)],
                2048,
                "0bfa7423416a0785aa1ed65b31018375fb229ff5d4ed0b6a088cdb77f13b5690",
            )
        }
        _ => anyhow::bail!("expected a dense query study"),
    };
    ensure!(
        report["holdout"] == queries && report["order_seed"] == 562,
        "expected the registered dense query study"
    );
    let runs = report["runs"].as_array().context("missing runs")?;
    let per_round = 2 * 3 * widths.len();
    ensure!(
        runs.len() == 10 * per_round,
        "expected ten rounds of query pairs"
    );
    let mut cases = BTreeMap::new();
    let mut workload = Vec::with_capacity(runs.len());
    let mut inputs = BTreeMap::new();
    for (i, row) in runs.iter().enumerate() {
        let round = (i / per_round + 1) as u64;
        let job = &row["job"];
        let slot = wheels.check(row, "shared_modules_sha256")?;
        let output = job["output"].as_str().context("missing output")?;
        let width = job["width"].as_u64().context("missing width")?;
        let &(_, entries) = widths
            .iter()
            .find(|&&(n, _)| n == width)
            .context("unexpected width")?;
        ensure!(
            row["round"] == round
                && runs[i / 2 * 2]["job"] == *job
                && matches!(output, "count_i64" | "count_f64" | "tfidf_f64")
                && job["repeats"] == 7
                && job.as_object().is_some_and(|m| m.len() == 3),
            "unexpected query or schedule at worker {}",
            i + 1
        );
        let result = &row["result"];
        let input = sha256(&result["inputs_sha256"])?;
        ensure!(
            *inputs.entry(width).or_insert(input) == input,
            "input changed"
        );
        // Pin the exact launch log and answers, even if all three runs
        // were shuffled or edited identically. Use positional fields so
        // changing JSON object key order cannot change the digest.
        workload.push([
            &row["round"],
            &row["build"],
            &job["output"],
            &job["width"],
            &result["inputs_sha256"],
            &result["vocabulary_sha256"],
            &result["query_sha256"],
            &result["csr_sha256"],
        ]);
        let (first, order) = cases.entry((output, width)).or_insert((result, Vec::new()));
        let limit = if output == "tfidf_f64" { 1e-13 } else { 0. };
        ensure!(
            same_answers(first, result)
                && result.as_object().is_some_and(|m| m.len() == 11)
                && result["query_entries"] == entries
                && result["max_abs_error"]
                    .as_f64()
                    .is_some_and(|e| (0. ..=limit).contains(&e)),
            "different query results or missing measurements"
        );
        installed::phase(&result["transform"], queries)?;
        order.push((round, slot));
    }
    ensure!(
        cases.len() == 3 * widths.len()
            && cases.values().all(|(_, order)| ratios::balanced(order, 10)),
        "expected complete reversed query schedules"
    );
    ensure!(
        digest(&serde_json::to_vec(&workload)?) == expected,
        "launch order, inputs, vocabulary or outputs differ from the registered query study"
    );
    Ok(())
}
