//! The dictionary guard reuses the numeric fixtures of #202 and #566.
//! Fit and query have different sample counts and separate RSS baselines.
use super::{Study, check, digest, installed, ratios};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};

#[cfg(test)]
mod tests;

// A/B, A/A, B/B, in that order, including the original trial bytes.
const ARCHIVE: &str = "81f63a665f8c7a66be4d0cded00185cc53bb4980ad3fc856c23e791020c637a3";

fn triplet() -> Result<[Vec<u8>; 3]> {
    let files = installed::triplet("dictionary-98942542")?;
    ensure!(
        digest(&files.concat()) == ARCHIVE,
        "changed dictionary archive"
    );
    Ok(files)
}

pub(super) fn archive() -> Result<()> {
    print!("{}", check::read(Study::Dictionary, &triplet()?)?.text);
    Ok(())
}

const TRAIN: u64 = 65_536;
const QUERY: u64 = 16_385;
const ORDER: &str = "e737f3e4db508915b7362a5617dc1438e316695d901c75dc770f208670f3b858";
// Inputs and known readings, then the concatenated fixed-width column names.
const FIXTURES: [(u64, &str, &str); 2] = [
    (
        16,
        "9a650cb919baf50130e24f1151e3e68533b8366e265ebd2e1a9ef60c109e42c8",
        "f04e03be1e20607b6202ea8eec4e39b5d5a49f9ef6a6a62f7f46dbc6c2f7dfec",
    ),
    (
        4096,
        "e136ab8eb70f53608c4018480035841fa2c9d6bbd5a08a4851eeeaed214682e9",
        "d24a55f69bfc73cc5a3612bee6911acbf259fab251b3d407da35cf0661190d94",
    ),
];

pub(super) fn same_answers(a: &Value, b: &Value) -> bool {
    [
        "inputs_and_values_sha256",
        "known_entries",
        "vocabulary_sha256",
        "package_sha256",
        "versions",
    ]
    .iter()
    .all(|key| a[key] == b[key])
}

pub(super) fn schedule(report: &Value) -> Result<()> {
    let mut wheels = installed::Wheels::new(report)?;
    let runs = report["runs"].as_array().context("missing runs")?;
    ensure!(
        report["study"] == "dictionary-v1"
            && report["seeds"] == json!([174, 175])
            && report["holdout"] == QUERY
            && report["order_seed"] == 570
            && runs.len() == 40,
        "expected ten rounds of the registered dictionary comparison"
    );
    let mut schedule = Vec::with_capacity(runs.len());
    let mut orders = [Vec::new(), Vec::new()];
    for (i, row) in runs.iter().enumerate() {
        let round = (i / 4 + 1) as u64;
        let slot = wheels.check(row, "package_sha256")?;
        let case = usize::from(row["job"]["sparse"].as_bool().context("missing layout")?);
        let (width, inputs, names) = FIXTURES[case];
        let result = &row["result"];
        ensure!(
            row["round"] == round
                && row["job"] == json!({"rows":TRAIN,"width":width,"sparse":case==1,"repeats":7})
                && result.as_object().is_some_and(|m| m.len() == 9)
                && result["inputs_and_values_sha256"] == inputs
                && result["vocabulary_sha256"] == names
                && result["known_entries"] == 61_684,
            "different job, dictionary or readings at worker {}",
            i + 1
        );
        installed::phase(&result["fit"], TRAIN)?;
        installed::phase(&result["transform"], QUERY)?;
        schedule.push((round, width, slot));
        orders[case].push((round, slot));
    }
    ensure!(
        orders.iter().all(|order| ratios::balanced(order, 10))
            && digest(&serde_json::to_vec(&schedule)?) == ORDER,
        "different dictionary launch order"
    );
    Ok(())
}
