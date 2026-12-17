//! Replay the frozen MinMaxScaler comparison. Reject changes to the grid,
//! its physical layout or the order of a pair before computing any ratio.
use super::{
    Measurement, fingerprint::hex, measurement, paired, repeat::check_rate, side, worker_hashes,
};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

mod grid;
mod run;
#[cfg(test)]
mod tests;
pub use run::{archive, run};

const TRAIN: u64 = 32_771;
const HELD: u64 = 65_537;
const WIDTH: u64 = 33;
const LAYOUTS: [&str; 2] = ["Rows", "Columns"];
const TASKS: [&str; 4] = ["Fit", "Transform", "Clip", "Inverse"];
const RUNNER: &str = "25fc7978c0a227351f604cd5b999b0518e08ddac99efa74c839f927809850222";

fn check(result: &Value, scaler: &str, layout: usize, task: usize) -> Result<Measurement> {
    let rows = if task == 0 { TRAIN } else { HELD };
    let strides = |n| if layout == 0 { [WIDTH, 1] } else { [1, n] };
    let grid = &*grid::GRID;
    let (input, output) = [
        (&grid.training, &grid.stats),
        (&grid.raw, &grid.scores),
        (&grid.raw, &grid.clipped),
        (&grid.scores, &grid.raw),
    ][task];
    ensure!(
        result.as_object().is_some_and(|o| o.len() == 8)
            && result["runner_sources_sha256"] == RUNNER
            && result["scaler_sha256"] == scaler,
        "unexpected measurement or scaler sources"
    );
    ensure!(
        result["training_strides"] == json!(strides(TRAIN))
            && result["input_strides"] == json!(strides(rows))
            && result["training_sha256"] == grid.training
            && result["input_sha256"] == *input
            && result["output_sha256"] == *output,
        "wrong layout, input grid, fitted statistics or held-out answers"
    );
    let phase = &result["operation"];
    ensure!(
        phase["trials_ms"].as_array().is_some_and(|t| t.len() == 7),
        "expected seven trials"
    );
    check_rate(phase, rows)?;
    let data = measurement(phase)?;
    ensure!(data[1] > 0. && data[3] >= 0., "invalid RSS");
    Ok(data)
}

pub(super) fn summarize(report: &Value) -> Result<String> {
    // The first rounded map serves as the original candidate and the
    // follow-up baseline. Identify it by both its role and its source.
    let first = &report["runs"][0];
    let build = side(first)?;
    let study = [&run::LAYOUT, &run::PACKED]
        .into_iter()
        .find(|study| first["result"]["scaler_sha256"] == study.scalers[build])
        .context("unknown MinMaxScaler comparison")?;
    render(report, study)
}

fn render(report: &Value, study: &run::Study) -> Result<String> {
    let hashes = worker_hashes(report)?;
    let host = report["host"].as_str().context("missing host")?;
    ensure!(
        report["study"] == "extrema-v1"
            && report["rows"] == TRAIN
            && report["holdout"] == HELD
            && report["features"] == WIDTH
            && report["threads"] == 1
            && host.ends_with(" · release")
            && report.get("repeat").is_none()
            && report.get("artifact").is_none(),
        "expected the one-thread release extrema study"
    );
    let seed = report["order_seed"].as_u64().context("missing seed")?;
    // Pin the actual shuffled launches, not just the seed. Swapping two
    // intact pairs still preserves both the answers and the AB/BA balance.
    let (rounds, expected) = match seed {
        497 => (
            10,
            "d8380a765a8291a0aa5bb450cdf1fc795d3d90da8b20a77f1d6261c6f8ccc075",
        ),
        167 => (
            12,
            "99203921d675af9cdb3cb97270d007a9a7d12f54bb0787ec7d27ab06520f041b",
        ),
        _ => anyhow::bail!("expected order seed 497 or 167"),
    };
    let mut schedule = Sha256::new();
    let runs = report["runs"].as_array().context("missing worker log")?;
    let mut cases: [paired::Case; 8] = Default::default();
    ensure!(runs.len() == 2 * rounds * cases.len(), "wrong worker count");
    for (i, [a, b]) in runs.as_chunks::<2>().0.iter().enumerate() {
        let round = i / cases.len() + 1;
        let job = &a["job"];
        let layout = LAYOUTS
            .iter()
            .position(|s| job["layout"] == *s)
            .context("unknown layout")?;
        let task = TASKS
            .iter()
            .position(|s| job["operation"] == *s)
            .context("unknown task")?;
        let index = task * 2 + layout;
        let case = &mut cases[index];
        let first = side(a)?;
        schedule.update([index as u8, first as u8]);
        ensure!(
            a["round"] == round
                && b["round"] == round
                && *job == b["job"]
                && job["repeats"] == 7
                && job.as_object().is_some_and(|o| o.len() == 3)
                && side(b)? != first
                && case.rounds() + 1 == round,
            "unmatched or duplicate pair at worker {}",
            i * 2 + 1
        );
        let mut pair = [[0.; 4]; 2];
        for (index, row) in [(first, a), (1 - first, b)] {
            pair[index] = check(&row["result"], study.scalers[index], layout, task)
                .with_context(|| format!("round {round}, {job}, build {index}"))?;
        }
        case.push(pair, first);
    }
    ensure!(
        hex(schedule) == expected,
        "different seed-{seed} launch schedule"
    );
    let tables = paired::tables("Layout", &cases, &TASKS, &LAYOUTS)?;
    let [a, b] = hashes.map(|s| &s[..12]);
    let [before, after] = study.revisions.map(|s| &s[..8]);
    let label = study.label;
    Ok(format!(
        "**{label}** · `{before}` → `{after}`\n\n{host}\n\n\
        {} fresh workers · 7 calls each · seed {seed} · baseline `{a}` → current `{b}`\n\n\
        Checked 32,771 training rows, 65,537 independent probes, 33 features, strides and exact answers.\n\n\
        {tables}",
        runs.len()
    ))
}
