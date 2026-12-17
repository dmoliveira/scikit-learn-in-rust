//! Replay the frozen MinMaxScaler comparison. Reject changes to the grid,
//! its physical layout or the order of a pair before computing any ratio.
use super::{
    Measurement, fingerprint::hex, measurement, median, ratios, repeat::check_rate, side,
    worker_hashes,
};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::fmt::Write;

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

#[derive(Default)]
struct Case {
    pairs: Vec<[Measurement; 2]>,
    order: Vec<(u64, usize)>,
}

impl Case {
    fn render(&self, key: &str, times: &mut String, memory: &mut String) -> Result<()> {
        let n = self.pairs.len();
        ensure!(
            ratios::balanced(&self.order, n),
            "incomplete reversed blocks for {key}"
        );
        let values =
            |side: usize, k: usize| self.pairs.iter().map(|p| p[side][k]).collect::<Vec<_>>();
        let delta = |k: usize| median(self.pairs.iter().map(|[a, b]| b[k] - a[k]).collect());
        let (a, b) = (values(0, 0), values(1, 0));
        let wins = self.pairs.iter().filter(|[a, b]| b[0] < a[0]).count();
        let ratio = ratios::describe(&a, &b, Some(&self.order))?;
        let position = ratios::by_position(&a, &b, &self.order).context("missing launch ratio")?;
        let split = |first| {
            median(
                self.pairs
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| self.order[2 * i].1 == first)
                    .map(|(_, [a, b])| a[0] / b[0])
                    .collect(),
            )
        };
        writeln!(
            times,
            "| {key} | {:.4} | {:.4} | {:+.4} | {wins}/{n} | {ratio} | {:.4} | {:.4} | {position:.4} |",
            median(a),
            median(b),
            delta(0),
            split(0),
            split(1)
        )?;
        write!(memory, "| {key} |")?;
        for k in 1..=3 {
            write!(
                memory,
                " {:.3} → {:.3} ({:+.3}) |",
                median(values(0, k)),
                median(values(1, k)),
                delta(k)
            )?;
        }
        writeln!(memory)?;
        Ok(())
    }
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
    let mut cases: [Case; 8] = Default::default();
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
                && case.pairs.len() + 1 == round,
            "unmatched or duplicate pair at worker {}",
            i * 2 + 1
        );
        let mut pair = [[0.; 4]; 2];
        for (index, row) in [(first, a), (1 - first, b)] {
            pair[index] = check(&row["result"], study.scalers[index], layout, task)
                .with_context(|| format!("round {round}, {job}, build {index}"))?;
            case.order.push((round as u64, index));
        }
        case.pairs.push(pair);
    }
    ensure!(
        hex(schedule) == expected,
        "different seed-{seed} launch schedule"
    );
    let mut times = String::new();
    let mut memory = String::new();
    for (i, case) in cases.iter().enumerate() {
        let key = format!("{} | {}", TASKS[i / 2], LAYOUTS[i % 2]);
        case.render(&key, &mut times, &mut memory)?;
    }
    let [a, b] = hashes.map(|s| &s[..12]);
    let [before, after] = study.revisions.map(|s| &s[..8]);
    let label = study.label;
    Ok(format!(
        "**{label}** · `{before}` → `{after}`\n\n{host}\n\n\
        {} fresh workers · 7 calls each · seed {seed} · baseline `{a}` → current `{b}`\n\n\
        Checked 32,771 training rows, 65,537 independent probes, 33 features, strides and exact answers.\n\n\
        ### Time (ms)\n\n\
        Medians of paired baseline/current ratios; above 1 favors current. Brackets cover the middle 95% of all resampled reversed blocks. \
        Wins count faster current workers. Split columns keep the same ratio by launch order. \
        First/second mixes both builds; even a constant 4× speedup gives (4 + ¼)/2 = 2.125.\n\n\
        | Operation | Layout | Baseline | Current | Paired Δ | Wins | Ratio [range] | Baseline first | Current first | First/second |\n\
        |---|---|---:|---:|---:|---:|---:|---:|---:|---:|\n{times}\n\
        ### RSS (MiB)\n\n\
        Baseline → current (median paired change). Extra is measured from each worker’s own start.\n\n\
        | Operation | Layout | Start | Peak | Extra |\n\
        |---|---|---:|---:|---:|\n{memory}",
        runs.len()
    ))
}
