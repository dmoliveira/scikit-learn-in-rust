//! A load trace follows one process. Pair its post-drop readings before
//! summarizing rounds; the initial model and saved payload stay resident.
use super::median;
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use serde_json::Value;
use std::fmt::Write;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Trace {
    start_mib: f64,
    live_mib: Vec<f64>,
    dropped_mib: Vec<f64>,
}

pub(super) fn read(method: &Value, value: Option<&Value>) -> Result<Option<Trace>> {
    let Some(count) = method.get("AfterDrops") else {
        ensure!(value.is_none(), "unexpected load trace");
        return Ok(None);
    };
    let n = count.as_u64().context("invalid number of prior drops")?;
    let trace = Trace::deserialize(value.context("missing load trace")?)?;
    ensure!(
        trace.live_mib.len() as u64 == n && trace.dropped_mib.len() as u64 == n,
        "expected {n} live and post-drop RSS samples"
    );
    ensure!(
        trace.start_mib >= 0.
            && trace
                .live_mib
                .iter()
                .chain(&trace.dropped_mib)
                .all(|&v| v >= 0.),
        "invalid RSS reading in load trace"
    );
    Ok(Some(trace))
}

pub(super) fn append<'a>(
    text: &mut String,
    cases: impl Iterator<Item = &'a [Vec<Trace>; 2]>,
) -> Result<()> {
    let mut header = false;
    for (case, sides) in cases.enumerate() {
        for (build, traces) in ["baseline", "current"].into_iter().zip(sides) {
            let Some(first) = traces.first() else {
                continue;
            };
            let n = first.dropped_mib.len();
            if n == 0 {
                continue;
            }
            if !header {
                writeln!(text, "\n### Repeated loads in one process\n")?;
                writeln!(
                    text,
                    "Live RSS is sampled just before releasing each model or buffer. Δ compares post-drop RSS to the previous displayed drop; total Δ uses the start of the trace. Both differences are computed per worker before taking medians across rounds. Timed calls always load the model.\n"
                )?;
                writeln!(
                    text,
                    "| Case | Build | Drop | Live MiB | After drop MiB | Δ MiB | Lower / equal / higher | Total Δ MiB |\n|---:|---|---:|---:|---:|---:|---:|---:|"
                )?;
                header = true;
            }
            let mut previous = 0;
            for k in (1..=n).filter(|k| k.is_power_of_two() || *k == n) {
                let mut changes = Vec::with_capacity(traces.len());
                for trace in traces {
                    let before = if previous == 0 {
                        trace.start_mib
                    } else {
                        trace.dropped_mib[previous - 1]
                    };
                    changes.push(trace.dropped_mib[k - 1] - before);
                }
                let lower = changes.iter().filter(|&&v| v < 0.).count();
                let higher = changes.iter().filter(|&&v| v > 0.).count();
                writeln!(
                    text,
                    "| {} | {build} | {k} | {:.4} | {:.4} | {:+.4} | {lower} / {} / {higher} | {:+.4} |",
                    case + 1,
                    median(traces.iter().map(|t| t.live_mib[k - 1]).collect()),
                    median(traces.iter().map(|t| t.dropped_mib[k - 1]).collect()),
                    median(changes),
                    traces.len() - lower - higher,
                    median(
                        traces
                            .iter()
                            .map(|t| t.dropped_mib[k - 1] - t.start_mib)
                            .collect()
                    )
                )?;
                previous = k;
            }
        }
    }
    Ok(())
}
