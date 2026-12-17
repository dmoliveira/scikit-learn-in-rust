//! Pair measurements by job and round. Only use the recorded execution
//! order to check the design of a seeded, order-balanced experiment.
use anyhow::{Context, Result, bail, ensure};
use serde::Deserialize;
use serde_json::Value;
use std::{
    collections::{BTreeMap, BTreeSet},
    fmt::Write,
    fs,
};

pub(crate) mod centroid;
pub(crate) mod curves;
pub(crate) mod dbscan;
pub(crate) mod extrema;
mod fingerprint;
mod frozen;
pub(crate) mod impute;
mod loads;
mod paired;
mod ratios;
mod repeat;
pub(crate) mod robust;
mod study;
pub use repeat::Study;

pub fn show(paths: &[&str]) -> Result<()> {
    ensure!(
        !paths.is_empty(),
        "usage: cargo xtask profile-summary FILE..."
    );
    for path in paths {
        let bytes = fs::read(path).with_context(|| format!("reading {path}"))?;
        let report = serde_json::from_slice(&bytes).with_context(|| format!("parsing {path}"))?;
        let text = summarize(&report).with_context(|| format!("checking {path}"))?;
        println!("## {path}\n\n{text}");
    }
    Ok(())
}

fn median(mut data: Vec<f64>) -> f64 {
    median_in_place(&mut data)
}

fn median_in_place(data: &mut [f64]) -> f64 {
    data.sort_unstable_by(f64::total_cmp);
    let n = data.len();
    f64::midpoint(data[(n - 1) / 2], data[n / 2])
}

const METRICS: [&str; 4] = [
    "Time (ms)",
    "RSS before the call (MiB)",
    "Peak RSS (MiB)",
    "Extra RSS (MiB)",
];
type Measurement = [f64; METRICS.len()];

// Pooling timed calls would give some rounds disproportionate weight.
// Keep the sampled start: median(peak) - median(extra) need not equal it.
fn measurement(phase: &Value) -> Result<Measurement> {
    let number = |key: &str| {
        phase[key]
            .as_f64()
            .with_context(|| format!("missing {key}"))
    };
    let trials: Vec<f64> = serde_json::from_value(phase["trials_ms"].clone())?;
    ensure!(
        !trials.is_empty() && trials.iter().all(|&t| t > 0.),
        "invalid trials"
    );
    let time = median(trials);
    let (start, peak, extra) = (
        number("baseline_mib")?,
        number("peak_mib")?,
        number("extra_mib")?,
    );
    ensure!(
        (time - number("median_ms")?).abs() <= time * 1e-12,
        "inconsistent timing median"
    );
    ensure!(
        start >= 0. && peak >= start && (peak - start - extra).abs() < 1e-9,
        "inconsistent RSS"
    );
    Ok([time, start, peak, extra])
}

type Pair = [Option<Measurement>; 2];
type Evidence<'a> = BTreeMap<&'a str, &'a Value>;

// Stacking profiles share dataset settings across widths, but each width
// has its own matched pair. A null width denotes the serial API.
const WIDTHS: [&str; 2] = ["parallel_fits", "parallel_predictions"];

#[derive(Default)]
struct Case<'a> {
    workers: BTreeSet<(u64, usize)>,
    order: Vec<(u64, usize)>,
    phases: BTreeMap<&'a str, BTreeMap<u64, Pair>>,
    traces: [Vec<loads::Trace>; 2],
    sizes: [Option<BTreeMap<&'a str, u64>>; 2],
    evidence: Option<Evidence<'a>>,
    changed: BTreeSet<&'a str>,
}

impl<'a> Case<'a> {
    fn record(&mut self, run: &'a Value, round: u64, job: &Value) -> Result<()> {
        let build = side(run)?;
        ensure!(
            self.workers.insert((round, build)),
            "duplicate worker in round {round} for {job}"
        );
        self.order.push((round, build));
        let result = run
            .get("result")
            .unwrap_or(run)
            .as_object()
            .context("missing result")?;
        let mut evidence = BTreeMap::new();
        let mut sizes = BTreeMap::new();
        let mut measured = false;
        if let Some(trace) = loads::read(&job["method"], result.get("load_trace"))? {
            self.traces[build].push(trace);
        }
        for (key, value) in result {
            if value.get("trials_ms").is_some() {
                let pair = self
                    .phases
                    .entry(key)
                    .or_default()
                    .entry(round)
                    .or_default();
                if let Some(repeats) = job["repeats"].as_u64() {
                    ensure!(
                        value["trials_ms"]
                            .as_array()
                            .is_some_and(|v| v.len() as u64 == repeats),
                        "unexpected number of trials for {key} in round {round}"
                    );
                }
                pair[build] =
                    Some(measurement(value).with_context(|| format!("{key} in round {round}"))?);
                measured = true;
            } else if !matches!(key.as_str(), "round" | "build" | "job" | "load_trace")
                && !WIDTHS.contains(&key.as_str())
            {
                if key.ends_with("_bytes") {
                    let bytes = value.as_u64().with_context(|| format!("invalid {key}"))?;
                    sizes.insert(key.as_str(), bytes);
                }
                evidence.insert(key.as_str(), value);
            }
        }
        ensure!(measured, "no timed phase for {job} in round {round}");
        // Logical array sizes describe the job, not a sample of process RSS.
        // Show exact integers only when they repeat within each build.
        if let Some(previous) = &self.sizes[build] {
            ensure!(
                *previous == sizes,
                "byte counts changed within a build for {job}"
            );
        } else {
            self.sizes[build] = Some(sizes);
        }
        if let Some(first) = &self.evidence {
            for key in ["inputs_sha256", "input_sha256", "indices_sha256"] {
                ensure!(
                    first.get(key) == evidence.get(key)
                        && first.get("outcome").and_then(|v| v.get(key))
                            == evidence.get("outcome").and_then(|v| v.get(key)),
                    "{key} changed across workers for {job}"
                );
            }
            for &key in first.keys().chain(evidence.keys()) {
                if first.get(key) != evidence.get(key) {
                    self.changed.insert(key);
                }
            }
        } else {
            self.evidence = Some(evidence);
        }
        Ok(())
    }
}

fn side(build: &Value) -> Result<usize> {
    match build["build"].as_str() {
        Some("baseline") => Ok(0),
        Some("current") => Ok(1),
        _ => bail!("expected baseline or current build"),
    }
}

fn sha256(value: &Value) -> Result<&str> {
    let hash = value.as_str().context("missing SHA-256")?;
    ensure!(
        hash.len() == 64 && hash.bytes().all(|b| b.is_ascii_hexdigit()),
        "invalid SHA-256"
    );
    Ok(hash)
}

fn worker_hashes(report: &Value) -> Result<[&str; 2]> {
    let mut hashes = ["", ""];
    for build in report["builds"]
        .as_array()
        .context("expected build hashes")?
    {
        let slot = &mut hashes[side(build)?];
        ensure!(slot.is_empty(), "duplicate build");
        *slot = sha256(&build["sha256"])?;
    }
    ensure!(
        !hashes.contains(&""),
        "comparison requires both baseline and current workers"
    );
    ensure!(
        !hashes[0].eq_ignore_ascii_case(hashes[1]),
        "identical workers measure repeatability only"
    );

    Ok(hashes)
}

fn summarize(report: &Value) -> Result<String> {
    if report["study"] == "robust-v1"
        || report["runs"][0]["result"]["runner_sources_sha256"] == robust::RUNNER
    {
        return robust::summarize(report);
    }
    if report["study"] == "extrema-v1" || report["runs"][0]["result"].get("scaler_sha256").is_some()
    {
        return extrema::summarize(report);
    }
    let control = report.get("repeat").is_some();
    let identity = if control {
        repeat::identity(report)?
    } else {
        let hashes = worker_hashes(report)?;
        format!(
            "baseline `{}` → current `{}`",
            &hashes[0][..12],
            &hashes[1][..12]
        )
    };
    let order_seed = report.get("order_seed").map(u32::deserialize).transpose()?;
    let mut cases = BTreeMap::<(u64, u64, String), Case>::new();
    let runs = report["runs"].as_array().context("expected matched runs")?;
    let mut rounds = 0;
    for run in runs {
        let round = run["round"].as_u64().context("missing round")?;
        ensure!(round > 0, "rounds start at 1");
        rounds = rounds.max(round);
        let mut job = run.get("job").unwrap_or(&report["job"]).clone();
        ensure!(job.is_object(), "missing job settings");
        if report["artifact"] == "driver" {
            // This hash is part of the case key, so changing the extension
            // cannot form a matched pair between two different drivers.
            sha256(&job["extension_sha256"]).context("checking fixed extension")?;
        }
        for key in WIDTHS {
            if let Some(width) = run.get(key) {
                ensure!(job.get(key).is_none_or(|v| v == width), "conflicting {key}");
                job[key] = width.clone();
            }
        }
        // Keep a load series in numeric order (1, 2, 128) without
        // discarding any job settings from the matching key.
        let order = job["method"]["AfterDrops"]
            .as_u64()
            .map(|n| (job["features"].as_u64().unwrap_or(0), n))
            .unwrap_or_default();
        cases
            .entry((order.0, order.1, job.to_string()))
            .or_default()
            .record(run, round, &job)?;
    }
    ensure!(!cases.is_empty(), "no measurements");
    let mut text = format!("{} workers · {rounds} rounds · {identity}", runs.len());
    if report["artifact"] == "extension" {
        let runner = sha256(&report["runner_sha256"]).context("checking extension driver")?;
        write!(text, " (extensions) · shared driver `{}`", &runner[..12])?;
    } else if report["artifact"] == "driver" {
        text.push_str(" (drivers) · fixed extension per case");
    }
    if let Some(threads) = report["threads"].as_u64() {
        let unit = if threads == 1 { "thread" } else { "threads" };
        write!(text, " · {threads} Rayon {unit}")?;
    }
    if let Some(holdout) = report["holdout"].as_u64() {
        write!(text, " · {holdout} held-out rows")?;
    }
    if let Some(seed) = order_seed {
        write!(text, " · order seed {seed}")?;
    }
    text.push_str("\n\n");
    writeln!(text, "### Cases and per-worker evidence\n")?;
    for (index, ((_, _, job), case)) in cases.iter().enumerate() {
        let check = if !case.changed.is_empty() {
            format!(
                "**changed**: {}",
                case.changed.iter().copied().collect::<Vec<_>>().join(", ")
            )
        } else if case.evidence.as_ref().is_none_or(BTreeMap::is_empty) {
            "no per-worker evidence".to_owned()
        } else if !case.traces[0].is_empty() {
            "identical non-measurement fields".to_owned()
        } else {
            "identical non-timing fields".to_owned()
        };
        writeln!(text, "{}. `{job}` — {check}", index + 1)?;
    }
    let mut sizes = String::new();
    for (index, case) in cases.values().enumerate() {
        let [Some(before), Some(after)] = &case.sizes else {
            bail!("missing build in case {}", index + 1);
        };
        ensure!(
            before.keys().eq(after.keys()),
            "unmatched byte fields in case {}",
            index + 1
        );
        for (name, &a) in before {
            let b = after[name];
            let change = i128::from(b) - i128::from(a);
            writeln!(
                sizes,
                "| {} | `{name}` | {a} | {b} | {change:+} |",
                index + 1
            )?;
        }
    }
    if !sizes.is_empty() {
        write!(
            text,
            "\n### Logical bytes (not RSS)\n\n| Case | Field | Baseline | Current | Change |\n|---:|---|---:|---:|---:|\n{sizes}"
        )?;
    }
    let columns = if control {
        writeln!(
            text,
            "\nRepeatability only. A and B are schedule slots for the same executable. Paired change = median(B − A); time ratio = median(A / B)."
        )?;
        "Slot A | Slot B"
    } else {
        writeln!(
            text,
            "\nMedians across rounds. Paired change = median(current − baseline). The time ratio is median(baseline / current); above 1 favors the current build."
        )?;
        "Baseline | Current"
    };
    writeln!(
        text,
        "Starting RSS includes setup; extra RSS is measured from each worker's own start."
    )?;
    let split = if control {
        "Slot A first | Slot B first"
    } else {
        "Baseline first | Current first"
    };
    if order_seed.is_some() {
        writeln!(
            text,
            "\nBrackets give the descriptive 2.5th and 97.5th percentiles across all resamples of five or six two-round blocks. Each block must reverse order. \
             The two launch splits keep the time ratio in the same direction. First / second mixes both orders: even a constant 4× difference gives (4 + ¼)/2 = 2.125."
        )?;
    }
    for (metric, title) in METRICS.iter().enumerate() {
        let (heading, divider) = if metric == 0 && order_seed.is_some() {
            (
                format!(" Time ratio | {split} | First / second |"),
                "---:|---:|---:|---:|",
            )
        } else if metric == 0 {
            (" Time ratio |".to_owned(), "---:|")
        } else {
            (String::new(), "")
        };
        writeln!(
            text,
            "\n### {title}\n\n| Case | Phase | {columns} | Paired change | Lower / equal / higher |{heading}\n|---:|---|---:|---:|---:|---:|{divider}"
        )?;
        for (index, case) in cases.values().enumerate() {
            for (phase, pairs) in &case.phases {
                ensure!(
                    pairs.len() as u64 == rounds,
                    "missing round for {phase} in case {}",
                    index + 1
                );
                let (mut before, mut after, mut changes) = (Vec::new(), Vec::new(), Vec::new());
                let (mut lower, mut higher) = (0, 0);
                for (round, pair) in pairs {
                    let [Some(a), Some(b)] = pair else {
                        bail!(
                            "incomplete pair for {phase} in round {round}, case {}",
                            index + 1
                        );
                    };
                    before.push(a[metric]);
                    after.push(b[metric]);
                    changes.push(b[metric] - a[metric]);
                    lower += usize::from(b[metric] < a[metric]);
                    higher += usize::from(b[metric] > a[metric]);
                }
                let ratio = if metric == 0 {
                    let order = order_seed.map(|_| case.order.as_slice());
                    let mut cell = format!(" {} |", ratios::describe(&before, &after, order)?);
                    if let Some(order) = order {
                        if let Some(launch) = ratios::by_position(&before, &after, order) {
                            write!(
                                cell,
                                " {:.4} | {:.4} | {:.4} |",
                                launch.baseline_first,
                                launch.current_first,
                                launch.first_over_second
                            )?;
                        } else {
                            cell.push_str(" unverified | unverified | unverified |");
                        }
                    }
                    cell
                } else {
                    String::new()
                };
                writeln!(
                    text,
                    "| {} | {phase} | {:.4} | {:.4} | {:+.4} | {lower} / {} / {higher} |{ratio}",
                    index + 1,
                    median(before),
                    median(after),
                    median(changes),
                    pairs.len() - lower - higher
                )?;
            }
        }
    }
    loads::append(&mut text, cases.values().map(|case| &case.traces))?;
    Ok(text)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn report() -> Value {
        let mut runs = vec![];
        for (round, before, after) in [(1, 10, 20), (2, 20, 30), (3, 30, 10)] {
            let mut order = [("baseline", before), ("current", after)];
            if round == 2 {
                order.reverse();
            }
            for (build, time) in order {
                runs.push(json!({
                    "build": build, "round": round, "job": {"repeats": 3, "rows": 100},
                    "result": {
                        "fit": {"trials_ms":[time + 1, time, time - 1], "median_ms": time,
                                "baseline_mib": 2., "peak_mib": 5., "extra_mib": 3.},
                        "outcome":{"input_sha256":"pinned","score":0.75}
                    }
                }));
            }
        }
        json!({
            "builds":[{"build":"baseline","sha256":"a".repeat(64)},
                      {"build":"current","sha256":"b".repeat(64)}],
            "runs": runs
        })
    }

    #[test]
    fn equal_medians_can_hide_two_slower_rounds() -> Result<()> {
        let mut data = report();
        let table = summarize(&data)?;
        // The ratio of medians is 1, but the paired ratios are 1/2, 2/3, 3.
        assert!(table.contains("20.0000 | 20.0000 | +10.0000 | 1 / 0 / 2 | 0.6667 |"));
        assert!(table.contains("5.0000 | 5.0000 | +0.0000 | 0 / 3 / 0"));
        data["runs"][1]["result"]["outcome"]["score"] = json!(0.6);
        assert!(summarize(&data)?.contains("**changed**: outcome"));
        Ok(())
    }

    #[test]
    fn split_columns_keep_build_direction_and_require_reversal() -> Result<()> {
        let mut data = report();
        data["order_seed"] = json!(539);
        data["runs"].as_array_mut().unwrap().truncate(4);
        let text = summarize(&data)?;
        assert!(text.contains("Baseline first | Current first | First / second"));
        // A/B is 10/20 when A starts and 20/30 when B starts. The pooled
        // launch statistic averages 10/20 and 30/20 instead.
        assert!(text.contains("| 0.5833 | 0.5000 | 0.6667 | 1.0000 |"));
        data["runs"].as_array_mut().unwrap().swap(2, 3);
        assert!(summarize(&data)?.contains("| 0.5833 | unverified | unverified | unverified |"));
        Ok(())
    }

    #[test]
    fn extensions_need_two_distinct_libraries_and_one_identified_driver() -> Result<()> {
        let mut data = report();
        data["artifact"] = json!("extension");
        assert!(summarize(&data).is_err());
        data["runner_sha256"] = json!("c".repeat(64));
        assert!(summarize(&data)?.contains("(extensions) · shared driver `cccccccccccc`"));
        data["builds"][1]["sha256"] = data["builds"][0]["sha256"].clone();
        assert!(summarize(&data).is_err());
        Ok(())
    }

    #[test]
    fn driver_pairs_hold_the_measured_extension_fixed() -> Result<()> {
        let mut data = report();
        data["artifact"] = json!("driver");
        assert!(summarize(&data).is_err());
        for run in data["runs"].as_array_mut().unwrap() {
            run["job"]["extension_sha256"] = json!("d".repeat(64));
        }
        assert!(summarize(&data)?.contains("(drivers) · fixed extension per case"));
        data["runs"][1]["job"]["extension_sha256"] = json!("e".repeat(64));
        assert!(summarize(&data).is_err());
        Ok(())
    }

    #[test]
    fn exact_payloads_follow_the_build_even_when_worker_order_reverses() -> Result<()> {
        let mut data = report();
        for run in data["runs"].as_array_mut().unwrap() {
            let bytes = if run["build"] == "baseline" {
                67_897_344
            } else {
                0
            };
            run["result"]["retained_bytes"] = json!(bytes);
        }
        assert!(summarize(&data)?.contains("`retained_bytes` | 67897344 | 0 | -67897344"));
        data["runs"][2]["result"]["retained_bytes"] = json!(1);
        assert!(summarize(&data).is_err());
        Ok(())
    }

    #[test]
    fn serial_and_bounded_workers_are_separate_cases() -> Result<()> {
        let data: Value =
            serde_json::from_str(include_str!("../../docs/profiles/stacking-kfold.json"))?;
        let text = summarize(&data)?;
        assert!(text.contains("32 workers · 4 rounds"));
        assert_eq!(text.matches("| fit |").count(), 4 * METRICS.len());
        assert!(text.contains("\"parallel_fits\":null"));
        assert!(text.contains("\"parallel_fits\":4"));
        Ok(())
    }

    #[test]
    fn starting_rss_cannot_be_reconstructed_from_two_other_medians() -> Result<()> {
        let mut data = report();
        for run in data["runs"].as_array_mut().unwrap() {
            if run["build"] == "current" {
                let index = run["round"].as_u64().unwrap() as usize - 1;
                let (start, peak) = [(1, 10), (3, 4), (7, 12)][index];
                let fit = &mut run["result"]["fit"];
                fit["baseline_mib"] = json!(start);
                fit["peak_mib"] = json!(peak);
                fit["extra_mib"] = json!(peak - start);
            }
        }
        let text = summarize(&data)?;
        // Median start is 3; subtracting medians would give 10 - 5 = 5.
        let table = text.split_once("RSS before the call (MiB)").unwrap().1;
        assert!(
            table
                .split_once("###")
                .unwrap()
                .0
                .contains("2.0000 | 3.0000 | +1.0000 | 1 / 0 / 2")
        );
        Ok(())
    }

    #[test]
    fn compare_drops_within_a_worker_and_check_intermediate_readings() -> Result<()> {
        let mut data = report();
        for run in data["runs"].as_array_mut().unwrap() {
            run["job"]["method"] = json!({"AfterDrops": 3});
            let i = run["round"].as_u64().unwrap() as usize - 1;
            let (start, first) = [(10, 20), (20, 30), (30, 10)][i];
            run["result"]["load_trace"] = json!({
                "start_mib": start, "live_mib": [40, 40, 40], "dropped_mib": [first, 24, 22]
            });
        }
        let text = summarize(&data)?;
        // The two medians agree at 20 but two of three workers grew by 10.
        assert!(text.contains("baseline | 1 | 40.0000 | 20.0000 | +10.0000 | 1 / 0 / 2"));
        assert!(text.contains("current | 3 | 40.0000 | 22.0000 | -2.0000 | 3 / 0 / 0 | +2.0000"));
        assert!(!text.contains("**changed**"));
        for invalid in [json!([40, 40]), json!([40, -1, 40])] {
            data["runs"][0]["result"]["load_trace"]["live_mib"] = invalid;
            assert!(summarize(&data).is_err());
        }
        data["runs"][0]["result"]
            .as_object_mut()
            .unwrap()
            .remove("load_trace");
        assert!(summarize(&data).is_err());
        Ok(())
    }

    #[test]
    fn refuse_unmatched_inputs_missing_pairs_or_inconsistent_measurements() {
        for (path, value) in [
            ("/builds/1/sha256", json!("a".repeat(64))),
            ("/runs/0/build", json!("current")),
            ("/runs/0/round", json!(4)),
            ("/runs/0/job/rows", json!(101)),
            ("/runs/0/result/outcome/input_sha256", json!("different")),
            ("/runs/0/result/fit/trials_ms", json!([10, 10])),
            ("/runs/0/result/fit/median_ms", json!(11)),
            ("/runs/0/result/fit/extra_mib", json!(4)),
        ] {
            let mut data = report();
            *data.pointer_mut(path).unwrap() = value;
            assert!(summarize(&data).is_err(), "{path}");
        }
    }
}
