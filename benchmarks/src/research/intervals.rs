//! Marginal coverage can conceal a group that misses half of its answers.
use super::{interpreter, native_worker, new_report, run, worker};
use anyhow::{Context, Result, ensure};
use clap::Parser;
use serde::Deserialize;
use std::{env, fmt::Write, fs, path::PathBuf, process::Command};

const PUBLISHED: &str = "docs/research/intervals-bb8fd29b.json";

#[derive(Parser)]
#[command(
    bin_name = "cargo xtask intervals",
    about = "Replay MAPIE intervals against Rust Ridge, including group coverage and delayed forecasts."
)]
struct Options {
    /// Replay a different report alongside the historical control.
    #[arg(long, value_name = "FILE")]
    check: Option<PathBuf>,
    /// Generate a new MAPIE report instead of checking the published results.
    #[arg(long, value_name = "FILE", conflicts_with = "check")]
    output: Option<PathBuf>,
}

pub fn intervals() -> Result<()> {
    let options = Options::parse_from(env::args().skip(1));
    let (path, mut cmd, flag) = if let Some(path) = options.output {
        new_report(&path)?;
        (path, worker("intervals")?, "--output")
    } else {
        let path = options.check.unwrap_or_else(|| PUBLISHED.into());
        ensure!(path.is_file(), "missing study: {}", path.display());
        (path, native_worker("check-intervals")?, "--")
    };

    // Use the already pinned NumPy, SciPy and scikit-learn. Only this
    // worker sees MAPIE, even if the reference environment is shared.
    let packages = env::current_dir()?.join("target/mapie-1.6.0");
    run(Command::new("uv")
        .args(["pip", "install", "--quiet", "--no-deps", "--python"])
        .arg(interpreter())
        .arg("--target")
        .arg(&packages)
        .arg("mapie==1.6.0"))?;
    run(cmd.arg(packages.canonicalize()?).arg(flag).arg(&path))?;
    let report: Report = serde_json::from_slice(&fs::read(path)?)?;
    let archive: Forecasts = serde_json::from_slice(&fs::read("docs/streams/intervals.json")?)?;
    print!("{}{}", report.results.summary()?, archive.edge()?);
    Ok(())
}

#[derive(Deserialize)]
struct Report {
    results: Results,
}

#[derive(Deserialize)]
struct Results {
    trials: Vec<Trial>,
    late_pairs: Pairs,
    coverage: f64,
}

#[derive(Deserialize)]
struct Trial {
    iid: Exchangeable,
    shift: Shift,
}

#[derive(Deserialize)]
struct Exchangeable {
    split199: Groups,
}

// The study serializes these fields in order as a four-element array.
#[derive(Clone, Copy, Deserialize)]
struct Metrics {
    rows: usize,
    coverage: f64,
    width: f64,
    score: f64,
}

#[derive(Deserialize)]
struct Groups {
    all: Metrics,
    low_noise: Metrics,
    high_noise: Metrics,
}

#[derive(Deserialize)]
struct Shift {
    rolling19: Period,
    delayed19: Period,
}

#[derive(Deserialize)]
struct Period {
    late: Metrics,
}

#[derive(Deserialize)]
struct Pairs {
    shift_delayed19_minus_rolling19: Change,
}

#[derive(Deserialize)]
struct Change {
    difference: [f64; 3],
    interval: [[f64; 2]; 3],
}

fn covered(group: Metrics) -> Result<usize> {
    let (n, fraction) = (group.rows, group.coverage);
    let count = n as f64 * fraction;
    ensure!(
        n > 0 && n <= 400 && (0.0..=1.).contains(&fraction) && (count - count.round()).abs() < 1e-8,
        "invalid covered count: {fraction} of {n}"
    );
    Ok(count.round() as usize)
}

impl Results {
    fn summary(&self) -> Result<String> {
        ensure!(self.trials.len() == 40, "expected 40 matched simulations");
        let mut counts = [(0, 0, 0.); 3];
        let mut late = [0_usize; 2];
        let mut changes = [0.; 3];
        for trial in &self.trials {
            let Groups {
                all,
                low_noise,
                high_noise,
            } = trial.iid.split199;
            let groups = [all, low_noise, high_noise];
            let hits = [covered(all)?, covered(low_noise)?, covered(high_noise)?];
            ensure!(
                all.rows == 400
                    && low_noise.rows + high_noise.rows == all.rows
                    && hits[1] + hits[2] == hits[0],
                "noise groups must partition the covered and held-out rows"
            );
            for (i, (count, rows, sum)) in counts.iter_mut().enumerate() {
                *count += hits[i];
                *rows += groups[i].rows;
                *sum += groups[i].coverage;
            }
            let one = trial.shift.rolling19.late;
            let six = trial.shift.delayed19.late;
            ensure!(
                one.rows == 200 && six.rows == one.rows,
                "unmatched late rows"
            );
            late[0] += covered(one)?;
            late[1] += covered(six)?;
            changes[0] += six.coverage - one.coverage;
            changes[1] += six.width - one.width;
            changes[2] += six.score - one.score;
        }
        let n = self.trials.len() as f64;
        ensure!(
            (counts[0].2 / n - self.coverage).abs() < 1e-10,
            "incorrect mean coverage"
        );
        let mut text =
            String::from("90% split interval · pooled rows vs equal weight per simulation\n");
        for (group, (hits, rows, sum)) in ["All", "Lower noise", "Higher noise"]
            .into_iter()
            .zip(counts)
        {
            writeln!(
                text,
                "  {group}: {hits}/{rows} ({:.2}% pooled), {:.2}% mean",
                100. * hits as f64 / rows as f64,
                100. * sum / n
            )?;
        }
        writeln!(
            text,
            "After the shift · answers after 1 vs 6 issues: {:.4}% → {:.4}% covered",
            100. * late[0] as f64 / (200. * n),
            100. * late[1] as f64 / (200. * n)
        )?;
        let paired = &self.late_pairs.shift_delayed19_minus_rolling19;
        for (i, metric) in [
            "Coverage (percentage points)",
            "Width",
            "Score (lower is better)",
        ]
        .iter()
        .enumerate()
        {
            let change = changes[i] / n;
            ensure!(
                (change - paired.difference[i]).abs() < 1e-10,
                "incorrect paired {metric}"
            );
            let [lo, hi] = paired.interval[i];
            let scale = if i == 0 { 100. } else { 1. };
            writeln!(
                text,
                "  {metric}: {:+.4} [{:+.4}, {:+.4}]",
                scale * change,
                scale * lo,
                scale * hi
            )?;
        }
        writeln!(
            text,
            "Changes are six minus one; ranges resample whole simulations in pairs."
        )?;
        Ok(text)
    }
}

#[derive(Deserialize)]
struct Forecasts {
    feeds: std::collections::BTreeMap<String, Feed>,
}

#[derive(Deserialize)]
struct Feed {
    forecasts: Vec<Forecast>,
}

#[derive(Deserialize)]
struct Forecast {
    issue_minute: usize,
    observed: f64,
    persistence: Estimate,
}

#[derive(Deserialize)]
struct Estimate {
    center: f64,
    error: f64,
    rolling: f64,
}

impl Forecasts {
    fn edge(&self) -> Result<String> {
        let mut text = String::new();
        for row in &self
            .feeds
            .get("weather")
            .context("missing weather feed")?
            .forecasts
        {
            let Estimate {
                center,
                error,
                rolling,
            } = row.persistence;
            let raw = (center - row.observed).abs();
            ensure!(
                error == (raw * 1e6).round() / 1e6,
                "incorrect stream rounding"
            );
            if (raw <= rolling) != (error <= rolling) {
                writeln!(
                    text,
                    "Weather minute {} · persistence: raw error {raw} rounds to {error}°C; rolling radius {rolling}°C ({}).",
                    row.issue_minute,
                    if error <= rolling {
                        "covered"
                    } else {
                        "missed"
                    }
                )?;
            }
        }
        Ok(text)
    }
}

#[test]
fn weighting_rows_and_simulations_answers_different_questions() -> Result<()> {
    let mut report: Report = serde_json::from_str(include_str!(
        "../../../docs/research/intervals-bb8fd29b.json"
    ))?;
    let results = &mut report.results;
    let summary = results.summary()?;
    assert!(summary.contains("1617/3244 (49.85% pooled), 49.63% mean"));
    assert!(summary.contains("-3.2625") && summary.contains("+0.7723"));
    results.trials[0].iid.split199.high_noise.coverage = 0.333333;
    assert!(results.summary().is_err());
    Ok(())
}

#[test]
fn rounding_can_put_a_forecast_exactly_on_the_inclusive_edge() -> Result<()> {
    let recorded: Forecasts =
        serde_json::from_str(include_str!("../../../docs/streams/intervals.json"))?;
    let changes = recorded.edge()?;
    assert_eq!(changes.lines().count(), 1);
    assert!(changes.contains("minute 543") && changes.contains("0.3°C (covered)"));
    Ok(())
}
