//! End-to-end replay of the frozen delayed-level-vs-change study. The
//! calendar determines which dates count before the losses are examined.
use super::{Calendar, DAY, Day, Feed, MINUTE, Manifest, answers, audit, digest, write_new};
use anyhow::{Context, Result, ensure};
use serde::Serialize;
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
};

mod blocks;
mod pairs;
// Same NumPy-compatible bounded draws as the histogram feature sampler.
#[path = "../../../../../src/ensemble/histogram/features/pcg.rs"]
mod pcg;
mod rehearsal;
mod scores;
#[cfg(test)]
mod tests;

const PROTOCOL: &str = "08c6dc557bcb6b88765bdb6194df86815bf97ed757971b410bf07cdd71cab44f";
const START: i64 = 1_797_465_600_000; // 2026-12-17 00:00 UTC
const DEVELOPMENT: usize = 14;
const MIN_DAYS: usize = 12;

#[derive(clap::Args)]
pub(in crate::streams) struct Settings {
    /// Completed captures in chronological order. Defaults to the 600-minute pilot.
    directories: Vec<PathBuf>,
    /// Apply the frozen rule, starting in the first minute of 17 December 2026 UTC.
    #[arg(long, requires = "directories")]
    evaluation: bool,
    /// Generate and replay 36 artificial days in temporary storage.
    #[arg(long, conflicts_with_all = ["directories", "evaluation"])]
    rehearsal: bool,
    /// Replay alternating weather with 383 or 384 attempts on one day.
    #[arg(long, value_name = "ATTEMPTS", value_parser = clap::value_parser!(u16).range(383..=384),
        conflicts_with_all = ["directories", "evaluation", "rehearsal"])]
    weather_control: Option<u16>,
    /// Check every answer in a reference JSONL, including warm-up.
    #[arg(long)]
    check_pairs: Option<PathBuf>,
    /// Also save the daily contrasts, subgroups and endpoints to a new JSON file.
    #[arg(long)]
    output: Option<PathBuf>,
}

impl Settings {
    pub(in crate::streams) fn run(mut self) -> Result<()> {
        let plan = crate::streams::read_bounded(Path::new("docs/streams/replication.json"), 8192)?;
        ensure!(
            digest(&plan) == PROTOCOL,
            "the frozen forecast protocol has changed"
        );
        if self.rehearsal {
            let temporary = tempfile::tempdir()?;
            let paths = rehearsal::record(temporary.path())?;
            return self.show(&paths, Mode::Rehearsal);
        }
        if let Some(attempts) = self.weather_control {
            let temporary = tempfile::tempdir()?;
            let paths = rehearsal::weather(temporary.path(), attempts)?;
            return self.show(&paths, Mode::WeatherControl);
        }
        if self.directories.is_empty() {
            self.directories.push("docs/streams/capture".into());
        }
        let mode = if self.evaluation {
            Mode::Evaluation
        } else {
            Mode::Pilot
        };
        self.show(&self.directories, mode)
    }

    fn show(&self, paths: &[PathBuf], mode: Mode) -> Result<()> {
        let study = replay(paths, mode, self.check_pairs.as_deref())?;
        if let Some(path) = &self.output {
            write_new(path, &study)?;
        }
        study.show();
        Ok(())
    }
}

#[derive(Clone, Copy, Serialize)]
#[serde(rename_all = "snake_case")]
enum Mode {
    Pilot,
    Evaluation,
    Rehearsal,
    WeatherControl,
}

#[derive(Serialize)]
struct Study {
    mode: Mode,
    protocol_sha256: &'static str,
    captures: Vec<Manifest>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pair_log: Option<pairs::Checked>,
    feeds: BTreeMap<Feed, ResultByFeed>,
}

#[derive(Serialize)]
struct ResultByFeed {
    unit: &'static str,
    accepted: usize,
    missing: BTreeMap<&'static str, usize>,
    complete_days: usize,
    full_window: bool,
    practical_mae: f64,
    horizons: BTreeMap<usize, scores::Horizon>,
}

struct Window {
    start: usize,
    end: usize,
    complete: usize,
    full: bool,
}

impl Window {
    fn new(days: &[&Day], scheduled_days: usize, mode: Mode) -> Self {
        let eligible = |a, b| {
            days.iter()
                .take(b)
                .skip(a)
                .filter(|d| d.meets_daily_minima)
                .count()
        };
        if matches!(mode, Mode::Pilot) {
            return Self {
                start: 0,
                end: days.len(),
                complete: eligible(0, days.len()),
                full: false,
            };
        }
        // Never extend a good feed just because another feed needs more time.
        // Extend in whole weeks only after reaching the scheduled follow-up.
        let mut end = DEVELOPMENT + 14;
        let mut complete = eligible(DEVELOPMENT, end);
        while scheduled_days > end && complete < MIN_DAYS {
            complete += eligible(end, end + 7);
            end += 7;
        }
        let attempted = |i: usize| days.get(i).is_some_and(|d| d.attempted > 0);
        let full = scheduled_days > end && (0..DEVELOPMENT).all(attempted) && attempted(end);
        Self {
            start: DEVELOPMENT,
            end,
            complete,
            full,
        }
    }
}

fn replay(paths: &[PathBuf], mode: Mode, log: Option<&Path>) -> Result<Study> {
    let calendar = audit(paths)?;
    let first = calendar.captures[0].start_ms;
    if !matches!(mode, Mode::Pilot) {
        ensure!(
            (START..START + MINUTE).contains(&first),
            "evaluation requires the frozen UTC start"
        );
    }
    // Ignore a late wake-up. Only the scheduled last slot counts.
    let last = calendar.captures.last().unwrap();
    let until = (last.start_ms / MINUTE + i64::from(last.minutes)) * MINUTE;
    let scheduled_days = (until / DAY - first / DAY) as usize;
    let mut source = log.map(pairs::Log::open).transpose()?;
    let mut feeds = BTreeMap::new();
    for (feed, series) in calendar.feeds {
        let days: Vec<_> = series.days.values().collect();
        let window = Window::new(&days, scheduled_days, mode);
        let practical_mae = match feed {
            Feed::Weather => 0.02,
            Feed::Traffic => 2.,
            Feed::Bikes => 0.05,
        };
        let mut horizons = BTreeMap::new();
        for h in [feed.horizon(), 5] {
            let result = scores::horizon(feed, h, &series, &window, practical_mae, source.as_mut())
                .with_context(|| format!("{feed:?} at horizon {h}"))?;
            horizons.insert(h, result);
        }
        feeds.insert(
            feed,
            ResultByFeed {
                unit: series.unit,
                accepted: series.rows.len(),
                missing: series.missing,
                complete_days: window.complete,
                full_window: window.full,
                practical_mae,
                horizons,
            },
        );
    }
    Ok(Study {
        mode,
        protocol_sha256: PROTOCOL,
        captures: calendar.captures,
        pair_log: source.map(pairs::Log::finish).transpose()?,
        feeds,
    })
}

impl Study {
    fn show(&self) {
        let title = match self.mode {
            Mode::Pilot => "Pilot · descriptive only; no evaluation decision",
            Mode::Evaluation => "Evaluation · forecasts grouped by UTC issue date",
            Mode::Rehearsal => "Synthetic rehearsal · 36 artificial days, not a live result",
            Mode::WeatherControl => "Synthetic weather · one failed request or one skipped slot?",
        };
        println!("### {title}\n");
        let displayed = || {
            self.feeds.iter().filter(|(feed, _)| {
                !matches!(self.mode, Mode::WeatherControl) || **feed == Feed::Weather
            })
        };
        if matches!(self.mode, Mode::WeatherControl) {
            let weather = &self.feeds[&Feed::Weather];
            let polls = weather.horizons[&3].daily["2027-01-02"].polls;
            println!(
                "2 January: {polls}/480 polls attempted. A day needs 384. The series has {} accepted readings.\n",
                weather.accepted
            );
        }
        let warmup: usize = displayed()
            .flat_map(|(_, f)| f.horizons.values())
            .map(|h| h.issues_all_periods.warmup)
            .sum();
        let scored: usize = displayed()
            .flat_map(|(_, f)| f.horizons.values())
            .map(|h| h.issues_all_periods.scored)
            .sum();
        println!(
            "All periods: {} answered = {warmup} warm-up + {scored} scored.",
            warmup + scored
        );
        println!(
            "MAE uses scored answers in the displayed window. Negative Δ favors residual SGD over repeating the last reading.\n"
        );
        println!(
            "| Feed | Ticks ahead | Warm-up (all) | Scored (window) | Last | EWMA | Level | Residual | Δ vs last |"
        );
        println!("|---|---:|---:|---:|---:|---:|---:|---:|---:|");
        for (feed, result) in displayed() {
            for (h, row) in &result.horizons {
                let loss = &row.descriptive;
                let cell = |v: Option<&f64>| v.map_or("—".into(), |x| format!("{x:.4}"));
                let [last, ewma, level, residual] =
                    ["last", "ewma", "level", "residual"].map(|m| cell(loss.mae.get(m)));
                let delta = cell(loss.paired_minus_last.get("residual"));
                println!(
                    "| {feed:?} ({}) | {h} | {} | {} | {last} | {ewma} | {level} | {residual} | {delta} |",
                    result.unit, row.issues_all_periods.warmup, loss.n
                );
            }
        }
        if !matches!(self.mode, Mode::Pilot) {
            println!(
                "\nEach complete day has one vote. Require 12 days, the full window and all three upper bounds strictly below the cutoff.\n"
            );
            println!(
                "| Feed | Ticks ahead | Complete / planned | Mean Δ | Upper bounds (1 / 2 / 4 days) | Cutoff | Decision |"
            );
            println!("|---|---:|---:|---:|---|---:|---|");
            for (feed, result) in displayed() {
                for (h, row) in &result.horizons {
                    let mean = row
                        .complete_day_mean_delta
                        .map_or("—".into(), |x| format!("{x:+.6}"));
                    let (limits, decision) = if row.block_intervals.is_empty() {
                        ("—".into(), "incomplete")
                    } else {
                        let ends = row
                            .block_intervals
                            .values()
                            .map(|b| format!("{:+.6}", b[1]))
                            .collect::<Vec<_>>();
                        (
                            ends.join(" / "),
                            if row.improvement { "win" } else { "no win" },
                        )
                    };
                    println!(
                        "| {feed:?} | {h} | {}/{} | {mean} | {limits} | < −{} | {decision} |",
                        result.complete_days,
                        row.daily.len(),
                        result.practical_mae
                    );
                }
            }
        }
        if let Some(log) = &self.pair_log {
            println!(
                "\nChecked {} answers including warm-up · SHA-256 `{}`",
                log.answered, log.sha256
            );
        }
    }
}
