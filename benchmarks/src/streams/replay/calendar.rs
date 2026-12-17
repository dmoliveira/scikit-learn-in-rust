//! A clock-only cross-check for multi-day forecast studies. Verify every
//! recorder separately, then reconstruct eligibility without using its fitted
//! state. A new file is neither a source gap nor permission to reuse a tick.
use super::{FEEDS, Feed, Manifest, Observation, Quantiles, Snapshot, WARMUP, digest, quantiles};
use crate::streams::{Failure, write_new};
use anyhow::{Context, Result, ensure};
use chrono::DateTime;
use serde::Serialize;
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
};

const MINUTE: i64 = 60_000;
const DAY: i64 = 1440 * MINUTE;
const MIN_SCORED: usize = 12;
const MIN_POLL_FRACTION: f64 = 0.8;

mod answers;
pub(in crate::streams) mod decisions;
mod pilot;

#[derive(Default, Serialize)]
struct Horizon {
    issued: usize,
    discarded_at_gap: usize,
    nonpositive_lead: usize,
    pending: usize,
    warmup: usize,
    scored: usize,
    scored_received_later_day: usize,
    scored_clocks_sha256: Option<String>,
    persistence_mae: Option<f64>,
    lead_ms: Option<Quantiles>,
    #[serde(skip)]
    clocks: Vec<u8>,
    #[serde(skip)]
    leads: Vec<u64>,
    #[serde(skip)]
    absolute_error: f64,
}

#[derive(Default, Serialize)]
struct Day {
    planned: usize,
    attempted: usize,
    skipped: usize,
    rejected: usize,
    repeated_at_join: usize,
    accepted: usize,
    peak_rss_bytes_at_polls: Option<u64>,
    fetch_us: Option<Quantiles>,
    #[serde(skip)]
    fetches: Vec<u64>,
    by_issue_horizon: BTreeMap<usize, Horizon>,
    meets_daily_minima: bool,
}

#[derive(Serialize)]
struct Calendar {
    unit: &'static str,
    polls_per_full_day: usize,
    days: BTreeMap<String, Day>,
    // Score the same checked observations without reopening any capture.
    #[serde(skip)]
    rows: Vec<Observation>,
    #[serde(skip)]
    missing: BTreeMap<&'static str, usize>,
}

#[derive(Serialize)]
struct Report {
    captures: Vec<Manifest>,
    warmup_answers: usize,
    minimum_scored_per_horizon: usize,
    minimum_poll_fraction: f64,
    feeds: BTreeMap<Feed, Calendar>,
}

type Days = BTreeMap<i64, Day>;

// Work independently of the online queue: index the h-th subsequent row
// within a continuous run. Count only answers already available at issue.
fn account(feed: Feed, rows: &[Observation], h: usize, days: &mut Days) {
    let mut updates = 0;
    let mut runs = rows
        .chunk_by(|a, b| feed.contiguous(b.reading.event_s - a.reading.event_s))
        .peekable();
    while let Some(run) = runs.next() {
        for (i, row) in run.iter().enumerate() {
            if i >= h && run[i - h].issued_ms < row.reading.event_s * 1000 {
                updates += 1;
            }
            let day = row.issued_ms / DAY;
            let result = days
                .entry(day)
                .or_default()
                .by_issue_horizon
                .entry(h)
                .or_default();
            result.issued += 1;
            let Some(target) = run.get(i + h) else {
                if runs.peek().is_some() {
                    result.discarded_at_gap += 1;
                } else {
                    result.pending += 1;
                }
                continue;
            };
            let lead = target.reading.event_s * 1000 - row.issued_ms;
            if lead <= 0 {
                result.nonpositive_lead += 1;
            } else if updates < WARMUP {
                result.warmup += 1;
            } else {
                result.scored += 1;
                result.scored_received_later_day += usize::from(target.received_ms / DAY != day);
                result.absolute_error += (target.reading.value - row.reading.value).abs();
                result.leads.push(lead as u64);
                // A count and even a mean can agree for different questions.
                for ms in [
                    row.issued_ms,
                    target.reading.event_s * 1000,
                    target.received_ms,
                ] {
                    result.clocks.extend(ms.to_le_bytes());
                }
            }
        }
    }
}

#[derive(Default)]
struct Series {
    days: Days,
    rows: Vec<Observation>,
    missing: BTreeMap<&'static str, usize>,
}

impl Series {
    fn append(&mut self, feed: Feed, start: i64, input: &Snapshot) -> Result<()> {
        let scheduled = |minute| (start + i64::from(minute) * MINUTE) / DAY;
        for minute in (0..input.minutes).filter(|&m| feed.due(m)) {
            self.days.entry(scheduled(minute)).or_default().planned += 1;
        }
        for p in input.polls.iter().filter(|p| p.feed == feed) {
            ensure!(
                p.received_ms / MINUTE >= start / MINUTE + i64::from(p.minute),
                "{feed:?} receipt precedes scheduled UTC minute {}",
                p.minute
            );
            let day = self.days.get_mut(&scheduled(p.minute)).unwrap();
            day.attempted += 1;
            day.fetches.push(p.fetch_us);
            day.peak_rss_bytes_at_polls = day.peak_rss_bytes_at_polls.max(Some(p.rss_bytes));
            let Some(forecast) = p.forecast else {
                day.rejected += 1;
                let reason = match p.reading {
                    Err(Failure::Network) => "network",
                    Err(Failure::Invalid) => "invalid",
                    Ok(_) => "rejected",
                };
                *self.missing.entry(reason).or_default() += 1;
                continue;
            };
            let reading = p
                .reading
                .expect("Snapshot verified the acceptance decision");
            if let Some(previous) = self.rows.last() {
                if reading.event_s <= previous.reading.event_s {
                    day.repeated_at_join += 1;
                    *self.missing.entry("repeat_across_captures").or_default() += 1;
                    continue;
                }
                ensure!(
                    p.received_ms > previous.issued_ms,
                    "ambiguous issue and next receipt for {feed:?}"
                );
            }
            day.accepted += 1;
            self.rows.push(Observation {
                minute: p.minute,
                reading,
                received_ms: p.received_ms,
                issued_ms: forecast.issued_ms,
            });
        }
        Ok(())
    }

    fn finish(mut self, feed: Feed, first: i64, last: i64) -> Result<Calendar> {
        let horizons = [feed.horizon(), 5];
        for h in horizons {
            account(feed, &self.rows, h, &mut self.days);
        }
        let polls_per_full_day = (0..1440).filter(|&m| feed.due(m)).count();
        let mut days = BTreeMap::new();
        for date in first..=last {
            // Include entire days missing between files in the denominator.
            let mut day = self.days.remove(&date).unwrap_or_default();
            ensure!(
                day.planned <= polls_per_full_day,
                "duplicate daily schedule"
            );
            day.skipped = day.planned - day.attempted;
            *self.missing.entry("missed").or_default() += day.skipped;
            day.fetch_us = quantiles(std::mem::take(&mut day.fetches));
            day.meets_daily_minima =
                day.attempted as f64 >= MIN_POLL_FRACTION * polls_per_full_day as f64;
            for h in horizons {
                let counts = day.by_issue_horizon.entry(h).or_default();
                counts.lead_ms = quantiles(std::mem::take(&mut counts.leads));
                if counts.scored != 0 {
                    counts.scored_clocks_sha256 = Some(digest(&std::mem::take(&mut counts.clocks)));
                    counts.persistence_mae = Some(counts.absolute_error / counts.scored as f64);
                }
                day.meets_daily_minima &= counts.scored >= MIN_SCORED;
            }
            let key = DateTime::from_timestamp_millis(date * DAY)
                .context("invalid UTC date")?
                .date_naive()
                .to_string();
            days.insert(key, day);
        }
        Ok(Calendar {
            unit: feed.unit(),
            polls_per_full_day,
            days,
            rows: self.rows,
            missing: self.missing,
        })
    }
}

fn audit(paths: &[PathBuf]) -> Result<Report> {
    let mut captures = vec![];
    let mut series = FEEDS.map(|_| Series::default());
    let mut end = 0;
    let mut last_slot = 0;
    let mut last_weather_slot = 0;
    for path in paths {
        let input = Snapshot::complete(path).with_context(|| path.display().to_string())?;
        let meta: Manifest = serde_json::from_slice(input.manifest.as_deref().unwrap())?;
        ensure!(
            meta.start_ms > end
                && meta.start_ms / MINUTE > last_slot
                && meta.start_ms / (3 * MINUTE) > last_weather_slot,
            "overlapping or unordered captures at {}",
            path.display()
        );
        ensure!(meta.end_ms < 4_102_444_800_000, "invalid recorder end time");
        end = meta.end_ms;
        last_slot = meta.start_ms / MINUTE + i64::from(meta.minutes - 1);
        // Multiple fragments must not count the same three-minute weather
        // slot twice toward a full day's polling requirement.
        last_weather_slot = meta.start_ms / (3 * MINUTE) + i64::from((meta.minutes - 1) / 3);
        for (feed, records) in FEEDS.into_iter().zip(&mut series) {
            records.append(feed, meta.start_ms, &input)?;
        }
        captures.push(meta);
    }
    let first = captures.first().context("no completed captures")?.start_ms / DAY;
    let last = (last_slot * MINUTE).max(end) / DAY;
    let mut feeds = BTreeMap::new();
    for (feed, records) in FEEDS.into_iter().zip(series) {
        feeds.insert(feed, records.finish(feed, first, last)?);
    }
    Ok(Report {
        captures,
        warmup_answers: WARMUP,
        minimum_scored_per_horizon: MIN_SCORED,
        minimum_poll_fraction: MIN_POLL_FRACTION,
        feeds,
    })
}

pub(in crate::streams) fn run(paths: &[PathBuf], output: Option<&Path>) -> Result<()> {
    let report = audit(paths)?;
    if let Some(path) = output {
        write_new(path, &report)
    } else {
        println!("{}", serde_json::to_string_pretty(&report)?);
        Ok(())
    }
}

/// Reconstruct the pilot calendar and all four forecast scores offline.
pub(in crate::streams) fn verify_pilot(
    root: &Path,
    name: &str,
    replay_file: &str,
    input: &Snapshot,
) -> Result<()> {
    use crate::streams::{read_bounded, verify::agrees};
    use serde_json::{Value, from_slice, to_value};

    let dir = root.join(name);
    let saved = |file: &str| read_bounded(&dir.join(file), 128 * 1024);
    let calendar = saved("calendar.json")?;
    let reports = from_slice(&saved("report.json")?)?;
    let audit = audit(std::slice::from_ref(&dir))?;
    ensure!(
        agrees(&to_value(&input.reports)?, &reports)
            && agrees(&to_value(&audit)?, &from_slice(&calendar)?),
        "stale pilot recorder or calendar"
    );
    let summary: Value = from_slice(&saved(replay_file)?)?;
    let legacy = name == "capture" && replay_file == "replay.json";
    ensure!(
        summary["mode"] == "pilot"
            && summary["captures"].as_array().is_some_and(|v| v.len() == 1)
            && summary["captures"][0]["sha256"] == input.hash
            && audit.captures[0].sha256 == input.hash
            && summary["calendar"]["sha256"] == digest(&calendar)
            && summary["protocol_sha256"]
                == digest(&read_bounded(&root.join("replication.json"), 8192)?),
        "pilot replay does not match the recording, calendar or protocol"
    );
    pilot::check(input, &summary, legacy)?;
    for record in &input.reports {
        let name = to_value(record.feed)?;
        let run = &summary["feeds"][name.as_str().context("invalid feed name")?];
        let before = &run["horizons"][record.horizon_readings.to_string()];
        let scores = &before["descriptive"];
        ensure!(
            run["full_window"] == false
                && run["accepted"] == record.accepted
                && before["issues_all_periods"]["checked_online"] == record.accepted
                && scores["n"] == record.scored,
            "different pilot cohort for {name}"
        );
        for (date, day) in &audit.feeds[&record.feed].days {
            for (h, counts) in &day.by_issue_horizon {
                let horizon = &run["horizons"][h.to_string()];
                let daily = &horizon["daily"][date];
                let n = |subset: &str| horizon[subset]["n"].as_u64().context("missing pilot count");
                ensure!(
                    horizon["improvement"] == false
                        && n("transitions")?.checked_add(n("steady")?) == Some(n("descriptive")?)
                        && horizon["issues_all_periods"]["scored"] == n("descriptive")?
                        && daily["planned"] == day.planned
                        && daily["polls"] == day.attempted
                        && daily["missed"] == day.skipped
                        && daily["complete"] == day.meets_daily_minima
                        && daily["scored_received_later_day"] == counts.scored_received_later_day
                        && daily["n"] == counts.scored
                        && daily["scored_clocks_sha256"] == to_value(&counts.scored_clocks_sha256)?
                        && agrees(&daily["mae"]["last"], &to_value(counts.persistence_mae)?),
                    "different pilot questions for {name} on {date} at horizon {h}"
                );
            }
        }
        if record.scored > 0 {
            for (key, baseline) in [("last", "persistence"), ("residual", "online")] {
                ensure!(
                    agrees(&scores["mae"][key], &to_value(record.errors[baseline].mae)?),
                    "different pilot {key} MAE for {name}"
                );
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests;
