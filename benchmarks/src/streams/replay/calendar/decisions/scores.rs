//! Score answers by issue date. Development and follow-up can train the
//! learner but cannot enter the held-out contrast or any of its subgroups.
use super::{Calendar, DAY, Feed, Window, answers, blocks, pairs};
use anyhow::{Context, Result, ensure};
use chrono::{Days, NaiveDate};
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;

const METHODS: [&str; 5] = ["last", "ewma", "level", "residual", "seasonal"];

#[derive(Default)]
struct Loss {
    n: usize,
    sums: [f64; 5],
    paired: [f64; 5],
}

#[derive(Debug, Default, PartialEq, Serialize)]
pub(super) struct Scores {
    pub n: usize,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub mae: BTreeMap<&'static str, f64>,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub paired_minus_last: BTreeMap<&'static str, f64>,
}

impl Loss {
    fn add(&mut self, errors: &answers::Errors) {
        self.n += 1;
        let terms = errors.common().into_iter().chain(errors.seasonal);
        for (j, e) in terms.enumerate() {
            self.sums[j] += e;
            self.paired[j] += e - errors.last;
        }
    }

    fn scores(&self, methods: usize) -> Scores {
        let mut result = Scores::default();
        if self.n > 0 {
            result.n = self.n;
            for (j, &name) in METHODS[..methods].iter().enumerate() {
                result.mae.insert(name, self.sums[j] / self.n as f64);
                if j > 0 {
                    result
                        .paired_minus_last
                        .insert(name, self.paired[j] / self.n as f64);
                }
            }
        }
        result
    }
}

#[derive(Default)]
struct Bucket {
    loss: Loss,
    primary: blocks::Difference,
    clocks: Sha256,
    later: usize,
}

#[derive(Serialize)]
pub(super) struct Daily {
    planned: usize,
    pub polls: usize,
    missed: usize,
    outside_recordings: usize,
    pub complete: bool,
    pub scored_received_later_day: usize,
    pub scored_clocks_sha256: Option<String>,
    #[serde(flatten)]
    pub scores: Scores,
}

#[derive(Default, Serialize)]
pub(super) struct Counts {
    pub warmup: usize,
    pub scored: usize,
    discarded: usize,
    pending: usize,
    nonpositive_lead: usize,
}

#[derive(Serialize)]
pub(super) struct Horizon {
    pub issues_all_periods: Counts,
    pub daily: BTreeMap<String, Daily>,
    outside_evaluation: BTreeMap<String, Daily>,
    pub descriptive: Scores,
    pub transitions: Scores,
    steady: Scores,
    pub seasonal_intersection: Scores,
    pub complete_day_mean_delta: Option<f64>,
    pub block_intervals: blocks::Bounds,
    pub improvement: bool,
}

pub(super) fn horizon(
    feed: Feed,
    h: usize,
    calendar: &Calendar,
    window: &Window,
    threshold: f64,
    mut log: Option<&mut pairs::Log>,
) -> Result<Horizon> {
    let first = calendar
        .days
        .first_key_value()
        .context("empty calendar")?
        .0
        .parse::<NaiveDate>()?;
    let epoch = first
        .signed_duration_since(NaiveDate::from_ymd_opt(1970, 1, 1).unwrap())
        .num_days();
    let mut buckets: Vec<_> = (0..window.end.max(calendar.days.len()))
        .map(|_| Bucket::default())
        .collect();
    let period = window.start..window.end;
    let [mut all, mut transitions, mut steady, mut seasonal] =
        std::array::from_fn(|_| Loss::default());
    let mut counts = Counts::default();
    let updates = answers::replay(feed, h, &calendar.rows, false, |a| {
        if let Some(check) = &mut log {
            check.check(&a)?;
        }
        if !a.ready {
            counts.warmup += 1;
            return Ok(());
        }
        counts.scored += 1;
        let offset = usize::try_from(a.issued_ms / DAY - epoch)?;
        let bucket = buckets.get_mut(offset).context("issue outside recording")?;
        for t in [a.issued_ms, a.target_ms, a.available_ms] {
            bucket.clocks.update(t.to_le_bytes());
        }
        bucket.later += usize::from(a.issued_ms / DAY != a.available_ms / DAY);
        let errors = &a.absolute_error;
        bucket.loss.add(errors);
        if period.contains(&offset) {
            bucket.primary.add(errors.residual, errors.last);
            all.add(errors);
            if a.transition {
                transitions.add(errors);
            } else {
                steady.add(errors);
            }
            if errors.seasonal.is_some() {
                seasonal.add(errors);
            }
        }
        Ok(())
    })?;
    let mut daily = BTreeMap::new();
    let mut outside_evaluation = BTreeMap::new();
    let mut differences = Vec::with_capacity(period.len());
    for (i, bucket) in buckets.into_iter().enumerate() {
        let date = (first + Days::new(i as u64)).to_string();
        let day = calendar.days.get(&date);
        let clocks = (bucket.loss.n != 0).then(|| {
            bucket
                .clocks
                .finalize()
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect::<String>()
        });
        if let Some(day) = day {
            let expected = &day.by_issue_horizon[&h];
            ensure!(
                expected.scored == bucket.loss.n
                    && expected.scored_clocks_sha256 == clocks
                    && expected.scored_received_later_day == bucket.later,
                "different questions on {date}"
            );
            counts.discarded += expected.discarded_at_gap;
            counts.pending += expected.pending;
            counts.nonpositive_lead += expected.nonpositive_lead;
        }
        let planned = day.map_or(0, |d| d.planned);
        let polls = day.map_or(0, |d| d.attempted);
        let complete = day.is_some_and(|d| d.meets_daily_minima);
        let inside = period.contains(&i);
        let mut row = Daily {
            planned,
            polls,
            missed: planned - polls,
            outside_recordings: calendar.polls_per_full_day - planned,
            complete,
            scored_received_later_day: bucket.later,
            scored_clocks_sha256: clocks,
            scores: bucket.loss.scores(if inside { 4 } else { 1 }),
        };
        if inside {
            let delta = bucket.primary.mean();
            if let Some(value) = &delta {
                row.scores
                    .paired_minus_last
                    .insert("residual", blocks::rounded(value));
            }
            differences.push(if complete { delta } else { None });
            daily.insert(date, row);
        } else {
            outside_evaluation.insert(date, row);
        }
    }
    ensure!(
        counts.scored + counts.warmup == updates
            && updates + counts.discarded + counts.pending + counts.nonpositive_lead
                == calendar.rows.len()
            && differences.iter().flatten().count() == window.complete,
        "calendar and forecast eligibility disagree"
    );
    let bounds = if window.full {
        blocks::intervals(&differences)
    } else {
        blocks::Bounds::new()
    };
    let improvement = blocks::beats(&bounds, threshold);
    Ok(Horizon {
        issues_all_periods: counts,
        daily,
        outside_evaluation,
        descriptive: all.scores(4),
        transitions: transitions.scores(4),
        steady: steady.scores(4),
        seasonal_intersection: seasonal.scores(5),
        complete_day_mean_delta: blocks::mean(&differences),
        block_intervals: bounds,
        improvement,
    })
}
