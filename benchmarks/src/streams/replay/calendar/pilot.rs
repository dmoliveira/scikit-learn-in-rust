//! Independent check of the recorded sub-day pilots. Index each answer in
//! its continuous run; unlike the Python replay, this uses no pending queue.
use super::{DateTime, Feed, Observation, Result, Snapshot, WARMUP, ensure};
use crate::streams::replay::accepted;
use anyhow::Context;
use serde_json::Value;
use sklearn_bench::online::Learner;
use std::collections::BTreeMap;

const METHODS: [&str; 4] = ["last", "ewma", "level", "residual"];

#[derive(Default)]
struct Loss {
    n: usize,
    sums: [f64; 4],
}

impl Loss {
    fn add(&mut self, errors: [f64; 4]) {
        self.n += 1;
        for (sum, error) in self.sums.iter_mut().zip(errors) {
            *sum += error;
        }
    }

    fn check(&self, scores: &Value) -> Result<()> {
        ensure!(scores["n"] == self.n, "different number of scored answers");
        if self.n == 0 {
            ensure!(
                scores.get("mae").is_none() && scores.get("paired_minus_last").is_none(),
                "empty group has a score"
            );
            return Ok(());
        }
        let close = |v: &Value, x: f64| v.as_f64().is_some_and(|y| (y - x).abs() <= 1e-9);
        let means = self.sums.map(|sum| sum / self.n as f64);
        for (method, mean) in METHODS.into_iter().zip(means) {
            ensure!(
                close(&scores["mae"][method], mean)
                    && (method == "last"
                        || close(&scores["paired_minus_last"][method], mean - means[0])),
                "different pilot loss for {method}"
            );
        }
        Ok(())
    }
}

fn horizon(feed: Feed, h: usize, rows: &[Observation], saved: &Value, legacy: bool) -> Result<()> {
    let mut level = Learner::default();
    let mut residual = Learner::default();
    let mut all = Loss::default();
    let mut groups = [Loss::default(), Loss::default()];
    let mut daily = BTreeMap::<_, Loss>::new();
    for run in rows.chunk_by(|a, b| feed.contiguous(b.reading.event_s - a.reading.event_s)) {
        let value = |i: usize| run[i].reading.value;
        let change = |i: usize| value(i) - value(i.saturating_sub(1));
        let features = |i| feed.features(value(i), change(i));
        let mut mean = value(0);
        for (i, row) in run.iter().enumerate() {
            // At receipt, learn only if the older issue preceded measurement.
            // Retain both fits across gaps; restart the mean and feature history.
            if let Some(j) = i.checked_sub(h)
                && run[j].issued_ms < row.reading.event_s * 1000
            {
                let x = features(j);
                level.learn(&x, value(i), WARMUP)?;
                residual.learn(&x, value(i) - value(j), WARMUP)?;
            }
            mean += 0.25 * (value(i) - mean);
            if level.updates() < WARMUP {
                continue;
            }
            let x = features(i);
            let predictions = [
                value(i),
                mean,
                level.predict(&x)?,
                value(i) + residual.predict(&x)?,
            ];
            let Some(target) = run.get(i + h) else {
                continue;
            };
            if target.reading.event_s * 1000 <= row.issued_ms {
                continue;
            }
            // These archived weather readings are exact tenths; a binary64
            // subtraction alone missed the inclusive boundary in the first run.
            let transition = match feed {
                Feed::Weather if !legacy => {
                    let ticks = |i| (10. * value(i)).round() as i64;
                    (ticks(i) - ticks(i.saturating_sub(1))).abs() >= 3
                }
                Feed::Weather => change(i).abs() >= 0.3,
                Feed::Traffic => change(i).abs() >= 60.,
                Feed::Bikes => change(i).abs() >= 1.,
            };
            let date = DateTime::from_timestamp_millis(row.issued_ms)
                .context("invalid issue time")?
                .date_naive();
            let errors = predictions.map(|p| (p - target.reading.value).abs());
            daily.entry(date).or_default().add(errors);
            groups[usize::from(transition)].add(errors);
            all.add(errors);
        }
    }
    let reference = &saved["sgd_reference"];
    ensure!(
        reference["answered"] == level.updates()
            && (level.updates() == 0
                || ["level", "residual"].iter().all(|&key| {
                    reference["max_absolute_gap"][key]
                        .as_f64()
                        .is_some_and(|gap| (0.0..=1e-9).contains(&gap))
                }))
            && saved["block_intervals"]
                .as_object()
                .is_some_and(|v| v.is_empty()),
        "different pilot updates or unsupported interval"
    );
    all.check(&saved["descriptive"])?;
    groups[0].check(&saved["steady"])?;
    groups[1].check(&saved["transitions"])?;
    Loss::default().check(&saved["seasonal_intersection"])?;
    for (date, loss) in daily {
        loss.check(&saved["daily"][date.to_string()])?;
    }
    Ok(())
}

pub(super) fn check(input: &Snapshot, summary: &Value, legacy: bool) -> Result<()> {
    let decimal = "absolute difference of recorded decimal levels >= threshold; false on reset";
    ensure!(
        summary.get("transition_rule").and_then(Value::as_str) == (!legacy).then_some(decimal),
        "unexpected transition rule"
    );
    for record in &input.reports {
        let feed = record.feed;
        let rows: Vec<_> = accepted(feed, &input.polls).collect();
        if feed == Feed::Weather {
            ensure!(
                rows.iter().all(|r| (10. * r.reading.value).fract() == 0.),
                "expected tenths"
            );
        }
        let name = serde_json::to_value(feed)?;
        let scores = &summary["feeds"][name.as_str().context("invalid feed name")?]["horizons"];
        for h in [feed.horizon(), 5] {
            horizon(feed, h, &rows, &scores[h.to_string()], legacy)
                .with_context(|| format!("{feed:?} pilot at horizon {h}"))?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    #[test]
    fn unchanged_clocks_and_consistent_deltas_do_not_prove_the_losses() -> Result<()> {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../docs/streams/capture");
        let input = Snapshot::complete(&dir)?;
        let mut saved: Value =
            serde_json::from_slice(&std::fs::read(dir.join("replay-72d8c14.json"))?)?;
        check(&input, &saved, false)?;
        let traffic = &mut saved["feeds"]["traffic"]["horizons"]["5"];
        // Change both columns together. The count, persistence error, paired
        // subtraction, daily clock digests and short-horizon scores still agree.
        for key in ["mae", "paired_minus_last"] {
            let cell = &mut traffic["transitions"][key]["level"];
            *cell = Value::from(cell.as_f64().unwrap() + 1.);
        }
        let error = check(&input, &saved, false).unwrap_err();
        assert!(
            error
                .root_cause()
                .to_string()
                .contains("pilot loss for level")
        );
        Ok(())
    }
}
