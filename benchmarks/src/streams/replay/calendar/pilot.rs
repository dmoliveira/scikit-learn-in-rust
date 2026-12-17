//! Independent check of the recorded sub-day pilots. Index each answer in
//! its continuous run; unlike the Python replay, this uses no pending queue.
use super::{DateTime, Feed, Observation, Result, Snapshot, answers, ensure};
use crate::streams::replay::accepted;
use anyhow::Context;
use serde_json::Value;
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
    let mut all = Loss::default();
    let mut groups = [Loss::default(), Loss::default()];
    let mut daily = BTreeMap::<_, Loss>::new();
    let updates = answers::replay(feed, h, rows, legacy, |answer| {
        if answer.ready {
            let date = DateTime::from_timestamp_millis(answer.issued_ms)
                .context("invalid issue time")?
                .date_naive();
            let errors = answer.absolute_error.common();
            daily.entry(date).or_default().add(errors);
            groups[usize::from(answer.transition)].add(errors);
            all.add(errors);
        }
        Ok(())
    })?;
    let reference = &saved["sgd_reference"];
    ensure!(
        reference["answered"] == updates
            && (updates == 0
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
