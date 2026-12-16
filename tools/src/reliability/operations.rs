//! Archive evidence, not a claim about the currently checked-out build.
use super::{checked_path, root, valid_date};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};

mod forest;
mod ridge;
pub(super) use forest::ForestReplay;

#[derive(Deserialize)]
struct Report {
    format: Option<u8>,
    date: String,
    revision: String,
    reference_version: String,
    runtime: String,
    records: Vec<Measurement>,
}

#[derive(Deserialize)]
struct Measurement {
    models: Vec<String>,
    case: String,
    operation: String,
    representation: String,
    fixture: String,
    fixture_sha256: String,
    tolerance: f64,
    observed: f64,
    reason: Option<String>,
    outputs: Option<Vec<String>>,
    rust: Vec<f64>,
    reference: Vec<f64>,
}

#[derive(Clone, Debug, Serialize)]
pub(super) struct Operation {
    format: u8,
    pub case: String,
    pub outcome: &'static str,
    operation: String,
    representation: String,
    fixture_sha256: String,
    tolerance: f64,
    observed: f64,
    reason: Option<String>,
    date: String,
    revision: String,
    reference_version: String,
    runtime: String,
    pub report: String,
    report_sha256: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    forest_replay: Option<ForestReplay>,
}

fn hex_id(value: &str, size: usize) -> bool {
    value.len() == size && value.bytes().all(|b| b.is_ascii_hexdigit())
}

fn digest(input: impl AsRef<[u8]>) -> String {
    use std::fmt::Write;
    let mut hex = String::with_capacity(64);
    for byte in Sha256::digest(input) {
        write!(hex, "{byte:02x}").unwrap();
    }
    hex
}

impl Measurement {
    fn outcome(&self) -> Result<&'static str> {
        ensure!(
            matches!(
                self.case.as_str(),
                "ordinary" | "difficult" | "invalid" | "pipeline" | "stochastic"
            ) && !self.operation.trim().is_empty()
                && !self.representation.trim().is_empty()
                && !self.models.is_empty()
                && (self.case == "pipeline") == (self.models.len() > 1),
            "invalid operation or composition"
        );
        let input: serde_json::Value = serde_json::from_str(&self.fixture)?;
        ensure!(
            input.get("x").is_some_and(serde_json::Value::is_array)
                && self.fixture_sha256 == digest(&self.fixture),
            "missing inputs or incorrect fixture digest"
        );
        ensure!(
            !self.rust.is_empty()
                && self.rust.len() == self.reference.len()
                && (0.0..1.0).contains(&self.tolerance)
                && self.observed.is_finite()
                && self
                    .rust
                    .iter()
                    .chain(&self.reference)
                    .all(|v| v.is_finite()),
            "invalid paired responses or tolerance"
        );
        if let Some(outputs) = &self.outputs {
            ensure!(
                outputs.len() == self.rust.len()
                    && outputs.iter().all(|label| !label.trim().is_empty())
                    && outputs.iter().collect::<BTreeSet<_>>().len() == outputs.len(),
                "each paired output needs one distinct label"
            );
        }
        let gap = self
            .rust
            .iter()
            .zip(&self.reference)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        ensure!(
            gap == self.observed,
            "observed gap differs from raw responses"
        );
        if self.case == "invalid" {
            ensure!(
                self.tolerance == 0.
                    && self.reference == [1.]
                    && (self.rust == [0.] || self.rust == [1.]),
                "invalid case needs a reference rejection and binary outcome"
            );
        }
        if let Some(reason) = &self.reason {
            ensure!(
                gap > self.tolerance && !reason.trim().is_empty(),
                "a known difference needs an observed discrepancy and reason"
            );
            Ok("known difference")
        } else if gap > self.tolerance {
            Ok("failed")
        } else {
            Ok("passed")
        }
    }
}

pub(super) fn load(
    paths: &[String],
    replay: &ForestReplay,
) -> Result<BTreeMap<String, Vec<Operation>>> {
    let mut rows = BTreeMap::<String, Vec<Operation>>::new();
    let mut seen = BTreeSet::new();
    let votes = replay.load()?;
    let mut remaining = replay.compare_with.clone();
    for path in paths {
        ensure!(
            path.strip_prefix("docs/reliability/runs/operations-")
                .is_some_and(|s| !s.contains('/') && s.ends_with(".json")),
            "unexpected operation report location"
        );
        checked_path(path)?;
        let bytes = std::fs::read(root()?.join(path))?;
        let report: Report =
            serde_json::from_slice(&bytes).with_context(|| format!("parsing {path}"))?;
        let report_sha256 = digest(&bytes);
        let format = report.format.unwrap_or(1);
        ensure!(
            matches!(format, 1 | 2)
                && valid_date(&report.date)
                && hex_id(&report.revision, 40)
                && !report.runtime.trim().is_empty()
                && !report.records.is_empty()
                && report.reference_version.split('.').count() == 3
                && report
                    .reference_version
                    .split('.')
                    .all(|s| s.parse::<u32>().is_ok()),
            "missing run or invalid provenance: {path}"
        );
        ridge::verify(&report.records)?;
        for item in report.records {
            ensure!(
                item.outputs.is_some() == (format == 2),
                "output labels disagree with report format: {path}"
            );
            let outcome = item.outcome()?;
            let forest_replay = if item.fixture_sha256 == votes.fixture_sha256
                && remaining.remove(&report.revision)
            {
                votes.compare(&item, &report.reference_version)?;
                Some(replay.clone())
            } else {
                None
            };
            for name in item.models {
                // These are precisely the fields in a viewer permalink.
                ensure!(
                    seen.insert((
                        name.clone(),
                        report.revision.clone(),
                        item.fixture_sha256.clone()
                    )),
                    "duplicate operation: {name}"
                );
                rows.entry(name).or_default().push(Operation {
                    format,
                    case: item.case.clone(),
                    outcome,
                    operation: item.operation.clone(),
                    representation: item.representation.clone(),
                    fixture_sha256: item.fixture_sha256.clone(),
                    tolerance: item.tolerance,
                    observed: item.observed,
                    reason: item.reason.clone(),
                    date: report.date.clone(),
                    revision: report.revision.clone(),
                    reference_version: report.reference_version.clone(),
                    runtime: report.runtime.clone(),
                    report: path.clone(),
                    report_sha256: report_sha256.clone(),
                    forest_replay: forest_replay.clone(),
                });
            }
        }
    }
    ensure!(
        remaining.is_empty(),
        "missing forest comparison: {remaining:?}"
    );
    Ok(rows)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reject_tampered_inputs_and_outcomes() {
        let fixture = r#"{"x":[[1]]}"#.to_owned();
        let mut sample = Measurement {
            models: vec!["linear_model.RidgeClassifier".into()],
            case: "ordinary".into(),
            operation: "predict".into(),
            representation: "dense".into(),
            fixture_sha256: digest(&fixture),
            fixture,
            tolerance: 0.,
            observed: 0.,
            reason: None,
            outputs: Some(vec!["Label".into()]),
            rust: vec![1.],
            reference: vec![1.],
        };
        assert_eq!(sample.outcome().unwrap(), "passed");
        sample.outputs = Some(Vec::new());
        assert!(sample.outcome().is_err());
        sample.outputs = None; // Original archive before per-value labels.
        sample.tolerance = 1.;
        assert!(sample.outcome().is_err());
        sample.tolerance = 0.;
        sample.rust[0] = 2.;
        assert!(sample.outcome().is_err());
        sample.observed = 1.;
        assert_eq!(sample.outcome().unwrap(), "failed");
        sample.reason = Some(" ".into());
        assert!(sample.outcome().is_err());
        sample.reason = Some("different tie policy".into());
        assert_eq!(sample.outcome().unwrap(), "known difference");
        sample.fixture.push(' ');
        assert!(sample.outcome().is_err());
    }
}
