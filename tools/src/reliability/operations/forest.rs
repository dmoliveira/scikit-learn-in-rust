//! A separate experiment exchanged bootstrap counts. Only attach it to
//! operations whose original probabilities the recorded trees reconstruct.
use super::{Measurement, checked_path, digest, hex_id, root};
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

#[derive(Clone, Debug, Deserialize, Serialize)]
pub(in crate::reliability) struct ForestReplay {
    revision: String,
    report: String,
    report_sha256: String,
    #[serde(skip_serializing)]
    pub(super) compare_with: BTreeSet<String>,
}

// Seven pure-leaf trees × four splitter/draw combinations × three queries.
#[derive(Deserialize)]
struct Tree {
    index: usize,
    votes: [[u8; 3]; 4],
}

#[derive(Deserialize)]
pub(super) struct Votes {
    pub fixture_sha256: String,
    fixture: serde_json::Value,
    sklearn: String,
    classes: [u32; 2],
    positive: u32,
    labels: [u32; 3],
    splitter_then_counts: [String; 4],
    trees: [Tree; 7],
    positive_votes: [[u8; 3]; 4],
}

impl ForestReplay {
    pub(super) fn load(&self) -> Result<Votes> {
        ensure!(
            self.report == "docs/profiles/forest-votes.json"
                && hex_id(&self.revision, 40)
                && !self.compare_with.is_empty(),
            "invalid forest replay provenance"
        );
        checked_path(&self.report)?;
        let bytes = std::fs::read(root()?.join(&self.report))?;
        ensure!(
            digest(&bytes) == self.report_sha256,
            "changed forest replay"
        );
        Ok(serde_json::from_slice(&bytes)?)
    }
}

impl Votes {
    pub(super) fn compare(&self, item: &Measurement, version: &str) -> Result<()> {
        ensure!(
            item.models == ["ensemble.RandomForestClassifier"]
                && item.case == "stochastic"
                && version == self.sklearn
                && digest(serde_json::to_vec(&self.fixture)?) == self.fixture_sha256
                && self.fixture_sha256 == item.fixture_sha256
                && self.positive == self.classes[1]
                && self.splitter_then_counts
                    == [
                        "rust/rust",
                        "rust/sklearn",
                        "sklearn/rust",
                        "sklearn/sklearn"
                    ],
            "different seven-tree fixture or reference"
        );
        let mut totals = [[0; 3]; 4];
        for (i, tree) in self.trees.iter().enumerate() {
            ensure!(tree.index == i, "unexpected tree order");
            for (count, &vote) in totals.iter_mut().flatten().zip(tree.votes.iter().flatten()) {
                ensure!(vote <= 1, "expected a pure leaf");
                *count += vote;
            }
        }
        ensure!(totals == self.positive_votes, "inconsistent tree votes");
        for (votes, outputs) in [(totals[0], &item.rust), (totals[3], &item.reference)] {
            let mut values: Vec<_> = self
                .classes
                .into_iter()
                .chain(self.labels)
                .map(f64::from)
                .collect();
            for (count, label) in votes.into_iter().zip(self.labels) {
                ensure!(
                    self.classes[usize::from(count >= 4)] == label,
                    "wrong majority"
                );
                values.extend([f64::from(7 - count) / 7., f64::from(count) / 7.]);
            }
            ensure!(
                &values == outputs,
                "forest votes do not reproduce both probability columns"
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn swapped_controls_and_changed_probabilities_are_not_the_same_replay() -> Result<()> {
        let mut votes: Votes =
            serde_json::from_str(include_str!("../../../../docs/profiles/forest-votes.json"))?;
        let report: super::super::Report = serde_json::from_str(include_str!(
            "../../../../docs/reliability/runs/operations-d5a4ec1.json"
        ))?;
        let mut item = report
            .records
            .into_iter()
            .find(|r| r.case == "stochastic")
            .unwrap();
        let version = &report.reference_version;
        votes.compare(&item, version)?;
        item.rust.swap(5, 6);
        assert!(votes.compare(&item, version).is_err());
        item.rust.swap(5, 6);
        votes.splitter_then_counts.swap(1, 2);
        assert!(votes.compare(&item, version).is_err());
        votes.splitter_then_counts.swap(1, 2);
        votes.trees[0].votes[1][0] ^= 1;
        assert!(votes.compare(&item, version).is_err());
        Ok(())
    }
}
