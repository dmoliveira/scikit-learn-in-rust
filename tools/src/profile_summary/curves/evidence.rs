use super::{Case, Header, ratios, sha256};
use anyhow::{Context, Result, bail, ensure};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};

type Input = (String, String, [usize; 3], Value);

/// One ordered set of fingerprints per suite, independent of architecture.
#[derive(Default)]
pub(super) struct Inputs(BTreeMap<&'static str, Vec<Input>>);

fn suite(model: &str) -> Result<&'static str> {
    match model {
        "knn" => Ok("images"),
        "logistic" | "ridge" => Ok("linear"),
        _ => bail!("unknown workload model {model}"),
    }
}

impl Inputs {
    pub(super) fn match_cases(
        &mut self,
        cases: Vec<Input>,
        declared: Option<&str>,
    ) -> Result<&'static str> {
        let kind = suite(&cases.first().context("no workloads")?.1)?;
        let mut seen = BTreeSet::new();
        for (data, model, shape, _) in &cases {
            ensure!(suite(model)? == kind, "mixed suites in one file");
            ensure!(seen.insert((data, model, shape)), "duplicate workload");
        }
        // The runner's smaller `digits` study reuses a subset of `images`.
        // Check the common cases whichever file the reader supplies first.
        let digits = |row: &Input| matches!(row.0.as_str(), "ties" | "digits");
        if kind == "images" && declared == Some("digits") {
            ensure!(cases.iter().all(digits), "unexpected data in digits report");
            return self.compare("digits", cases);
        }
        ensure!(declared.is_none_or(|s| s == kind), "wrong suite");
        if kind == "images" {
            let subset: Vec<_> = cases.iter().filter(|row| digits(row)).cloned().collect();
            if !subset.is_empty() {
                self.compare("digits", subset)?;
            }
        }
        self.compare(kind, cases)
    }

    fn compare(&mut self, name: &'static str, cases: Vec<Input>) -> Result<&'static str> {
        if let Some(first) = self.0.get(name) {
            ensure!(first.len() == cases.len(), "different {name} case counts");
            for (i, (a, b)) in first.iter().zip(&cases).enumerate() {
                ensure!(a == b, "unmatched {name} inputs at case {}", i + 1);
            }
        } else {
            self.0.insert(name, cases);
        }
        Ok(name)
    }
}

impl Case {
    pub(super) fn engines(&self, header: &Header) -> Result<[&'static str; 3]> {
        let kind = suite(&self.model)?;
        ensure!(
            !self.name.is_empty() && !self.shape.contains(&0),
            "empty workload"
        );
        ensure!(self.trials.len() == header.rounds, "wrong number of rounds");
        ensure!(
            self.balanced == header.balanced,
            "conflicting order settings"
        );
        let names = if kind == "images" {
            ["native", "default", "brute"]
        } else {
            ["native", "sklearn", "binding"]
        };
        if let Some(orders) = &self.orders {
            ensure!(orders.len() == header.rounds, "incomplete order log");
            ratios::check_orders(orders, names, self.balanced)?;
        } else {
            ensure!(
                !self.balanced && header.suite.is_none(),
                "missing engine order"
            );
        }
        Ok(names)
    }

    pub(super) fn quality(&self, engines: [&str; 3]) -> Result<String> {
        let mut gap = 0_f64;
        let mut changes = [0; 3];
        for name in engines {
            let q = &self.quality[name];
            if self.model != "knn" {
                bounded(q, "gradient_inf", 1e-5)?;
                let limit = if self.model == "ridge" { 1e-8 } else { 1e-5 };
                let error = bounded(q, "max_prediction_error", limit)?;
                ensure!(name != "native" || error == 0., "nonzero self comparison");
                gap = gap.max(error);
                if self.orders.is_some() {
                    bounded(q, "max_reconstruction_error", 1e-10)?;
                }
                continue;
            }

            let accuracy = bounded(q, "accuracy", 1.)?;
            gap = gap.max(bounded(q, "max_distance_error", 1e-10)?);
            let count = |key: &str| -> Result<u64> {
                let count = q[key].as_u64().with_context(|| format!("missing {key}"))?;
                ensure!(
                    count <= self.shape[2] as u64 && (name != "native" || count == 0),
                    "invalid {key}"
                );
                Ok(count)
            };
            let order = count("reordered_rows")?;
            let sets = count("different_sets")?;
            let changed = count("label_disagreements")?;
            let native = &self.quality["native"];
            ensure!(
                changed <= sets && sets <= order,
                "inconsistent neighbor or label changes"
            );
            for (max, value) in changes.iter_mut().zip([order, sets, changed]) {
                *max = (*max).max(value);
            }
            ensure!(
                (accuracy - bounded(native, "accuracy", 1.)?).abs()
                    <= changed as f64 / self.shape[2] as f64 + f64::EPSILON,
                "accuracy changed beyond label disagreements"
            );
            if self.orders.is_some() {
                let identical = sha256(&q["graph_sha256"])? == sha256(&native["graph_sha256"])?;
                ensure!(!identical || order == 0, "inconsistent graph hash");
                let same = sha256(&q["labels_sha256"])? == sha256(&native["labels_sha256"])?;
                ensure!(same == (changed == 0), "inconsistent label hash");
            }
        }
        let [order, sets, labels] = changes;
        Ok(if self.model == "knn" {
            format!("distance {gap:.2e}; order {order}, sets {sets}, labels {labels}")
        } else {
            format!("prediction {gap:.2e}")
        })
    }
}

fn bounded(q: &Value, key: &str, maximum: f64) -> Result<f64> {
    let value = q[key].as_f64().with_context(|| format!("missing {key}"))?;
    ensure!((0. ..=maximum).contains(&value), "{key} out of range");
    Ok(value)
}
