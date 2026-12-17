//! Recompute the two single-output networks without the training code. Two
//! matching implementations could both have started the second step cold.
use super::{Measurement, Report, digest};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};

const STUDY: &str = "5d5d67cedeb8ee33185d80ad6e010a8d5e8c7310";
const REFIT: &str = "e2461938dde54b1fafeee365f8c878329c47eb9f";
const SGD: &str = "fit → reload → compare partial_fit with warm fit on the same rows";
const ADAM: &str =
    "weighted Adam partial_fit → reload → weighted update → labels and probabilities";
const HOLDOUT: &str = "validation fit → reload → warm fit → scores and selected bias";

fn record<'a>(
    report: &'a Report,
    input: Value,
    case: &str,
    operation: &str,
) -> Result<&'a Measurement> {
    let name = input["estimator"].as_str().context("missing MLP name")?;
    let hash = digest(serde_json::to_vec(&input)?);
    let row = report
        .records
        .iter()
        .find(|r| r.fixture_sha256 == hash)
        .with_context(|| format!("missing {case} fixture for {name}"))?;
    ensure!(
        row.models == [format!("neural_network.{name}")]
            && row.case == case
            && row.operation == operation
            && row.representation == if input["csr"] == true { "CSR" } else { "dense" }
            && row.tolerance == if case == "invalid" { 0. } else { 1e-12 }
            && row.reason.is_some() == (operation == HOLDOUT && report.revision == STUDY),
        "unexpected {case} comparison for {name}"
    );
    Ok(row)
}

// Coordinate order: weight, bias. The first four MT19937 words for seed 42
// make two 53-bit uniform draws, each mapped to [-sqrt(3), sqrt(3)].
type Pair = [f64; 2];

fn initial() -> Pair {
    let draw = |a: u64, b: u64| {
        let bits = ((a >> 5) << 26) | (b >> 6);
        (bits as f64 / (1_u64 << 52) as f64 - 1.) * 3_f64.sqrt()
    };
    [
        draw(1_608_637_542, 3_421_126_067),
        draw(4_083_286_876, 787_846_414),
    ]
}

#[derive(Default)]
struct Expected(Vec<(String, f64)>);

impl Expected {
    fn state(&mut self, stage: &str, samples: u32, [w, b]: Pair, loss: f64) {
        for (key, value) in [
            ("Samples", samples.into()),
            ("Weight", w),
            ("Bias", b),
            ("Last loss", loss),
        ] {
            self.0.push((format!("{stage} · {key}"), value));
        }
    }

    fn classify(&mut self, stage: &str, model: Pair, loss: f64, queries: &[f64]) {
        self.state(stage, if stage == "Saved" { 2 } else { 4 }, model, loss);
        self.0.push((format!("{stage} · Class 1"), 7.));
        self.0.push((format!("{stage} · Class 2"), 41.));
        for (i, x) in queries.iter().enumerate() {
            let key = format!("{stage} · query {}", i + 1);
            let score = x * model[0] + model[1];
            let p = 1. / (1. + (-score).exp());
            self.0
                .push((format!("{key} · Label"), if score > 0. { 41. } else { 7. }));
            self.0.push((format!("{key} · P(7)"), 1. - p));
            self.0.push((format!("{key} · P(41)"), p));
        }
    }

    fn check(&self, row: &Measurement, values: &[f64]) -> Result<()> {
        let keys = row.outputs.as_ref().context("missing MLP outputs")?;
        ensure!(self.0.len() == keys.len() && self.0.len() == values.len());
        for ((key, expected), (name, actual)) in self.0.iter().zip(keys.iter().zip(values)) {
            // All integer-valued outputs here (IDs, counters, exact fits
            // and zero losses or scores) are exactly representable.
            let tolerance = if expected.fract() == 0. {
                0.
            } else {
                row.tolerance
            };
            ensure!(
                key == name && (expected - actual).abs() <= tolerance,
                "expected {key} = {expected}, got {name} = {actual}"
            );
        }
        Ok(())
    }

    fn both(&self, row: &Measurement) -> Result<()> {
        self.check(row, &row.rust)?;
        self.check(row, &row.reference)
    }
}

// One row of class 7, one of 41. Evaluate mean log loss at the *start*
// of the batch, directly from logits. `mass` is the first row's share.
fn binary([w, b]: Pair, [x, y]: Pair, mass: f64) -> (f64, Pair) {
    let (a, z) = (x * w + b, y * w + b);
    let loss = mass * a.exp().ln_1p() + (1. - mass) * (-z).exp().ln_1p();
    let left = mass / (1. + (-a).exp());
    let right = (mass - 1.) / (1. + z.exp());
    (loss, [left * x + right * y, left + right])
}

fn momentum(classifier: bool) -> Expected {
    let start = initial();
    let mut result = Expected::default();
    if classifier {
        let x = [-1., 1.];
        let (loss, g) = binary(start, x, 0.5);
        let saved = [start[0] - g[0], start[1] - g[1]];
        result.classify("Saved", saved, loss, &x);
        let (next_loss, next) = binary(saved, x, 0.5);
        for (stage, carry) in [("partial_fit", 0.5), ("fit", 0.)] {
            let updated = std::array::from_fn(|j| saved[j] - next[j] - carry * g[j]);
            result.classify(stage, updated, next_loss, &x);
        }
    } else {
        let velocity = 2. - start[1];
        for (stage, n, b, loss) in [
            ("Saved", 2, 2., velocity.powi(2) / 2.),
            ("partial_fit", 4, 2. + velocity / 2., 0.),
            ("fit", 4, 2., 0.),
        ] {
            result.state(stage, n, [start[0], b], loss);
            result.0.push((format!("{stage} · Prediction"), b));
        }
    }
    result
}

fn adam() -> Expected {
    let mut result = Expected::default();
    let start = initial();
    let query = [-1., 0., 5.];
    let (loss, g) = binary(start, [-1., 1.], 0.25);
    // Fold bias correction into the two weighted means. Epsilon is added
    // before correction in the measured solver, so it must be rescaled too.
    let step = |m: f64, v: f64, t| 0.125 * m / (v.sqrt() + 1e-4 / (1. - 0.875_f64.powi(t)).sqrt());
    let saved = std::array::from_fn(|j| start[j] - step(g[j], g[j].powi(2), 1));
    result.classify("Saved", saved, loss, &query);
    let (loss, h) = binary(saved, [0., 2.], 0.8);
    let updated = std::array::from_fn(|j| {
        let m = (3. * g[j] + 4. * h[j]) / 7.;
        let v = (7. * g[j].powi(2) + 8. * h[j].powi(2)) / 15.;
        saved[j] - step(m, v, 2)
    });
    result.classify("partial_fit", updated, loss, &query);
    result
}

fn validation(row: &Measurement, historical: bool) -> Result<()> {
    let [w, b] = initial();
    // Both splits hold out indices 1, 3. The first call scores zero
    // twice and restores its first epoch. Now train on [4, 4] and score
    // on [-1, 1]: R² = -bias². Neither epoch beats zero. Only the
    // original Rust study restored the first epoch of the second call.
    let first = 2. + b / 4.;
    let last = 3. + b / 8.;
    let rust = if historical { first } else { last };
    for (values, selected) in [(&row.rust, rust), (&row.reference, last)] {
        let mut result = Expected::default();
        result.state("Saved", 4, [w, b / 2.], b * b / 8.);
        result.0.push(("Saved · Validation 1".into(), 0.));
        result.0.push(("Saved · Validation 2".into(), 0.));
        result.0.push(("Saved · Prediction".into(), b / 2.));
        result.state("fit", 8, [w, selected], (4. - first).powi(2) / 2.);
        result.0.push(("fit · Validation 1".into(), -first * first));
        result.0.push(("fit · Validation 2".into(), -last * last));
        result.0.push(("fit · Prediction".into(), selected));
        result.check(row, values)?;
    }
    Ok(())
}

pub(super) fn verify(report: &Report) -> Result<()> {
    if !matches!(report.revision.as_str(), STUDY | REFIT)
        && !report
            .records
            .iter()
            .any(|r| matches!(r.operation.as_str(), SGD | ADAM | HOLDOUT))
    {
        return Ok(());
    }
    ensure!(report.format == Some(3) && report.reference_version == "1.10.0");
    for name in ["MLPClassifier", "MLPRegressor"] {
        let classifier = name == "MLPClassifier";
        let options = json!({
            "hidden_layer_sizes":[], "random_state":42, "alpha":0, "shuffle":false,
            "solver":"sgd", "warm_start":true, "max_iter":1, "learning_rate_init":1,
            "momentum":0.5, "nesterovs_momentum":false
        });
        let x = if classifier { [-1, 1] } else { [0, 0] };
        let input = json!({
            "estimator":name, "x":x.map(|v| [v]), "y":if classifier { [7,41] } else { [2,2] },
            "query":if classifier { vec![[-1],[1]] } else { vec![[0]] },
            "options":options, "calls":["partial_fit","fit"]
        });
        momentum(classifier).both(record(report, input, "ordinary", SGD)?)?;
        let mut batch = json!({
            "estimator":name, "csr":true, "x":[[-1],[1]], "weights":[1,3],
            "y":if classifier { [7,41] } else { [1,-1] },
            "options":{"hidden_layer_sizes":[], "random_state":42, "alpha":0, "shuffle":false,
                "solver":"adam", "learning_rate_init":0.125, "batch_size":2, "beta_1":0.75,
                "beta_2":0.875, "epsilon":0.0001}
        });
        let condition = if classifier {
            let mut input = batch.clone();
            input["query"] = json!([[-1], [0], [5]]);
            input["calls"] = json!(["partial_fit"]);
            input["update"] = json!({"x":[[0],[2]], "y":[7,41], "weights":[2,0.5]});
            adam().both(record(report, input, "difficult", ADAM)?)?;
            batch["update"] = json!({"x":[[0],[2]], "y":[7,99]});
            "unseen class 99 after reload"
        } else {
            let mut options = options;
            options["max_iter"] = json!(2);
            options["learning_rate_init"] = json!(0.5);
            options["momentum"] = json!(0);
            options["early_stopping"] = json!(true);
            options["validation_fraction"] = json!(0.5);
            let input = json!({
                "estimator":name, "x":[[0],[0],[0],[0]], "y":[0,0,0,0], "query":[[0]],
                "options":options, "calls":["fit"], "update":{"x":[[0],[0],[0],[0]], "y":[4,-1,4,1]}
            });
            let holdout = record(report, input, "difficult", HOLDOUT)?;
            validation(holdout, report.revision == STUDY)?;
            batch["update"] = json!({"x":[[0,0],[2,0]], "y":[1,-1]});
            "two features after reloading a one-feature fit"
        };
        let operation = format!("partial_fit → reject {condition} (ValueError)");
        let invalid = record(report, batch, "invalid", &operation)?;
        ensure!(invalid.reference == [1.] && invalid.rust == [1.]);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn archive() -> Report {
        serde_json::from_str(include_str!(
            "../../../../docs/reliability/runs/operations-5d5d67c.json"
        ))
        .unwrap()
    }

    #[test]
    fn matching_but_incorrect_restarts_are_not_evidence() -> Result<()> {
        verify(&archive())?;
        for (operation, key, wrong) in [
            (SGD, "partial_fit · Prediction", 2.),
            (SGD, "partial_fit · query 1 · Label", 41.),
            (ADAM, "partial_fit · query 3 · Label", 7.),
            (ADAM, "Saved · Samples", 4.),
            (HOLDOUT, "fit · Validation 1", 0.),
        ] {
            let mut report = archive();
            let (row, i) = report
                .records
                .iter_mut()
                .find_map(|r| {
                    let i = r.outputs.as_ref()?.iter().position(|s| s == key)?;
                    (r.operation == operation).then_some((r, i))
                })
                .unwrap();
            row.rust[i] = wrong;
            row.reference[i] = wrong;
            // The generic gap check alone cannot detect this edit.
            row.outcome()?;
            assert!(verify(&report).is_err(), "{key}");
        }
        Ok(())
    }

    #[test]
    fn the_known_gap_has_a_direction_and_a_specific_epoch() -> Result<()> {
        let mut report = archive();
        let row = report
            .records
            .iter_mut()
            .find(|r| r.operation == HOLDOUT)
            .unwrap();
        std::mem::swap(&mut row.rust, &mut row.reference);
        assert_eq!(row.outcome()?, "known difference");
        assert!(verify(&report).is_err());
        let mut report = archive();
        report.records.retain(|r| r.operation != SGD);
        assert!(verify(&report).is_err());
        Ok(())
    }

    #[test]
    fn a_later_revision_cannot_inherit_the_old_validation_choice() -> Result<()> {
        let mut report = archive();
        report.revision = REFIT.into();
        assert!(verify(&report).is_err());
        let index = report
            .records
            .iter()
            .position(|r| r.operation == HOLDOUT)
            .unwrap();
        report.records[index].reason = None;
        assert!(verify(&report).is_err());
        let row = &mut report.records[index];
        row.rust.clone_from(&row.reference);
        row.observed = 0.;
        verify(&report)?;
        report.revision = STUDY.into();
        assert!(verify(&report).is_err());
        Ok(())
    }

    #[test]
    fn the_refit_changes_only_the_selected_bias_and_prediction() -> Result<()> {
        let read = |bytes: &str| serde_json::from_str::<Value>(bytes);
        let mut before = read(include_str!(
            "../../../../docs/reliability/runs/operations-5d5d67c.json"
        ))?;
        let after = read(include_str!(
            "../../../../docs/reliability/runs/operations-e246193.json"
        ))?;
        assert_eq!(before["revision"], STUDY);
        assert_eq!(after["revision"], REFIT);
        let row = before["records"]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .find(|r| r["operation"] == HOLDOUT)
            .unwrap();
        for key in ["fit · Bias", "fit · Prediction"] {
            let index = row["outputs"]
                .as_array()
                .unwrap()
                .iter()
                .position(|name| name == key)
                .unwrap();
            row["rust"][index] = row["reference"][index].clone();
        }
        row["observed"] = json!(0.);
        row["reason"] = Value::Null;
        assert_eq!(before["records"], after["records"]);
        Ok(())
    }
}
