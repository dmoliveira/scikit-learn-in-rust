//! Reconstruct the weighted fits independently. In particular, two agreeing
//! engines can both appear to have trained on a batch that had yet to arrive.
use super::{Measurement, Report, digest};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};

const STUDY: &str = "07f79102cc5d9eb961340d359872ca5912312d66";
const FIT: &str = "weighted fit → reload → classes, counts, labels and probabilities";
const UPDATE: &str =
    "weighted fit → reload → add mass to a zero-mass class → counts and predictions";
const WIDTH: &str = "omit or include a zero-weight code → reload → half-weight update";
const TIE: &str = "weighted fit → reload → normalized complement labels and probabilities";
const IDS: [u32; 3] = [7, 41, 99];

fn record<'a>(
    report: &'a Report,
    input: &Value,
    case: &str,
    operation: &str,
) -> Result<&'a Measurement> {
    let name = input["estimator"].as_str().context("missing estimator")?;
    let hash = digest(serde_json::to_vec(input)?);
    let row = report
        .records
        .iter()
        .find(|r| r.fixture_sha256 == hash)
        .with_context(|| format!("missing {case} fixture for {name}"))?;
    let sparse = input["csr"] == true;
    ensure!(
        row.models == [format!("naive_bayes.{name}")]
            && row.case == case
            && row.operation == operation
            && row.representation == if sparse { "CSR" } else { "dense" }
            && row.tolerance == if case == "invalid" { 0. } else { 1e-14 }
            && row.reason.is_some() == (operation == TIE),
        "unexpected {case} comparison for {name}"
    );
    Ok(row)
}

#[derive(Default)]
struct Expected(Vec<(String, f64)>);

impl Expected {
    fn classes(&mut self, stage: &str, masses: &[f64]) {
        for (i, &id) in IDS[..masses.len()].iter().enumerate() {
            self.0
                .push((format!("{stage} · Class {}", i + 1), id.into()));
        }
        for (id, &mass) in IDS.into_iter().zip(masses) {
            self.0.push((format!("{stage} · Mass {id}"), mass));
        }
    }

    fn counts(&mut self, stage: &str, counts: &[[f64; 2]]) {
        for (id, row) in IDS.into_iter().zip(counts) {
            for (j, &count) in row.iter().enumerate() {
                self.0
                    .push((format!("{stage} · Count {id} · word {}", j + 1), count));
            }
        }
    }

    fn prediction(&mut self, stage: &str, q: usize, label: u32, probabilities: &[f64]) {
        let prefix = format!("{stage} · query {q}");
        self.0.push((format!("{prefix} · Label"), label.into()));
        for (id, &p) in IDS.into_iter().zip(probabilities) {
            self.0.push((format!("{prefix} · P({id})"), p));
        }
    }

    fn scores(&mut self, stage: &str, q: usize, scores: &[f64]) {
        let total = scores.iter().sum::<f64>();
        let best = scores.iter().copied().fold(0., f64::max);
        let first = scores.iter().position(|&s| s == best).unwrap();
        let p = scores.iter().map(|s| s / total).collect::<Vec<_>>();
        self.prediction(stage, q, IDS[first], &p);
    }

    fn check(&self, row: &Measurement, reference: bool) -> Result<()> {
        let names = row.outputs.as_ref().context("missing Bayes labels")?;
        let values = if reference { &row.reference } else { &row.rust };
        ensure!(names.len() == self.0.len() && values.len() == self.0.len());
        for ((key, expected), (name, actual)) in self.0.iter().zip(names.iter().zip(values)) {
            // Class IDs, masses, counts, impossible classes and exact Rust
            // ties admit no rounding error. Only interior probabilities do.
            let exact = !key.contains(" · P(")
                || *expected == 0.
                || *expected == 1.
                || (!reference && *expected == 0.5);
            let tol = if exact { 0. } else { row.tolerance };
            ensure!(
                name == key && (actual - expected).abs() <= tol,
                "expected {key} = {expected}, got {name} = {actual}"
            );
        }
        Ok(())
    }

    fn both(&self, row: &Measurement) -> Result<()> {
        self.check(row, false)?;
        self.check(row, true)
    }
}

fn words(name: &str, difficult: bool) -> Expected {
    let binary = name == "BernoulliNB";
    let mut result = Expected::default();
    for stage in if difficult {
        &["Fit", "Update"][..]
    } else {
        &["Fit"][..]
    } {
        let added = if *stage == "Update" { 0.5 } else { 0. };
        let (mass, counts, copies) = if difficult {
            // Class 7 includes a blank of mass 1/2. Class 99 is declared
            // with zero mass, then receives three copies of the first word.
            (
                vec![0.75, 2., added],
                vec![
                    [0.25, 0.],
                    [0., 2.],
                    [if binary { added } else { 3. * added }, 0.],
                ],
                3,
            )
        } else {
            let diagonal = if binary { [1.5, 3.] } else { [2.5, 4.] };
            (vec![1.5, 3.], vec![[diagonal[0], 0.], [0., diagonal[1]]], 1)
        };
        result.classes(stage, &mass);
        result.counts(stage, &counts);
        for (i, [a, b]) in [[copies, 0], [0, 1], [0, 0]].into_iter().enumerate() {
            let mut scores = vec![];
            for (&m, &[x, y]) in mass.iter().zip(&counts) {
                if binary {
                    // Presence is determined before weighting. Absence also votes.
                    let event = |n, hits: f64| (if n == 0 { m - hits } else { hits }) + 0.5;
                    scores.push(m * event(a, x) * event(b, y) / (m + 1.).powi(2));
                } else {
                    // With two classes, reciprocal complement likelihoods
                    // normalize like ordinary likelihoods with equal priors.
                    let prior = if name == "ComplementNB" { 1. } else { m };
                    let p = (x + 0.5) / (x + y + 1.);
                    scores.push(prior * p.powi(a) * (1. - p).powi(b));
                }
            }
            result.scores(stage, i + 1, &scores);
        }
    }
    result
}

fn categories(difficult: bool) -> Expected {
    let mut result = Expected::default();
    if !difficult {
        result.classes("Fit", &[1.5, 3.]);
        for j in 1..=2 {
            result.0.push((format!("Fit · Batch width {j}"), 3.));
        }
        // Each feature has three codes. Smoothed denominators are 3 and
        // 4.5; multiply the two conditional chances by the class mass.
        result.scores("Fit", 1, &[1. / 3., 1. / 27.]);
        result.scores("Fit", 2, &[1. / 24., 35. / 27.]);
        result.scores("Fit", 3, &[1. / 6., 7. / 27.]);
        return result;
    }
    for (stage, mass, batch, width) in [
        ("2 rows", 1., 2., 2.),
        ("3 rows", 1., 4., 4.),
        ("Update", 1.5, 1., 4.),
    ] {
        result.classes(stage, &[mass, 3.]);
        result.0.push((format!("{stage} · Batch width 1"), batch));
        result.scores(
            stage,
            1,
            &[mass * (1. + mass) / (mass + width), 3. / (3. + width)],
        );
    }
    // Code 3 is still accepted even though the last batch saw only 0.
    result.scores("Update", 2, &[1.5 / 5.5, 3. / 7.]);
    result
}

fn ties(row: &Measurement) -> Result<()> {
    // In this two-word example, subtract the common score before
    // exponentiating. A difference of one token gives log(2)/(2 log(9/2)).
    let p = 1. / (1. + (2_f64.ln() / (2. * 4.5_f64.ln())).exp());
    for reference in [false, true] {
        let mut result = Expected::default();
        result.classes("Fit", &[1., 0.5]);
        result.counts("Fit", &[[0., 1.], [0., 0.]]);
        result.prediction("Fit", 1, 7, &[0.5; 2]);
        // Preserve the two observed departures from the formula on this host.
        result.prediction("Fit", 2, if reference { 41 } else { 7 }, &[0.5; 2]);
        result.prediction("Fit", 3, 41, &[p, 1. - p]);
        result.prediction("Fit", 4, 7, &[1. - p, p]);
        result.prediction("Fit", 5, 7, &[if reference { 1. } else { 0.5 }; 2]);
        result.check(row, reference)?;
    }
    Ok(())
}

pub(super) fn verify(report: &Report) -> Result<()> {
    if report.revision != STUDY && !report.records.iter().any(|r| r.operation == WIDTH) {
        return Ok(());
    }
    for name in [
        "BernoulliNB",
        "MultinomialNB",
        "ComplementNB",
        "CategoricalNB",
    ] {
        let mut input = json!({
            "estimator":name, "x":[[2,0],[0,1],[1,0],[0,2]], "y":[7,41,7,41],
            "weights":[1,2,0.5,1], "options":{"alpha":0.5}, "query":[[1,0],[0,1],[0,0]]
        });
        let categorical = name == "CategoricalNB";
        let row = record(report, &input, "ordinary", FIT)?;
        if categorical {
            categories(false)
        } else {
            words(name, false)
        }
        .both(row)?;
        input["csr"] = json!(!categorical);
        input["update"] = json!({"x":[[2,0],[0,1]], "y":[7,41], "weights":[0,0]});
        let bad = record(
            report,
            &input,
            "invalid",
            "partial_fit → reject all-zero weights after reload (ValueError)",
        )?;
        ensure!(
            bad.rust == [1.]
                && bad
                    .rejection
                    .as_ref()
                    .is_some_and(|error| error.stage == "partial_fit"
                        && error.condition == "all-zero weights after reload"
                        && error.reference.contains("non-zero")
                        && error
                            .rust
                            .as_deref()
                            .is_some_and(|s| s.contains("positive mass")))
        );
        match name {
            "CategoricalNB" => {
                let input = json!({
                    "estimator":name, "x":[[0],[1],[3]], "y":[7,41,7], "weights":[1,3,0],
                    "train_sizes":[2,3], "query":[[0]],
                    "update":{"x":[[0]],"y":[7],"weights":[0.5],"query":[[0],[3]]}
                });
                categories(true).both(record(report, &input, "difficult", WIDTH)?)?;
            }
            "ComplementNB" => {
                let input = json!({
                    "estimator":name, "csr":true, "x":[[0,1],[0,0]], "y":[7,41], "weights":[1,0.5],
                    "options":{"norm":true}, "query":[[3,3],[7,7],[4,3],[3,4],[1e100,1e100]]
                });
                ties(record(report, &input, "difficult", TIE)?)?;
            }
            _ => {
                let input = json!({
                    "estimator":name, "csr":true, "x":[[1,0],[0,1],[0,0],[2,1]], "y":[7,41,7,99],
                    "weights":[0.25,2,0.5,0], "options":{"alpha":0.5}, "query":[[3,0],[0,1],[0,0]],
                    "update":{"x":[[3,0]],"y":[99],"weights":[0.5]}
                });
                words(name, true).both(record(report, &input, "difficult", UPDATE)?)?;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn study() -> Report {
        serde_json::from_str(include_str!(
            "../../../../docs/reliability/runs/operations-07f7910.json"
        ))
        .unwrap()
    }

    #[test]
    fn matching_corruption_is_not_agreement() -> Result<()> {
        verify(&study())?;
        for (model, key, wrong) in [
            ("BernoulliNB", "Fit · Class 1", 41.),
            ("BernoulliNB", "Fit · Mass 99", 0.5),
            ("MultinomialNB", "Update · Count 99 · word 1", 0.5),
            ("CategoricalNB", "3 rows · Batch width 1", 2.),
            ("CategoricalNB", "3 rows · query 1 · Label", 7.),
            ("CategoricalNB", "Update · query 2 · P(7)", 0.5),
            ("ComplementNB", "Fit · query 1 · Label", 41.),
            ("ComplementNB", "Fit · query 5 · P(7)", 0.5),
        ] {
            let mut report = study();
            let row = report
                .records
                .iter_mut()
                .find(|r| r.models == [format!("naive_bayes.{model}")] && r.case == "difficult")
                .unwrap();
            let i = row
                .outputs
                .as_ref()
                .unwrap()
                .iter()
                .position(|s| s == key)
                .unwrap();
            row.rust[i] = wrong;
            row.reference[i] = wrong;
            row.observed = row
                .rust
                .iter()
                .zip(&row.reference)
                .map(|(a, b)| (a - b).abs())
                .fold(0., f64::max);
            row.outcome()?;
            assert!(verify(&report).is_err(), "accepted {model} {key}");
        }
        Ok(())
    }

    #[test]
    fn a_new_digest_cannot_substitute_another_intervention_or_rejection() -> Result<()> {
        let mut report = study();
        let row = report
            .records
            .iter_mut()
            .find(|r| r.operation == WIDTH)
            .unwrap();
        let mut input: Value = serde_json::from_str(&row.fixture)?;
        input["weights"][2] = json!(1);
        row.fixture = serde_json::to_string(&input)?;
        row.fixture_sha256 = digest(&row.fixture);
        assert_eq!(row.outcome()?, "passed");
        assert!(verify(&report).is_err());
        let mut report = study();
        let row = report
            .records
            .iter_mut()
            .find(|r| r.models == ["naive_bayes.CategoricalNB"] && r.case == "invalid")
            .unwrap();
        row.rejection.as_mut().unwrap().stage = "fit".into();
        row.operation = row.operation.replace("partial_fit", "fit");
        row.outputs = Some(vec!["ValueError at fit (1 = yes)".into()]);
        assert!(row.verify_format(3).is_err());
        report
            .records
            .retain(|r| !r.models[0].starts_with("naive_bayes."));
        assert!(verify(&report).is_err());
        Ok(())
    }
}
