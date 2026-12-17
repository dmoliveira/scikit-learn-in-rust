//! Reconstruct the blank-document intervention and its two direct checks.
//! Equal output vectors alone cannot detect a dropped zero row in both fits.
use super::{Measurement, Report, digest};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};

const WORDS: &str = "feature_extraction.CountVectorizer";
const MEANS: &str = "neighbors.NearestCentroid";
const STUDY: &str = "327ad628f992d953a780c52cdebdb03f9be8b4c3";
const PIPELINE: &str =
    "word counts with or without a blank document → reload → class means and labels";

fn record<'a>(
    report: &'a Report,
    models: &[&str],
    case: &str,
    representation: &str,
    input: Value,
) -> Result<&'a Measurement> {
    let hash = digest(serde_json::to_vec(&input)?);
    let row = report
        .records
        .iter()
        .find(|r| r.fixture_sha256 == hash)
        .with_context(|| format!("missing {case} text fixture for {models:?}"))?;
    ensure!(
        row.models == models
            && row.case == case
            && row.representation == representation
            && row.tolerance == 0.,
        "unexpected scope for {models:?} {case}"
    );
    Ok(row)
}

#[derive(Default)]
struct Pairs {
    names: Vec<String>,
    rust: Vec<f64>,
    reference: Vec<f64>,
}

impl Pairs {
    fn add(&mut self, name: String, value: f64) {
        self.pair(name, value, value);
    }

    fn pair(&mut self, name: String, rust: f64, reference: f64) {
        self.names.push(name);
        self.rust.push(rust);
        self.reference.push(reference);
    }

    fn check(&self, row: &Measurement) -> Result<()> {
        ensure!(
            row.outputs.as_ref() == Some(&self.names)
                && row.rust == self.rust
                && row.reference == self.reference,
            "unexpected text projection, class order or decision in {}",
            row.fixture_sha256
        );
        Ok(())
    }

    fn classes(&mut self, prefix: &str) {
        self.add(format!("{prefix} · Class 1"), 7.);
        self.add(format!("{prefix} · Class 2"), 99.);
    }

    fn fit(&mut self, prefix: &str, n: usize, features: [&str; 2], query: &[[f64; 2]]) {
        self.classes(prefix);
        // Two red tokens in the first document; two blue documents.
        // A fourth row contributes no tokens but doubles the red divisor.
        let red = 2. / (n - 2) as f64;
        for (key, center) in [(7, [1.5, 0.]), (99, [0., red])] {
            for (feature, value) in features.into_iter().zip(center) {
                self.add(format!("{prefix} · Mean {key} · {feature}"), value);
            }
        }
        for (i, &[b, r]) in query.iter().enumerate() {
            let blue_cost = (b - 1.5).powi(2) + r * r;
            let red_cost = b * b + (r - red).powi(2);
            self.add(
                format!("{prefix} · query {} · Label", i + 1),
                if blue_cost <= red_cost { 7. } else { 99. },
            );
        }
    }
}

fn projection(row: &Measurement, query: &[[f64; 2]]) -> Result<()> {
    ensure!(row.operation == "fit → vocabulary, CSR offsets, indices and counts");
    let mut pairs = Pairs::default();
    let mut columns = Vec::new();
    pairs.add("CSR offset 0".into(), 0.);
    for (i, counts) in query.iter().enumerate() {
        columns.extend((0..2).filter(|&j| counts[j] != 0.));
        pairs.add(format!("CSR offset {}", i + 1), columns.len() as f64);
    }
    for (i, j) in columns.into_iter().enumerate() {
        pairs.add(format!("Stored column · entry {}", i + 1), j as f64);
    }
    for (i, counts) in query.iter().enumerate() {
        for (term, &value) in ["blue", "red"].into_iter().zip(counts) {
            pairs.add(format!("Transform · query {}, {term}", i + 1), value);
        }
    }
    pairs.check(row)
}

fn boundary(report: &Report) -> Result<()> {
    let row = record(
        report,
        &[MEANS],
        "difficult",
        "dense and CSR",
        json!({
            "layouts": ["dense", "CSR"], "query": [[0.125], [0.15625], [0.16], [0.17]],
            "x": [[1_000_000_000_000_000_i64], [1], [-1_000_000_000_000_000_i64], [0], [0]],
            "y": [99, 99, 99, 7, 7]
        }),
    )?;
    ensure!(row.operation == "fit → reload → classes, means and labels" && row.reason.is_some());
    let mut pairs = Pairs::default();
    for layout in ["dense", "CSR"] {
        pairs.classes(layout);
        pairs.add(format!("{layout} · Mean 7 · x0"), 0.);
        let rounded = layout == "CSR";
        pairs.pair(
            format!("{layout} · Mean 99 · x0"),
            1. / 3.,
            if rounded { 5. / 16. } else { 1. / 3. },
        );
        // Compare to 1/6 and 5/32 in units of 1/100000. At the second
        // midpoint the CSR reference ties and still selects class 7.
        for (i, q) in [12500, 15625, 16000, 17000].into_iter().enumerate() {
            let exact = if 6 * q <= 100000 { 7. } else { 99. };
            pairs.pair(
                format!("{layout} · query {} · Label", i + 1),
                exact,
                if rounded && 32 * q > 500000 {
                    99.
                } else {
                    exact
                },
            );
        }
    }
    pairs.check(row)
}

pub(super) fn verify(report: &Report) -> Result<()> {
    if report.revision != STUDY && !report.records.iter().any(|r| r.operation == PIPELINE) {
        return Ok(());
    }
    let docs = ["red red", "blue", "blue blue", ""];
    let query = ["green", "red", "blue", ""];
    let count = |doc: &str| {
        ["blue", "red"].map(|term| doc.split_whitespace().filter(|&word| word == term).count())
    };
    let counts = query.map(|doc| count(doc).map(|v| v as f64));
    let text = "documents → CSR";
    let y = [99, 7, 7, 99];
    let x = docs.map(count);
    let ordinary = record(
        report,
        &[WORDS],
        "ordinary",
        text,
        json!({"x": docs[..3], "query": ["blue blue", "red blue"]}),
    )?;
    projection(ordinary, &[[2., 0.], [1., 1.]])?;
    let difficult = record(
        report,
        &[WORDS],
        "difficult",
        text,
        json!({"x": docs, "query": query}),
    )?;
    projection(difficult, &counts)?;
    let direct = record(
        report,
        &[MEANS],
        "ordinary",
        "CSR",
        json!({
            "csr": true, "x": x, "y": y, "query": [[0, 0], [0.75, 0.5], [0, 1], [1, 0]]
        }),
    )?;
    ensure!(direct.operation == "fit → reload → classes, means and labels");
    let mut means = Pairs::default();
    means.fit(
        "CSR",
        4,
        ["x0", "x1"],
        &[[0., 0.], [0.75, 0.5], [0., 1.], [1., 0.]],
    );
    means.check(direct)?;
    boundary(report)?;
    let empty = record(
        report,
        &[WORDS],
        "invalid",
        text,
        json!({"x": ["!", "a", ""]}),
    )?;
    let width = record(
        report,
        &[MEANS],
        "invalid",
        "CSR",
        json!({"csr": true, "x": x, "y": y, "query": [[0]]}),
    )?;
    for (rejected, condition) in [
        (empty, "empty vocabulary"),
        (width, "one column after fitting two"),
    ] {
        ensure!(
            rejected.rust == [1.]
                && rejected
                    .rejection
                    .as_ref()
                    .is_some_and(|r| r.condition == condition)
        );
    }
    let shared = record(
        report,
        &[WORDS, MEANS],
        "pipeline",
        text,
        json!({"x": docs, "y": y, "query": query, "train_sizes": [3, 4]}),
    )?;
    ensure!(shared.operation == PIPELINE);
    let mut fits = Pairs::default();
    for n in [3, 4] {
        fits.fit(&format!("{n} rows"), n, ["blue", "red"], &counts);
    }
    fits.check(shared)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn study() -> Report {
        serde_json::from_str(include_str!(
            "../../../../docs/reliability/runs/operations-327ad62.json"
        ))
        .unwrap()
    }

    #[test]
    fn matching_wrong_counts_ties_and_class_ids_fail_even_when_the_gap_is_right() -> Result<()> {
        for (case, model, label, wrong) in [
            ("difficult", WORDS, "CSR offset 1", 1.),
            ("ordinary", MEANS, "CSR · query 2 · Label", 99.),
            ("pipeline", MEANS, "4 rows · Mean 99 · red", 2.),
            ("pipeline", MEANS, "4 rows · query 1 · Label", 7.),
            ("difficult", MEANS, "CSR · Class 1", 99.),
            ("difficult", MEANS, "CSR · query 2 · Label", 99.),
        ] {
            let mut report = study();
            let row = report
                .records
                .iter_mut()
                .find(|r| r.case == case && r.models.last().unwrap() == model)
                .unwrap();
            let index = row
                .outputs
                .as_ref()
                .unwrap()
                .iter()
                .position(|s| s == label)
                .unwrap();
            row.rust[index] = wrong;
            row.reference[index] = wrong;
            row.outcome()?;
            assert!(verify(&report).is_err(), "accepted wrong {label}");
        }
        Ok(())
    }

    #[test]
    fn the_blank_row_and_both_direct_comparisons_are_required() -> Result<()> {
        let mut report = study();
        verify(&report)?;
        let row = report
            .records
            .iter_mut()
            .find(|r| r.operation == PIPELINE)
            .unwrap();
        let mut input: Value = serde_json::from_str(&row.fixture)?;
        input["x"][3] = json!("red");
        row.fixture = serde_json::to_string(&input)?;
        row.fixture_sha256 = digest(&row.fixture);
        assert_eq!(row.outcome()?, "passed");
        assert!(verify(&report).is_err());
        for model in [WORDS, MEANS] {
            let mut report = study();
            report.records.retain(|r| r.models != [model]);
            assert!(verify(&report).is_err(), "accepted missing {model}");
        }
        Ok(())
    }
}
