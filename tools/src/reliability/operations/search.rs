//! Check the two outer searches independently. A gap of 990,000 in α
//! would mask any wrong vote, fold, rank or margin in these records.
use super::{Measurement, Report};
use anyhow::{Context, Result, ensure};

const STUDY: &str = "a8136a907c1358f932828f9160bd1a6297510cea";
const VOTES: &str = "move sample_weight to a step → reload → scores, selected constant and priors";
const READINGS: &str = "change COO storage width → reload → scores, selected α, margins and labels";
const INVALID: &str = "fit → reject two weights for six search rows (ValueError)";

// In each triple: votes, repeated coordinates, and the isolated fit rejection.
// These pin the full input, including the scikit-learn estimator, fold IDs,
// search space and draw protocol. Measurement::outcome checks the raw bytes.
const INPUTS: [(&str, [&str; 3]); 2] = [
    (
        "model_selection.GridSearchCV",
        [
            "58824a65de02c00df0646c13b97837321b801bcb040c0944b3a630727591c38c",
            "7ea35a28a65216b376f467f290271c079305e9045e45d0955f8065b8ecc3da2c",
            "24185cb2a8976e9065532910dc31b38a9cf2b3920f40e044e1c499bce35f64d2",
        ],
    ),
    (
        "model_selection.RandomizedSearchCV",
        [
            "3a1bc1a375d0249c690817d6ee9987d51b57c4045f2de111fbecdae1701690d9",
            "268f02bda212c2a658f7bcc023efef383b391e5f397dc05e4fa198fee179d23d",
            "b3a2f9116dc0d3b0f18c68be3c837adc8d711e3e3d7733e0e1a3d8230e9df4d5",
        ],
    ),
];

type Outputs = Vec<(String, f64)>;

fn check(row: &Measurement, values: &[f64], expected: &Outputs) -> Result<()> {
    let labels = row.outputs.as_ref().context("missing search labels")?;
    ensure!(values.len() == expected.len() && labels.len() == values.len());
    for ((key, &value), (name, target)) in labels.iter().zip(values).zip(expected) {
        let tol = if name.ends_with(" · Margin") {
            1e-12
        } else {
            0.
        };
        ensure!(
            key == name && (value - target).abs() <= tol,
            "expected {name} = {target}"
        );
    }
    Ok(())
}

fn selection(out: &mut Outputs, mode: &str, key: &str, scores: &[(i64, [f64; 2])]) -> i64 {
    let mean = |[a, b]: [f64; 2]| (a + b) / 2.;
    let mut best = (0, -1.);
    for &(param, pair) in scores {
        let prefix = format!("{mode} · {key} {param}");
        let score = mean(pair);
        let rank = 1 + scores.iter().filter(|(_, p)| mean(*p) > score).count();
        out.push((format!("{prefix} · Fold 1"), pair[0]));
        out.push((format!("{prefix} · Fold 2"), pair[1]));
        out.push((format!("{prefix} · Mean"), score));
        out.push((format!("{prefix} · Rank"), rank as f64));
        if score > best.1 {
            best = (param, score);
        }
    }
    out.push((
        format!("{mode} · Selected {}", key.to_lowercase()),
        best.0 as f64,
    ));
    out.push((format!("{mode} · Best score"), best.1));
    best.0
}

fn votes(random: bool) -> Outputs {
    let mut out = vec![];
    let order = if random { [1, 0] } else { [0, 1] };
    for (route, mass) in [("sample_weight", 5.), ("guess__sample_weight", 1.)] {
        let scores = order.map(|label| {
            let hits = if label == 1 { mass } else { 2. };
            (label, [hits / (2. + mass); 2])
        });
        let winner = selection(&mut out, route, "Constant", &scores);
        out.push((format!("{route} · Prior 0"), 2. / 7.));
        out.push((format!("{route} · Prior 1"), 5. / 7.));
        out.push((format!("{route} · Later score"), (2 - winner) as f64 / 3.));
    }
    out
}

const WEIGHTS: [i64; 6] = [1, 2, 3, 1, 2, 3];
const SIGNS: [i64; 6] = [-1, 1, -1, 1, -1, 1];

// Solve the two normal equations in integers, with an unpenalized intercept.
// For these fixed inputs all products are below 2^32. Round only the final ratio.
fn plane(x: &[i64; 6], train: std::ops::Range<usize>, alpha: i64) -> impl Fn(i64) -> f64 {
    let (mut n, mut sx, mut sy, mut xx, mut xy) = (0, 0, 0, alpha, 0);
    for i in train {
        let (w, t, y) = (WEIGHTS[i], x[i], SIGNS[i]);
        n += w;
        sx += w * t;
        sy += w * y;
        xx += w * t * t;
        xy += w * t * y;
    }
    let det = n * xx - sx * sx;
    let slope = n * xy - sx * sy;
    let bias = xx * sy - sx * xy;
    move |q| (slope * q + bias) as f64 / det as f64
}

fn readings(random: bool, reference: bool) -> Outputs {
    let mut out = vec![];
    let mut order = [1, 10_000, 1_000_000];
    if random {
        order.swap(0, 1);
    }
    for storage in ["uint8", "float64"] {
        let mut x = [30, 30, 90, 30, 30, 150].map(|v| 2 * v);
        if reference && storage == "uint8" {
            x[5] %= 256;
        }
        let scores = order.map(|alpha| {
            let scores = [(3..6, 0..3), (0..3, 3..6)].map(|(train, test)| {
                let margin = plane(&x, train, alpha);
                let hits: i64 = test
                    .filter(|&i| (margin(x[i]) > 0.) == (SIGNS[i] > 0))
                    .map(|i| WEIGHTS[i])
                    .sum();
                hits as f64 / 6.
            });
            (alpha, scores)
        });
        let alpha = selection(&mut out, storage, "α", &scores);
        let margin = plane(&x, 0..6, alpha);
        for q in [60, 180, 300] {
            let prefix = format!("{storage} · Reading {q}");
            out.push((format!("{prefix} · Margin"), margin(q)));
            out.push((format!("{prefix} · Label"), f64::from(margin(q) > 0.)));
        }
    }
    out
}

pub(super) fn verify(report: &Report) -> Result<()> {
    if report.revision != STUDY
        && !report
            .records
            .iter()
            .any(|r| matches!(r.operation.as_str(), VOTES | READINGS))
    {
        return Ok(());
    }
    ensure!(report.format == Some(3) && report.reference_version == "1.10.0");
    for (model, [ordinary, sparse, invalid]) in INPUTS {
        let random = model.ends_with("RandomizedSearchCV");
        let find = |hash: &str, case: &str, operation: &str| {
            let row = report
                .records
                .iter()
                .find(|row| {
                    row.models == [model]
                        && row.fixture_sha256 == hash
                        && row.case == case
                        && row.operation == operation
                })
                .with_context(|| format!("missing {model} {case}"))?;
            let (layout, tolerance) = if case == "difficult" {
                ("uint8 and float64 COO → CSR", 1e-12)
            } else {
                ("dense", 0.)
            };
            ensure!(row.representation == layout && row.tolerance == tolerance);
            Ok::<_, anyhow::Error>(row)
        };
        let row = find(ordinary, "ordinary", VOTES)?;
        let expected = votes(random);
        check(row, &row.rust, &expected)?;
        check(row, &row.reference, &expected)?;
        let row = find(sparse, "difficult", READINGS)?;
        ensure!(row.outcome()? == "known difference");
        check(row, &row.rust, &readings(random, false))?;
        check(row, &row.reference, &readings(random, true))?;
        let row = find(invalid, "invalid", INVALID)?;
        ensure!(row.rust == [1.] && row.reference == [1.]);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn archive() -> Report {
        serde_json::from_str(include_str!(
            "../../../../docs/reliability/runs/operations-a8136a9.json"
        ))
        .unwrap()
    }

    #[test]
    fn wrong_scores_can_agree_or_hide_below_the_penalty_gap() -> Result<()> {
        for (case, label, wrong) in [
            ("ordinary", "sample_weight · Later score", 5. / 7.),
            ("ordinary", "guess__sample_weight · Prior 1", 1. / 3.),
            ("difficult", "uint8 · α 10000 · Fold 1", 2. / 3.),
            ("difficult", "float64 · α 10000 · Rank", 3.),
            ("difficult", "float64 · Reading 180 · Margin", 0.),
            ("difficult", "float64 · Reading 300 · Label", 0.),
        ] {
            let mut report = archive();
            let row = report
                .records
                .iter_mut()
                .find(|r| r.models == ["model_selection.RandomizedSearchCV"] && r.case == case)
                .unwrap();
            let i = row
                .outputs
                .as_ref()
                .unwrap()
                .iter()
                .position(|s| s == label)
                .unwrap();
            let before = row.outcome()?;
            row.rust[i] = wrong;
            row.reference[i] = wrong;
            ensure!(row.outcome()? == before);
            assert!(verify(&report).is_err(), "{label}");
        }
        Ok(())
    }

    #[test]
    fn new_digest_cannot_substitute_a_different_draw_or_a_missing_fit() -> Result<()> {
        let mut report = archive();
        verify(&report)?;
        let last = report.records.pop().unwrap();
        assert!(verify(&report).is_err());
        report.records.push(last);
        let row = report
            .records
            .iter_mut()
            .find(|row| row.fixture_sha256 == INPUTS[1].1[1])
            .unwrap();
        row.fixture = row
            .fixture
            .replace("random_state\":23", "random_state\":42");
        row.fixture_sha256 = super::super::digest(&row.fixture);
        assert_eq!(row.outcome()?, "known difference");
        assert!(verify(&report).is_err());
        Ok(())
    }
}
