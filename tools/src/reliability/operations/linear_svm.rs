//! Check both planes, not just their distance. A label gap of one can
//! otherwise hide a bad fold score, a moved column or an incorrect sign.
use super::{Measurement, Report, digest};
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use serde_json::{Value, json};

const STUDY: &str = "4b44bc8a3fbda0bc877bbcf4bbf9dde73bd24a4a";
const PIPELINE: &str =
    "one-hot → weighted hinge grid → reload → fold scores, coefficients, margins and labels";
const INPUT: &str = "2720b5fe613255b890583ce853858e4cd91a0f4a3bca37d3c6f4b90e9147c1ef";

fn direct(
    report: &Report,
    name: &str,
    case: &str,
    mut input: Value,
    expected: &[(String, f64)],
) -> Result<()> {
    input["reference"] = json!({"dual":true, "random_state":42});
    let hash = digest(serde_json::to_vec(&input)?);
    let row = report
        .records
        .iter()
        .find(|r| r.fixture_sha256 == hash)
        .with_context(|| format!("missing {case} fixture for {name}"))?;
    let operation = match (case, name) {
        ("invalid", _) => "fit → reject all-zero sample weights (ValueError)",
        (_, "LinearSVC") => "weighted fit → reload → classes, predict, decision_function",
        _ => "weighted fit → reload → compare slopes and predictions for both ε losses",
    };
    let labels = row.outputs.as_ref().context("missing SVM outputs")?;
    ensure!(
        row.models == [format!("svm.{name}")]
            && row.case == case
            && row.operation == operation
            && row.representation == if input["csr"] == true { "CSR" } else { "dense" }
            && row.tolerance == if case == "invalid" { 0. } else { 1e-14 }
            && row.reason.is_none()
            && labels.len() == expected.len()
    );
    for values in [&row.rust, &row.reference] {
        ensure!(values.len() == expected.len());
        for ((key, &v), (label, target)) in labels.iter().zip(values).zip(expected) {
            let tol = if target.fract() == 0. {
                0.
            } else {
                row.tolerance
            };
            ensure!(
                key == label && (v - target).abs() <= tol,
                "expected {label} = {target}"
            );
        }
    }
    Ok(())
}

fn classification(report: &Report) -> Result<()> {
    let mut options = json!({
        "C":0.0625,"class_weight":"balanced","dual":true,"fit_intercept":false,"loss":"hinge"
    });
    let binary = json!({
        "options":options,"query":[[-1],[0],[1]],"weights":[1,3,0],"x":[[-1],[2],[16]],"y":[7,41,7]
    });
    // Equalized costs are 1/8 on both active rows. The zero query
    // selects the first ID, as does the zero-cost indicator below.
    let mut expected = vec![("Class 1".into(), 7.), ("Class 2".into(), 41.)];
    for (i, id) in [7., 7., 41.].into_iter().enumerate() {
        expected.push((format!("Label · query {}", i + 1), id));
    }
    for (i, x) in [-1., 0., 1.].into_iter().enumerate() {
        expected.push((format!("Margin · query {}, class 41", i + 1), x * 3. / 8.));
    }
    direct(report, "LinearSVC", "ordinary", binary, &expected)?;

    let eye: [[u8; 6]; 6] = std::array::from_fn(|i| std::array::from_fn(|j| u8::from(i == j)));
    let y = [9, 9, 9, 6, 6, 2];
    options["C"] = json!(0.125);
    options["loss"] = json!("squared_hinge");
    let multi = json!({
        "options":options,"csr":true,"query":eye,"x":eye,"y":y,"weights":[0,1,2,3,4,5]
    });
    let mut expected = vec![
        ("Class 1".into(), 2.),
        ("Class 2".into(), 6.),
        ("Class 3".into(), 9.),
    ];
    for (i, label) in [2., 9., 9., 6., 6., 2.].into_iter().enumerate() {
        expected.push((format!("Label · query {}", i + 1), label));
    }
    // Orthogonal rows: |w| = 2c/(1+2c). Only the positive side of
    // each one-vs-rest fit gets the weighted class multiplier 5/mass.
    for (i, label) in y.into_iter().enumerate() {
        for (id, mass) in [(2, 5.), (6, 7.), (9, 3.)] {
            let w = i as f64;
            let score = if id == label {
                5. * w / (4. * mass + 5. * w)
            } else {
                -w / (4. + w)
            };
            expected.push((format!("Margin · query {}, class {id}", i + 1), score));
        }
    }
    direct(report, "LinearSVC", "difficult", multi, &expected)
}

fn regression(report: &Report) -> Result<()> {
    let losses = ["epsilon_insensitive", "squared_epsilon_insensitive"];
    let mut input = json!({
        "losses":losses,"options":{"C":2,"epsilon":0.5,"fit_intercept":false},
        "query":[[-2],[0],[2]],"weights":[0.25],"x":[[1]],"y":[2]
    });
    let mut expected = vec![];
    // Minimize w²/2 + (1.5-w)^p/2 for p=1,2. Adding a zero-cost
    // observation whose squared norm overflows must leave both fits intact.
    for (loss, slope) in losses.into_iter().zip([0.5, 0.75]) {
        expected.push((format!("{loss} · Slope"), slope));
        for (i, x) in [-2., 0., 2.].into_iter().enumerate() {
            expected.push((format!("{loss} · Prediction · query {}", i + 1), x * slope));
        }
    }
    direct(report, "LinearSVR", "ordinary", input.clone(), &expected)?;
    input["csr"] = json!(true);
    input["x"] = json!([[1], [2_f64.powi(550)]]);
    input["y"] = json!([2, -7]);
    input["weights"] = json!([0.25, 0]);
    direct(report, "LinearSVR", "difficult", input, &expected)
}

#[derive(Deserialize)]
struct Grid {
    x: Vec<[String; 2]>,
    y: Vec<String>,
    weights: Vec<f64>,
    fold_ids: Vec<usize>,
    query: [[String; 2]; 7],
}

/// A certificate for the full-data minimum, independent of the optimizer.
/// Each hue/tone group can supply net hinge mass 1/3 along its hue's
/// sign. Summing gives slopes +1 and -1, with tones and bias cancelling.
fn certify(data: &Grid) -> Result<[f64; 3]> {
    let mut hits = [0.; 3];
    let mut mass = [0_i64; 2];
    let mut cells = [[[0_i64; 2]; 3]; 2];
    for (i, [hue, tone]) in data.x.iter().enumerate() {
        let h = usize::from(hue == "sky");
        let t = ["light", "dark", "medium"]
            .iter()
            .position(|s| s == tone)
            .context("tone")?;
        let y = usize::from(data.y[i] == "sky");
        let quarters = (4. * data.weights[i]) as i64;
        hits[data.fold_ids[i]] += f64::from(h == y);
        mass[y] += quarters;
        cells[h][t][y] += quarters;
    }
    ensure!(mass == [265, 318]);
    for (h, tones) in cells.iter().enumerate() {
        for counts in tones {
            // C = 1/40, class multiplier = total/(2*mass), weight in
            // quarters. Pay all errors first, then choose the subgradient
            // at each correct hinge kink. Clear denominators exactly.
            let net = counts[h] * mass[1 - h] - counts[1 - h] * mass[h];
            ensure!(3 * (mass[0] + mass[1]) * net >= 320 * mass[0] * mass[1]);
        }
    }
    Ok(hits.map(|n| n / 50.))
}

fn pipeline(row: &Measurement) -> Result<()> {
    ensure!(
        row.models == ["preprocessing.OneHotEncoder", "svm.LinearSVC"]
            && row.case == "pipeline"
            && row.operation == PIPELINE
            && row.representation == "dense → CSR"
            && row.tolerance == 1e-4
            && row.fixture_sha256 == INPUT
            && digest(&row.fixture) == INPUT
    );
    let data: Grid = serde_json::from_str(&row.fixture)?;
    let accuracy = certify(&data)?;
    let names = row.outputs.as_ref().context("missing grid outputs")?;
    ensure!(names.len() == 64 && row.rust.len() == 64 && row.reference.len() == 64);
    let mut entries = names.iter().zip(row.rust.iter().zip(&row.reference));
    for (key, tol) in [("1e-4", 1e-4), ("1e-9", 1e-9)] {
        let mut read = |field: &str, target: [f64; 2], limit: f64| -> Result<[f64; 2]> {
            let (name, (&a, &b)) = entries.next().context("missing grid response")?;
            ensure!(
                name == &format!("tol {key} · {field}"),
                "wrong field {name}"
            );
            ensure!(
                (a - target[0]).abs() <= limit && (b - target[1]).abs() <= limit,
                "wrong {name}"
            );
            ensure!(
                target[0] != target[1] || (a - b).abs() <= limit,
                "excessive gap: {name}"
            );
            Ok([a, b])
        };
        for (i, score) in accuracy.into_iter().enumerate() {
            for c in ["0.025", "0.1", "0.4"] {
                read(&format!("Fold {} · C {c}", i + 1), [score; 2], 0.)?;
            }
        }
        read("Selected C", [0.025; 2], 0.)?;
        let bias = read("Bias", [0.; 2], tol)?;
        let sky = read("hue_sky", [1.; 2], tol)?;
        let ash = read("hue_ash", [-1.; 2], tol)?;
        read("hue_missing", [0.; 2], 0.)?;
        let light = read("tone_light", [0.; 2], tol)?;
        let dark = read("tone_dark", [0.; 2], tol)?;
        read("tone_medium", [0.; 2], tol)?;
        read("tone_missing", [0.; 2], 0.)?;
        for (i, [hue, tone]) in data.query.iter().enumerate() {
            let (x, exact) = match hue.as_str() {
                "sky" => (sky, 1.),
                "ash" => (ash, -1.),
                _ => ([0.; 2], 0.),
            };
            let y = match tone.as_str() {
                "light" => light,
                "dark" => dark,
                _ => [0.; 2],
            };
            let margin = read(&format!("Margin · query {}", i + 1), [exact; 2], tol)?;
            // Rust starts at the bias. The reference adds it after CSR dot.
            ensure!(
                margin == [bias[0] + x[0] + y[0], x[1] + y[1] + bias[1]],
                "inconsistent margin"
            );
            read(
                &format!("Predict sky · query {}", i + 1),
                margin.map(|v| f64::from(v > 0.)),
                0.,
            )?;
        }
    }
    Ok(())
}

pub(super) fn verify(report: &Report) -> Result<()> {
    if report.revision != STUDY && !report.records.iter().any(|r| r.operation == PIPELINE) {
        return Ok(());
    }
    ensure!(report.format == Some(3) && report.reference_version == "1.10.0");
    classification(report)?;
    regression(report)?;
    for name in ["LinearSVC", "LinearSVR"] {
        let input = json!({
            "estimator":name,"options":{"fit_intercept":false},"csr":true,
            "weights":[0,0],"x":[[-1],[1]],"y":[7,41]
        });
        direct(
            report,
            name,
            "invalid",
            input,
            &[("ValueError at fit (1 = yes)".into(), 1.)],
        )?;
    }
    let grid = report
        .records
        .iter()
        .find(|r| r.fixture_sha256 == INPUT)
        .context("missing one-hot grid")?;
    pipeline(grid)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn archive() -> Report {
        serde_json::from_str(include_str!(
            "../../../../docs/reliability/runs/operations-4b44bc8.json"
        ))
        .unwrap()
    }

    #[test]
    fn equal_answers_can_still_use_the_wrong_class_cost() -> Result<()> {
        let mut report = archive();
        verify(&report)?;
        let row = report
            .records
            .iter_mut()
            .find(|r| r.models == ["svm.LinearSVC"] && r.case == "difficult")
            .unwrap();
        // Using a unit multiplier instead of 5/3 on the second indicator.
        let i = row
            .outputs
            .as_ref()
            .unwrap()
            .iter()
            .position(|s| s == "Margin · query 2, class 9")
            .unwrap();
        row.rust[i] = 0.2;
        row.reference[i] = 0.2;
        assert_eq!(row.outcome()?, "passed");
        assert!(verify(&report).is_err());
        Ok(())
    }

    #[test]
    fn a_label_gap_cannot_hide_changed_folds_or_a_snapped_margin() -> Result<()> {
        let mut grid = archive()
            .records
            .into_iter()
            .find(|r| r.fixture_sha256 == INPUT)
            .unwrap();
        for (name, replacement) in [
            ("Fold 1 · C 0.025", 0.84),
            ("Selected C", 0.1),
            ("hue_missing", 1e-15),
            ("tone_medium", 1e-6),
            ("Margin · query 5", 0.),
            ("Predict sky · query 5", 1.),
        ] {
            let i = grid
                .outputs
                .as_ref()
                .unwrap()
                .iter()
                .position(|s| s == &format!("tol 1e-9 · {name}"))
                .unwrap();
            let old = std::mem::replace(&mut grid.rust[i], replacement);
            assert_eq!(grid.outcome()?, "known difference");
            assert!(pipeline(&grid).is_err(), "{name}");
            grid.rust[i] = old;
        }
        Ok(())
    }
}
