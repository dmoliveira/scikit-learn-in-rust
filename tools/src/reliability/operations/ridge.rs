//! The weight selector slices a single recorded response. Verify the slice
//! boundaries, class mapping and zero-weight control before indexing it.
use super::{Measurement, digest};
use anyhow::{Context, Result, ensure};
use serde_json::Value;

const PATH: [&str; 8] = [
    "drop", "0", "0.000010", "0.000011", "0.000040", "0.000050", "0.001", "1",
];
const WIDTH: usize = 3 + 4 + 4 * 3; // class IDs, four labels and their signed margins

pub(super) fn verify(records: &[Measurement]) -> Result<()> {
    for path in records {
        let mut fixture: Value = serde_json::from_str(&path.fixture)?;
        let Some(weights) = fixture
            .as_object_mut()
            .and_then(|f| f.remove("last_row_weights"))
        else {
            continue;
        };
        let key = digest(serde_json::to_vec(&fixture)?);
        let base = records
            .iter()
            .find(|r| r.fixture_sha256 == key && r.models == path.models)
            .context("weight path needs the original fixture in the same report")?;
        ensure!(
            path.models == ["linear_model.RidgeClassifier"]
                && path.case == "difficult"
                && base.case == "difficult"
                && base.tolerance == path.tolerance
                && weights == serde_json::json!(PATH)
                && fixture["weights"].as_array().and_then(|w| w.last()) == Some(&Value::from(0)),
            "different RidgeClassifier intervention"
        );
        let names = base.outputs.as_ref().context("missing masked outputs")?;
        let mut expected = vec![];
        for key in PATH {
            expected.extend(names.iter().map(|label| format!("{key} · {label}")));
        }
        ensure!(
            names.len() == WIDTH && path.outputs.as_ref() == Some(&expected),
            "unexpected weight path layout"
        );
        for (values, original) in [(&path.rust, &base.rust), (&path.reference, &base.reference)] {
            ensure!(
                values.len() == expected.len()
                    && values[WIDTH..2 * WIDTH] == original[..]
                    && values[..WIDTH]
                        .iter()
                        .zip(original)
                        .all(|(a, b)| (a - b).abs() <= path.tolerance),
                "masked or dropped fit disagrees with original"
            );
            for fit in values.as_chunks::<WIDTH>().0 {
                ensure!(fit[..3] == [3., 41., 97.], "wrong class order");
                for (label, scores) in fit[3..7].iter().zip(fit[7..].as_chunks::<3>().0) {
                    let best = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    let column = scores
                        .iter()
                        .position(|v| *v == best)
                        .context("no winner")?;
                    ensure!(*label == fit[column], "prediction and margin disagree");
                }
            }
        }
    }
    Ok(())
}

/// For this six-row fixture the centered normal equations have closed forms.
/// A binary gap of one must never hide a wrong slope, margin or fold assignment.
pub(super) fn verify_crossfit(row: &Measurement) -> Result<()> {
    ensure!(
        row.fixture_sha256 == "82b9cfaf142773f33892fb9f2ce02d31627ea992a8e131123fbb9a78ceff50a6"
            && row.tolerance == 1e-12,
        "unexpected target-encoding experiment"
    );
    let fixture: Value = serde_json::from_str(&row.fixture)?;
    let keys = fixture["alphas"].as_array().context("missing penalties")?;
    let labels = row.outputs.as_ref().context("unnamed responses")?;
    ensure!(labels.len() == 16 + keys.len() * 20, "wrong output width");
    for values in [&row.rust, &row.reference] {
        let mut entries = labels.iter().zip(values);
        let mut read = |name: String| -> Result<f64> {
            let (label, &value) = entries.next().context("missing response")?;
            ensure!(label == &name, "expected {name}");
            Ok(value)
        };
        for (title, expected) in [
            ("Cross-fit training", [0.5, 0.5, 0., 0., 0.5, 0.5]),
            ("Full training", [0., 0., 1., 1., 0., 0.]),
        ] {
            for (i, v) in expected.into_iter().enumerate() {
                ensure!(read(format!("{title} · row {}", i + 1))? == v, "wrong fold");
            }
        }
        let query = [0., 1., 0., 1. / 3.];
        for (i, &v) in query.iter().enumerate() {
            let got = read(format!("Query · row {}", i + 1))?;
            ensure!(got == v || i == 3 && got.to_bits().abs_diff(v.to_bits()) == 1);
        }
        for key in keys {
            let key = key.as_str().context("expected penalty string")?;
            let a: f64 = key.parse()?;
            for (mode, slope, offset) in [
                ("Cross-fit", -4. / (1. + 3. * a), (1. - a) / (1. + 3. * a)),
                ("Full", 8. / (4. + 3. * a), -(4. + a) / (4. + 3. * a)),
            ] {
                let mut field = |label: &str| read(format!("α {key} · {mode} · {label}"));
                ensure!((field("Slope")? - slope).abs() <= row.tolerance);
                ensure!((field("Intercept")? - offset).abs() <= row.tolerance);
                let mut scores = [0.; 4];
                for (i, score) in scores.iter_mut().enumerate() {
                    *score = field(&format!("Margin {}", i + 1))?;
                    let exact = offset + slope * query[i];
                    ensure!((*score - exact).abs() <= row.tolerance, "wrong margin");
                    if (*score > 0.) != (exact > 0.) {
                        ensure!(
                            exact.abs() <= f64::EPSILON && score.abs() <= 4. * f64::EPSILON,
                            "decision changed away from a tie"
                        );
                    }
                }
                for (i, score) in scores.into_iter().enumerate() {
                    let flag = field(&format!("Predict 41 · query {}", i + 1))?;
                    ensure!(
                        flag == f64::from(score > 0.),
                        "decision and margin disagree"
                    );
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn equal_columns_can_still_describe_the_wrong_model() -> Result<()> {
        let mut report: super::super::Report = serde_json::from_str(include_str!(
            "../../../../docs/reliability/runs/operations-69aa35b.json"
        ))?;
        let rows = &mut report.records;
        verify(rows)?;
        let i = rows
            .iter()
            .position(|r| r.fixture.contains("last_row_weights"))
            .unwrap();
        // At w = .000011 query four should now be class 97. A shared
        // column swap leaves the maximum cross-engine difference unchanged.
        let at = 3 * WIDTH;
        rows[i].rust.swap(at + 17, at + 18);
        rows[i].reference.swap(at + 17, at + 18);
        assert_eq!(rows[i].outcome()?, "passed");
        assert!(verify(rows).is_err());
        Ok(())
    }

    #[test]
    fn a_known_difference_must_not_mask_leakage_or_a_tie_policy_change() -> Result<()> {
        let report: super::super::Report = serde_json::from_str(include_str!(
            "../../../../docs/reliability/runs/operations-ab9c0a3.json"
        ))?;
        let mut row = report
            .records
            .into_iter()
            .find(|r| r.models.len() == 2 && r.models[0] == "preprocessing.TargetEncoder")
            .unwrap();
        verify_crossfit(&row)?;
        for label in [
            "Cross-fit training · row 1",
            "α 1 · Cross-fit · Predict 41 · query 1",
        ] {
            let i = row
                .outputs
                .as_ref()
                .unwrap()
                .iter()
                .position(|x| x == label)
                .unwrap();
            let before = row.reference[i];
            row.reference[i] = 1.;
            assert_eq!(row.outcome()?, "known difference");
            assert!(verify_crossfit(&row).is_err());
            row.reference[i] = before;
        }
        Ok(())
    }
}
