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
}
