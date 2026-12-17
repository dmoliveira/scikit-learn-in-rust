//! Three queries differ only in the final CSR coordinate. Check the pipeline
//! against its direct projections and the exact ridge solutions before indexing.
use super::{Measurement, digest};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};

const PIPELINE: [&str; 3] = [
    "impute.SimpleImputer",
    "preprocessing.StandardScaler",
    "linear_model.RidgeClassifier",
];
const FIXTURE: &str = "15b540154df454a97183f16008db8e8485c672bce306f9868f4322a427330b84";
const OPERATION: &str = "median with or without flags → scale → reload → ridge margins and labels";

fn compare(row: &Measurement, expected: &[(String, f64)]) -> Result<()> {
    let names = row.outputs.as_ref().context("unnamed sparse outputs")?;
    ensure!(
        names.iter().eq(expected.iter().map(|(name, _)| name)),
        "unexpected sparse layout"
    );
    for values in [&row.rust, &row.reference] {
        ensure!(values.len() == expected.len());
        for ((name, want), got) in expected.iter().zip(values) {
            let tol = if name.ends_with(" · Margin") {
                row.tolerance
            } else {
                0.
            };
            ensure!(
                (got - want).abs() <= tol,
                "wrong {name}: expected {want}, got {got}"
            );
        }
    }
    Ok(())
}

fn projection(row: &Measurement, fill: bool) -> Result<()> {
    ensure!(row.case == "difficult" && row.representation == "CSR → CSC" && row.tolerance == 0.);
    let mut expected = vec![];
    // Columns x0 and x1 are stored in every query. x2 is dropped but
    // retains its flag. Both the explicit and the filled zero in x3 stay
    // stored; only the third query sets the final flag.
    let columns: [&[i32]; 6] = [&[0, 1, 2], &[0, 1, 2], &[1, 2], &[], &[], &[2]];
    let columns = if fill { &columns[..] } else { &columns[3..] };
    if fill {
        for (col, value) in [(0, 0.5), (1, 0.5), (3, 0.)] {
            expected.push((format!("Fill · x{col}"), value));
        }
    }
    for i in 1..=3 {
        expected.push((format!("Flag {i} · original column"), f64::from(i)));
    }
    let mut offset = 0;
    expected.push(("CSC offset 0".into(), 0.));
    for (i, column) in columns.iter().enumerate() {
        offset += column.len();
        expected.push((format!("CSC offset {}", i + 1), offset as f64));
    }
    for (i, &r) in columns.iter().copied().flatten().enumerate() {
        expected.push((format!("Stored row · entry {}", i + 1), f64::from(r)));
    }
    for i in 1..=3 {
        if fill {
            for (col, value) in [(0, 1.), (1, -3.), (3, 0.)] {
                expected.push((format!("Query {i} · x{col}"), value));
            }
        }
        for j in 1..=3 {
            expected.push((
                format!("Query {i} · missingindicator_x{j}"),
                f64::from(i == 3 && j == 3),
            ));
        }
    }
    compare(row, &expected)
}

pub(super) fn verify(records: &[Measurement]) -> Result<()> {
    for row in records
        .iter()
        .filter(|r| r.operation == OPERATION || r.fixture_sha256 == FIXTURE || r.models == PIPELINE)
    {
        let f: Value = serde_json::from_str(&row.fixture)?;
        if row.operation != OPERATION && row.fixture_sha256 != FIXTURE && f.get("flags").is_none() {
            continue;
        }
        ensure!(
            row.models == PIPELINE
                && row.operation == OPERATION
                && row.fixture_sha256 == FIXTURE
                && row.case == "pipeline"
                && row.representation == "CSR → CSC → CSR"
                && row.tolerance == 1e-12,
            "unexpected sparse ridge intervention"
        );
        let mut direct = json!({"csr": true, "x": f["x"], "query": f["query"],
                                "stored_query_zeros": f["stored_query_zeros"]});
        for name in ["impute.MissingIndicator", "impute.SimpleImputer"] {
            let fill = name == "impute.SimpleImputer";
            if fill {
                direct["options"] = json!({"strategy": "median", "add_indicator": true});
            }
            let key = digest(serde_json::to_vec(&direct)?);
            let record = records
                .iter()
                .find(|r| r.models == [name] && r.fixture_sha256 == key)
                .with_context(|| format!("missing matching {name} projection"))?;
            projection(record, fill)?;
        }

        // Exact unscaled normal equations, with variance on the penalty
        // diagonal. See benchmarks/sparse_readings.py for the rational solve.
        let plain = -197_689_928. / 3_998_069_879.;
        let zero = 16_099_191_216. / 1_902_138_216_307.;
        let missing = -253_307_620_624. / 1_902_138_216_307.;
        let mut expected = vec![];
        for (flags, scores) in [("off", [plain; 3]), ("on", [zero, zero, missing])] {
            for (i, score) in scores.into_iter().enumerate() {
                let prefix = format!("Flags {flags} · query {}", i + 1);
                let mut add = |key, value| expected.push((format!("{prefix} · {key}"), value));
                add("Input slots", if i == 0 { 2. } else { 3. });
                add("Filled x3", 0.);
                if flags == "on" {
                    add("Flag x3", f64::from(i == 2));
                }
                add("Margin", score);
                add("Label", if score > 0. { 99. } else { 7. });
            }
        }
        compare(row, &expected)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn equal_engines_can_share_a_wrong_projection_or_label() -> Result<()> {
        let mut report: super::super::Report = serde_json::from_str(include_str!(
            "../../../../docs/reliability/runs/operations-a818efc.json"
        ))?;
        let rows = &mut report.records;
        verify(rows)?;
        for (model, label) in [
            ("impute.MissingIndicator", "Query 3 · missingindicator_x3"),
            ("impute.SimpleImputer", "CSC offset 3"),
            ("linear_model.RidgeClassifier", "Flags on · query 3 · Label"),
        ] {
            let index = rows
                .iter()
                .position(|r| {
                    r.models.last().unwrap() == model
                        && r.fixture.contains("stored_query_zeros")
                        && r.case != "invalid"
                })
                .unwrap();
            let row = &mut rows[index];
            let at = row
                .outputs
                .as_ref()
                .unwrap()
                .iter()
                .position(|s| s == label)
                .unwrap();
            let before = row.rust[at];
            let wrong = if label.ends_with("Label") {
                99.
            } else {
                before - 1.
            };
            row.rust[at] = wrong;
            row.reference[at] = wrong;
            assert_eq!(row.outcome()?, "passed");
            assert!(verify(rows).is_err());
            rows[index].rust[at] = before;
            rows[index].reference[at] = before;
        }
        verify(rows)?;
        let path = rows.iter().position(|r| r.models == PIPELINE).unwrap();
        let source = rows[path].fixture.clone();
        for key in ["stored_query_zeros", "flags"] {
            let mut altered: Value = serde_json::from_str(&source)?;
            altered.as_object_mut().unwrap().remove(key).unwrap();
            rows[path].fixture = serde_json::to_string(&altered)?;
            rows[path].fixture_sha256 = digest(&rows[path].fixture);
            assert_eq!(rows[path].outcome()?, "passed");
            assert!(verify(rows).is_err());
        }
        rows[path].fixture = source;
        rows[path].fixture_sha256 = FIXTURE.into();
        rows.retain(|r| r.models != ["impute.MissingIndicator"]);
        assert!(verify(rows).is_err());
        Ok(())
    }
}
