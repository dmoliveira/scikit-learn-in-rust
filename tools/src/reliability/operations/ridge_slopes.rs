//! A changed label can hide a smaller score or penalty gap. Check each
//! training-only line, the accuracy it explains, and the separate refit.
use super::{Measurement, Report};
use anyhow::{Context, Result, ensure};

const BEFORE: &str = "fc56490e75005066e199e13e0a3a52142ad15312";
const AFTER: &str = "f128103954fcf58061c718e7f035d56b39796881";
const MODEL: &str = "linear_model.RidgeClassifierCV";
const FIT: &str = "score two penalties → reload → selected α, slopes and refit labels";
const REJECT: &str = "fit → reject a missing reading before consuming the split (ValueError)";

// Include the exact split, candidate order and layouts in the input identity.
// Measurement::outcome recomputes each hash from the original JSON.
const CONTROL: &str = "7e49cb1d18241a14e96a75ade5b510e8ac13a0bf8a79198876a1af1f764cf273";
const TIED: &str = "61e1f0abe1765fd8a69c7d5c4d94e9654ad885c988626090df9e0c4e878a5b1b";
const INVALID: &str = "66f197484667b8b5b7db5ef0ed2fa36bc9d774d556f1263bbcd2ecff035dc068";

#[derive(PartialEq)]
enum Solver {
    Original,
    Fixed,
    Reference,
}

fn check(row: &Measurement, values: &[f64], solver: Solver) -> Result<()> {
    let keys = row.outputs.as_ref().context("missing Ridge outputs")?;
    ensure!(keys.len() == values.len());
    let mut outputs = keys.iter().zip(values);
    let mut read = |name: String| -> Result<f64> {
        let (key, &value) = outputs.next().context("missing Ridge response")?;
        ensure!(key == &name, "expected {name}");
        Ok(value)
    };
    // The fifth row is (+2, class 3). Giving it one extra vote changes
    // the three numerators by (+2, -2, -2) and the energy by 4.
    let extra = i32::from(row.fixture_sha256 == CONTROL);
    for layout in ["dense", "CSR"] {
        let mut best = (0, -1.);
        for candidate in [Some(1), Some(2), None] {
            let (stage, alpha, more) = if let Some(a) = candidate {
                (format!("α {a}"), a, 0)
            } else {
                ensure!(read(format!("{layout} · Selected α"))? == f64::from(best.0));
                ensure!(read(format!("{layout} · Best score"))? == best.1);
                // Refitting adds (+1, class 3) and (-1, class 97).
                ("Refit".to_owned(), best.0, 2)
            };
            let mut field = |s: &str| read(format!("{layout} · {stage} · {s}"));
            let divisor = 7 + 4 * extra + alpha + more;
            let numerators = [1 + 2 * extra + more, 1 - 2 * extra, -3 - 2 * extra - more];
            let mut slopes = [0.; 3];
            for (j, class) in [3, 41, 97].into_iter().enumerate() {
                let exact = f64::from(numerators[j]) / f64::from(divisor);
                slopes[j] = field(&format!("Slope {class}"))?;
                let tolerance = if solver == Solver::Fixed {
                    0.
                } else {
                    row.tolerance
                };
                ensure!((slopes[j] - exact).abs() <= tolerance, "wrong slope");
            }
            // Pin the older misclassification, including which slope
            // came out larger. A printed 0.125 for both is insufficient.
            let lost = solver == Solver::Original
                && candidate.is_some()
                && extra == 0
                && (layout == "dense" || alpha == 1);
            ensure!((slopes[1] > slopes[0]) == lost);
            if numerators[0] == numerators[1] && !lost {
                ensure!(slopes[0] == slopes[1], "equal slopes split");
            }
            ensure!(field("Label at 1")? == if lost { 41. } else { 3. });
            ensure!(field("Label at -1")? == 97.);
            if candidate.is_some() {
                let accuracy = if lost { 0.5 } else { 1. };
                ensure!(field("Accuracy")? == accuracy);
                if accuracy > best.1 {
                    best = (alpha, accuracy);
                }
            }
        }
    }
    ensure!(outputs.next().is_none(), "extra Ridge responses");
    Ok(())
}

pub(super) fn verify(report: &Report) -> Result<()> {
    if !matches!(report.revision.as_str(), BEFORE | AFTER)
        && !report.records.iter().any(|r| r.operation == FIT)
    {
        return Ok(());
    }
    ensure!(report.format == Some(3) && report.reference_version == "1.10.0");
    for (hash, case) in [
        (CONTROL, "ordinary"),
        (TIED, "difficult"),
        (INVALID, "invalid"),
    ] {
        let row = report
            .records
            .iter()
            .find(|row| row.models == [MODEL] && row.case == case && row.fixture_sha256 == hash)
            .with_context(|| format!("missing {case} RidgeClassifierCV fixture"))?;
        let old = report.revision == BEFORE;
        let outcome = if old && hash == TIED {
            "known difference"
        } else {
            "passed"
        };
        ensure!(row.outcome()? == outcome);
        if hash == INVALID {
            ensure!(row.operation == REJECT && row.representation == "dense");
        } else {
            ensure!(
                row.operation == FIT
                    && row.representation == "dense and CSR"
                    && row.tolerance == 1e-14
            );
            let solver = if old { Solver::Original } else { Solver::Fixed };
            check(row, &row.rust, solver)?;
            check(row, &row.reference, Solver::Reference)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const FIRST: &str = include_str!("../../../../docs/reliability/runs/operations-fc56490.json");
    const SECOND: &str = include_str!("../../../../docs/reliability/runs/operations-f128103.json");

    #[test]
    fn a_label_gap_of_38_cannot_mask_a_wrong_fold_or_refit() -> Result<()> {
        for (name, value) in [
            ("dense · α 1 · Slope 3", 0.125), // would tie, not lose
            ("dense · α 2 · Accuracy", 1.),
            ("CSR · Selected α", 1.),
            ("CSR · Refit · Slope 3", 0.3),
            ("CSR · Refit · Label at -1", 41.),
        ] {
            let mut report: Report = serde_json::from_str(FIRST)?;
            let row = report
                .records
                .iter_mut()
                .find(|r| r.fixture_sha256 == TIED)
                .unwrap();
            let index = row
                .outputs
                .as_ref()
                .unwrap()
                .iter()
                .position(|key| key == name)
                .unwrap();
            row.rust[index] = value;
            row.reference[index] = value;
            assert_eq!(row.outcome()?, "known difference");
            assert!(verify(&report).is_err(), "{name}");
        }
        Ok(())
    }

    #[test]
    fn a_rounding_exception_belongs_only_to_its_measured_revision() -> Result<()> {
        let mut first: Report = serde_json::from_str(FIRST)?;
        let mut second: Report = serde_json::from_str(SECOND)?;
        assert_eq!(first.revision, BEFORE);
        assert_eq!(second.revision, AFTER);
        verify(&first)?;
        verify(&second)?;
        std::mem::swap(&mut first.revision, &mut second.revision);
        assert!(verify(&first).is_err());
        assert!(verify(&second).is_err());
        Ok(())
    }

    #[test]
    fn replay_uses_the_same_inputs_and_reference_across_the_fix() -> Result<()> {
        let a: serde_json::Value = serde_json::from_str(FIRST)?;
        let b: serde_json::Value = serde_json::from_str(SECOND)?;
        let records = a["records"].as_array().unwrap();
        assert_eq!(records.len(), 82);
        assert_eq!(records.len(), b["records"].as_array().unwrap().len());
        for (i, original) in records.iter().enumerate() {
            let corrected = &b["records"][i];
            if matches!(original["fixture_sha256"].as_str(), Some(CONTROL | TIED)) {
                for key in ["fixture", "outputs", "reference"] {
                    assert_eq!(original[key], corrected[key]);
                }
            } else {
                assert_eq!(original, corrected);
            }
        }
        Ok(())
    }
}
