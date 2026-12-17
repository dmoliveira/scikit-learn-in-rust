//! Distinguish the training optimum from the columns read at prediction.
//! A correct offset alone cannot certify a precomputed kernel expansion.
use super::{Measurement, Report};
use anyhow::{Context, Result, ensure};

const STUDY: &str = "6da7e9b02f65414248f2321ae12752e364d7f34b";
const MODEL: &str = "svm.OneClassSVM";
const PIPELINE: &str = "pipeline.Pipeline";
const GRID: &str =
    "route detector__sample_weight → score three ν in the same sklearn grid → reload the refit";
const GRAM: &str = "dense precomputed";

// These pin the row permutations, zero weight, held-out IDs, labels, grid
// order and scorer. Measurement::outcome hashes the actual fixture bytes.
const CAPPED: &str = "71c0e25837a9b8644a1260ac4f6d849c009b52e1475e5e02501799afaf9507e2";
const MOVED: &str = "1e600774c6d10d515c20a534c1a07a24880eaf05999912cb548be34b51c2e8d1";
const INVALID: &str = "036e0e902caafc0988d6b13f843231a63f80fe669911f4512c75770a18ce93b8";
const FEATURES: &str = "39f514f3ba8d1c4cac26713193936042e7a9bfe12e8fa806da5945fd11a45ad6";
const KERNEL: &str = "1070f9623879bac74d2c30ef17e0e69954eac09ea6f67f484f1bdbd0b92838c3";

type Outputs = Vec<(String, f64)>;

struct Line {
    support: Vec<(usize, f64)>,
    offset: f64,
    slope: f64,
}

// Each row is (reading, cap). On this nonnegative line, reducing the
// slope reduces the objective. Row i receives the overlap of its interval
// in the weighted empirical CDF with [0, ν]. All numbers are small dyadics.
fn fit(rows: &[(i32, f64)], nu: f64, compressed: bool) -> Line {
    let mass = nu * rows.iter().map(|r| r.1).sum::<f64>();
    let mut support = Vec::new();
    let (mut lower, mut upper) = (i32::MIN, i32::MAX);
    let (mut slope, mut lookup) = (0., 0.);
    for (i, &(x, cap)) in rows.iter().enumerate() {
        let before = rows
            .iter()
            .enumerate()
            .filter(|&(j, r)| (r.0, j) < (x, i))
            .map(|(_, r)| r.1)
            .sum::<f64>();
        let a = (mass - before).clamp(0., cap);
        if a < cap {
            upper = upper.min(x);
        }
        if a > 0. {
            lower = lower.max(x);
            let id = if compressed {
                rows[..i].iter().filter(|r| r.1 > 0.).count()
            } else {
                i
            };
            support.push((id, a));
            slope += a * f64::from(x);
            lookup += a * f64::from(rows[id].0);
        }
    }
    // Free supports pin both bounds. Capped supports can leave a gap.
    Line {
        support,
        offset: slope * f64::from(lower + upper) / 2.,
        slope: lookup,
    }
}

impl Line {
    fn append(&self, out: &mut Outputs, prefix: &str, queries: &[f64], direct: bool) {
        let mut emit = |key: &str, value| out.push((format!("{prefix} · {key}"), value));
        if direct {
            for (j, &(id, dual)) in self.support.iter().enumerate() {
                emit(&format!("Support {}", j + 1), id as f64);
                emit(&format!("Dual {}", j + 1), dual);
            }
        }
        emit("Offset", self.offset);
        for &x in queries {
            let score = self.slope * x;
            if direct {
                emit(&format!("Score at {x}"), score);
            }
            emit(&format!("Decision at {x}"), score - self.offset);
            emit(
                &format!("Label at {x}"),
                if score > self.offset { 1. } else { -1. },
            );
        }
    }
}

fn expected(hash: &str, reference: bool) -> Outputs {
    let mut out = Vec::new();
    if hash == CAPPED {
        let model = fit(&[(3, 1.), (1, 1.), (2, 1.), (0, 1.)], 0.5, false);
        for layout in ["dense", "CSR"] {
            model.append(&mut out, layout, &[1., 1.5, 2.], true);
        }
        return out;
    }
    let compressed = reference && hash != FEATURES;
    for position in ["first", "last"] {
        let mut rows = [(0, 0.), (4, 1.), (1, 0.5), (2, 1.5), (2, 1.), (3, 2.)];
        let mut train = rows[..4].to_vec();
        if position == "last" {
            train.rotate_left(1);
            rows.rotate_left(1);
        }
        if hash == MOVED {
            fit(&train, 0.5, compressed).append(&mut out, position, &[2., 3.], true);
            continue;
        }
        let mut best = (0., -1.);
        for nu in [0.75, 0.5, 0.125] {
            let model = fit(&train, nu, compressed);
            let prefix = format!("{position} · ν {nu}");
            model.append(&mut out, &prefix, &[2., 3.], false);
            // The step receives weights. Accuracy counts each held-out
            // label once: −1 at 2, +1 at 3. Keep the first maximizing ν.
            let score = (f64::from(2. * model.slope <= model.offset)
                + f64::from(3. * model.slope > model.offset))
                / 2.;
            out.push((format!("{prefix} · Accuracy"), score));
            if score > best.1 {
                best = (nu, score);
            }
        }
        out.push((format!("{position} · Selected ν"), best.0));
        out.push((format!("{position} · Best score"), best.1));
        fit(&rows, best.0, compressed).append(
            &mut out,
            &format!("{position} · Refit"),
            &[2., 3.],
            false,
        );
    }
    out
}

fn check(row: &Measurement, values: &[f64], reference: bool) -> Result<()> {
    let labels = row.outputs.as_ref().context("missing one-class outputs")?;
    let expected = expected(&row.fixture_sha256, reference);
    ensure!(labels.len() == expected.len() && values.len() == expected.len());
    for ((key, &value), (name, target)) in labels.iter().zip(values).zip(expected) {
        ensure!(
            key == &name && value == target,
            "expected {name} = {target}"
        );
    }
    Ok(())
}

pub(super) fn verify(report: &Report) -> Result<()> {
    if report.revision != STUDY && !report.records.iter().any(|r| r.operation == GRID) {
        return Ok(());
    }
    ensure!(report.format == Some(3) && report.reference_version == "1.10.0");
    for (hash, case, layout, operation) in [
        (
            CAPPED,
            "ordinary",
            "dense and CSR",
            "fit capped supports → reload → offset, scores and boundary labels",
        ),
        (
            MOVED,
            "difficult",
            GRAM,
            "move a zero-weight row → precomputed fit → reload → support indices, scores and labels",
        ),
        (
            INVALID,
            "invalid",
            GRAM,
            "predict → reject a missing zero-weight kernel column after reload (ValueError)",
        ),
        (FEATURES, "pipeline", "CSR linear", GRID),
        (KERNEL, "pipeline", GRAM, GRID),
    ] {
        let row = report
            .records
            .iter()
            .find(|r| r.fixture_sha256 == hash)
            .with_context(|| format!("missing one-class {case} on {layout}"))?;
        if case == "pipeline" {
            ensure!(row.models == [PIPELINE, MODEL]);
        } else {
            ensure!(row.models == [MODEL]);
        }
        ensure!(row.case == case && row.representation == layout && row.operation == operation);
        let outcome = if matches!(hash, MOVED | KERNEL) {
            "known difference"
        } else {
            "passed"
        };
        ensure!(row.tolerance == 0. && row.outcome()? == outcome);
        if hash == INVALID {
            row.verify_format(3)?;
            let rejection = row.rejection.as_ref().context("missing prediction error")?;
            for message in [
                rejection.rust.as_deref().unwrap_or_default(),
                &rejection.reference,
            ] {
                ensure!(message.contains("3 features, but OneClassSVM is expecting 4 features"));
            }
        } else {
            check(row, &row.rust, false)?;
            check(row, &row.reference, true)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn archive() -> Report {
        serde_json::from_str(include_str!(
            "../../../../docs/reliability/runs/operations-6da7e9b.json"
        ))
        .unwrap()
    }

    #[test]
    fn agreement_and_the_largest_gap_can_hide_a_wrong_column_or_boundary() -> Result<()> {
        for (hash, field, wrong) in [
            (CAPPED, "CSR · Label at 1.5", 1.),
            (MOVED, "first · Support 1", 1.),
            (MOVED, "last · Decision at 3", 4.),
            (FEATURES, "first · ν 0.5 · Accuracy", 0.5),
            (KERNEL, "first · ν 0.5 · Label at 2", -1.),
            (KERNEL, "first · Selected ν", 0.5),
            (KERNEL, "first · Refit · Label at 3", 1.),
        ] {
            let mut report = archive();
            let row = report
                .records
                .iter_mut()
                .find(|r| r.fixture_sha256 == hash)
                .unwrap();
            let i = row
                .outputs
                .as_ref()
                .unwrap()
                .iter()
                .position(|s| s == field)
                .unwrap();
            let outcome = row.outcome()?;
            row.rust[i] = wrong;
            row.reference[i] = wrong;
            assert_eq!(row.outcome()?, outcome);
            assert!(verify(&report).is_err(), "{field}");
        }
        Ok(())
    }

    #[test]
    fn both_grids_and_the_reloaded_width_check_are_required() -> Result<()> {
        let mut report = archive();
        assert_eq!(report.revision, STUDY);
        verify(&report)?;
        let invalid = report
            .records
            .iter_mut()
            .find(|r| r.fixture_sha256 == INVALID)
            .unwrap();
        invalid.rejection.as_mut().unwrap().rust = Some("ValueError: not fitted".to_owned());
        invalid.verify_format(3)?;
        assert!(verify(&report).is_err());

        for hash in [FEATURES, KERNEL] {
            let mut report = archive();
            report.records.retain(|r| r.fixture_sha256 != hash);
            assert!(verify(&report).is_err());
        }
        let mut report = archive();
        report
            .records
            .retain(|r| !r.models.iter().any(|s| s == MODEL));
        assert!(verify(&report).is_err());
        Ok(())
    }
}
