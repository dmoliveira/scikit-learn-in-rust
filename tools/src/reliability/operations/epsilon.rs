//! Independent small-line solutions for the signed support experiments.
//! The Python recorder checks the duality gap. Here we derive the fitted
//! lines from the tube widths, then evaluate the actual column lookups.
use super::{Measurement, Report};
use anyhow::{Context, Result, ensure};

const STUDY: &str = "f5f2ec356c249b06512407ee8fde691e4dd54a2c";
const MODEL: &str = "svm.SVR";
const GRID: &str = "route reg__sample_weight → score four ε by R² → reload the six-row refit";
const GRAM: &str = "dense precomputed";

// Measurement::outcome checks the archived inputs against these SHA-256s.
const LINE: &str = "11a6e57be4e07e9703d75aac938fdca827e6626bae20568f697600849e2f6f97";
const MOVED: &str = "1859163d2ea36706c834595fae7a953308dfbca65b4af1b03c0af7c63e5b3da9";
const EMPTY: &str = "1c6d7b74cb12115e71a9c6c31652068b48705bb5944ecd49e09ec2c1eeb17177";
const FEATURES: &str = "06d9939f243339acc433998a0fa0182f80035510f3546013ec5fe631ce7282a3";
const KERNEL: &str = "f4deab3c42d391368c4c252fc2ad553580a36bce37250c6005b0374ce7f301ac";

type Outputs = Vec<(String, f64)>;

struct Line {
    support: Vec<(usize, f64)>,
    slope: f64,
    bias: f64,
}

impl Line {
    fn at(&self, x: f64) -> f64 {
        self.slope * x + self.bias
    }

    fn append(&self, out: &mut Outputs, prefix: &str, direct: bool, queries: &[i32]) {
        let mut emit = |name: &str, v| out.push((format!("{prefix} · {name}"), v));
        emit("Supports", self.support.len() as f64);
        emit("Intercept", self.bias);
        if direct {
            for (j, &(id, a)) in self.support.iter().enumerate() {
                emit(&format!("Support {}", j + 1), id as f64);
                emit(&format!("Dual {}", j + 1), a);
            }
        }
        for &x in queries {
            emit(&format!("Prediction at {x}"), self.at(x.into()));
        }
    }
}

fn weighted(eps: f64, zero: usize, compressed: bool, refit: bool) -> Line {
    // At slope s, the row at +1 outweighs the two others together.
    // Its lower tube edge pins b = 2 − s − ε until a constant fits.
    // Profiled loss, excluding s²/2:
    //   (2 − s − ε)₊ / 2 + (2 − s − 2ε)₊ / 2.
    // At these four widths the minimizer is 0, 1/2 or 1. At ε=1
    // only the left cap binds. At 1/4 and 0 the middle cap binds too.
    let (dual, bias) = if eps == 2. {
        (vec![0.; if refit { 5 } else { 3 }], 0.)
    } else if refit {
        // At ε=1/4 the new ±2 rows pin s=1, b=1/4. The dual is not
        // unique. Both recorded solvers saturate the first three caps;
        // given that choice, Σa=0 and Σax=1 fix the last two values.
        (vec![-0.25, -0.5, 1., -1. / 16., -3. / 16.], 0.25)
    } else if eps == 1. {
        (vec![-0.25, 0., 0.25], 0.5)
    } else {
        (vec![-0.25, -0.5, 0.75], 1. - eps)
    };
    let mut columns = vec![-1., 0., 1., -2., 2.];
    columns.insert(zero.min(dual.len()), 2.);
    let support: Vec<_> = dual
        .into_iter()
        .enumerate()
        .filter(|&(_, a)| a != 0.)
        .map(|(i, a)| (i + usize::from(!compressed && i >= zero), a))
        .collect();
    Line {
        slope: support.iter().map(|&(i, a)| columns[i] * a).sum(),
        support,
        bias,
    }
}

fn expected(hash: &str, reference: bool) -> Outputs {
    let mut out = Vec::new();
    if hash == LINE {
        for layout in ["dense", "CSR"] {
            for eps in [0.1, 3.] {
                // Endpoint distance 3, target distance 6. Symmetry
                // keeps the fitted line through the midpoint (1/2, 1).
                let a = (6. - 2. * eps) / 9.;
                let model = Line {
                    support: if a > 0. {
                        vec![(0, -a), (3, a)]
                    } else {
                        vec![]
                    },
                    slope: 3. * a,
                    bias: 1. - 1.5 * a,
                };
                model.append(
                    &mut out,
                    &format!("{layout} · ε {eps}"),
                    true,
                    &[-1, 0, 1, 2],
                );
            }
        }
        return out;
    }
    let compressed = reference && hash != FEATURES;
    for (pos, zero) in [("first", 0), ("fourth", 3), ("last", 5)] {
        if hash == MOVED {
            if pos != "fourth" {
                weighted(0.25, zero, compressed, false).append(&mut out, pos, true, &[-2, 2]);
            }
            continue;
        }
        let mut best = (0., f64::NEG_INFINITY);
        for eps in [2., 1., 0.25, 0.] {
            let fit = weighted(eps, zero, compressed, false);
            let prefix = format!("{pos} · ε {eps}");
            fit.append(&mut out, &prefix, false, &[-2, 2]);
            let score = 1. - ((fit.at(-2.) + 2.).powi(2) + (fit.at(2.) - 2.).powi(2)) / 8.;
            out.push((format!("{prefix} · R²"), score));
            if score > best.1 {
                best = (eps, score);
            }
        }
        out.push((format!("{pos} · Selected ε"), best.0));
        out.push((format!("{pos} · Best score"), best.1));
        weighted(best.0, zero, compressed, true).append(
            &mut out,
            &format!("{pos} · Refit"),
            false,
            &[-2, 2],
        );
    }
    out
}

fn check(row: &Measurement, values: &[f64], reference: bool) -> Result<()> {
    let labels = row.outputs.as_ref().context("missing SVR outputs")?;
    let answers = expected(&row.fixture_sha256, reference);
    ensure!(labels.len() == answers.len() && values.len() == answers.len());
    for ((key, &value), (name, target)) in labels.iter().zip(values).zip(answers) {
        let tol = if name.contains("Support") {
            0.
        } else {
            row.tolerance
        };
        ensure!(
            key == &name && (value - target).abs() <= tol,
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
            LINE,
            "ordinary",
            "dense and CSR",
            "widen the tube → reload → support IDs, signed coefficients and predictions",
        ),
        (
            MOVED,
            "difficult",
            GRAM,
            "move a zero-weight row → reload → signed kernel columns and predictions",
        ),
        (
            EMPTY,
            "invalid",
            GRAM,
            "predict → reject a missing kernel column after reloading an empty tube (ValueError)",
        ),
        (FEATURES, "pipeline", "CSR linear", GRID),
        (KERNEL, "pipeline", GRAM, GRID),
    ] {
        let row = report
            .records
            .iter()
            .find(|r| r.fixture_sha256 == hash)
            .with_context(|| format!("missing SVR {case} on {layout}"))?;
        if case == "pipeline" {
            ensure!(row.models == ["model_selection.GridSearchCV", "pipeline.Pipeline", MODEL]);
        } else {
            ensure!(row.models == [MODEL]);
        }
        ensure!(row.case == case && row.representation == layout && row.operation == operation);
        let outcome = if matches!(hash, MOVED | KERNEL) {
            "known difference"
        } else {
            "passed"
        };
        ensure!(row.tolerance == if hash == LINE { 1e-14 } else { 0. });
        ensure!(row.outcome()? == outcome);
        if hash == EMPTY {
            row.verify_format(3)?;
            let err = row.rejection.as_ref().context("missing SVR width error")?;
            for message in [err.rust.as_deref().unwrap_or_default(), &err.reference] {
                ensure!(message.contains("3 features, but SVR is expecting 4 features"));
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
            "../../../../docs/reliability/runs/operations-f5f2ec3.json"
        ))
        .unwrap()
    }

    #[test]
    fn a_matching_score_does_not_certify_the_refit() -> Result<()> {
        for (hash, field, wrong) in [
            (LINE, "dense · ε 0.1 · Dual 1", 0.),
            (LINE, "CSR · ε 3 · Intercept", 0.),
            (MOVED, "last · Support 3", 3.),
            (FEATURES, "first · ε 0.25 · R²", 0.75),
            (KERNEL, "first · Selected ε", 2.),
            (KERNEL, "fourth · Refit · Prediction at 2", 2.25),
            (KERNEL, "last · Refit · Supports", 0.),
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
    fn require_the_empty_expansion_error_and_both_layouts() -> Result<()> {
        let mut report = archive();
        assert_eq!(report.revision, STUDY);
        verify(&report)?;
        let bad = report
            .records
            .iter_mut()
            .find(|r| r.fixture_sha256 == EMPTY)
            .unwrap();
        bad.rejection.as_mut().unwrap().reference = "ValueError: unrelated failure".to_string();
        bad.verify_format(3)?;
        assert!(verify(&report).is_err());
        for hash in [FEATURES, KERNEL] {
            let mut report = archive();
            report.records.retain(|r| r.fixture_sha256 != hash);
            assert!(verify(&report).is_err());
        }
        Ok(())
    }
}
