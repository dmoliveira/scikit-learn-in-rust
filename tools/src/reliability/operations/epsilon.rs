//! Independent small-line solutions for the signed support experiments.
//! The Python recorder checks the duality gap. Here we derive the fitted
//! lines from the tube widths or side masses, then evaluate the actual
//! column lookups. All learned-width cases use exact binary fractions.
use super::{Measurement, Report};
use anyhow::{Context, Result, ensure};

const STUDY: &str = "f5f2ec356c249b06512407ee8fde691e4dd54a2c";
const MODEL: &str = "svm.SVR";
const GRID: &str = "route reg__sample_weight → score four ε by R² → reload the six-row refit";
const NU_STUDY: &str = "e9d996c79b9410a6b3423e4ffbb78a7423101041";
const NU_MODEL: &str = "svm.NuSVR";
const NU_GRID: &str = "route reg__sample_weight → score five ν by R² → reload the six-row refit";
const GRAM: &str = "dense precomputed";

// Measurement::outcome checks the archived inputs against these SHA-256s.
const LINE: &str = "11a6e57be4e07e9703d75aac938fdca827e6626bae20568f697600849e2f6f97";
const MOVED: &str = "1859163d2ea36706c834595fae7a953308dfbca65b4af1b03c0af7c63e5b3da9";
const EMPTY: &str = "1c6d7b74cb12115e71a9c6c31652068b48705bb5944ecd49e09ec2c1eeb17177";
const FEATURES: &str = "06d9939f243339acc433998a0fa0182f80035510f3546013ec5fe631ce7282a3";
const KERNEL: &str = "f4deab3c42d391368c4c252fc2ad553580a36bce37250c6005b0374ce7f301ac";
const NU_LINE: &str = "7ff3f97088800b993d77074a4f7da86ffc79e43934b37b0354663b6bf2f841bc";
const NU_MOVED: &str = "fda06b7b93724553efddbfb12ce41cbc4b8f5b323b017646bdb47fccf7733d10";
const NU_ZERO: &str = "8cb710fe1a7eccfbe742236d36ded90aad9e660fee8be6f6e5f8d37f15a682ef";
const NU_FEATURES: &str = "f76156e7d3b1e1a1ff66cfa5c8792f33e12902a5222bf1032d1f7a6e57bd06a4";
const NU_KERNEL: &str = "5837068a953dde2f624f41e52d6d5ff764582196aaa7877736250dbebd56b35a";

type Outputs = Vec<(String, f64)>;

struct Line {
    support: Vec<(usize, f64)>,
    slope: f64,
    bias: f64,
    learned: Option<Learned>,
}

struct Learned {
    width: f64,
    mass: f64,
}

impl Line {
    fn at(&self, x: f64) -> f64 {
        self.slope * x + self.bias
    }

    fn append(&self, out: &mut Outputs, prefix: &str, direct: bool, queries: &[i32]) {
        let mut emit = |name: &str, v| out.push((format!("{prefix} · {name}"), v));
        emit("Supports", self.support.len() as f64);
        emit("Intercept", self.bias);
        if let Some(tube) = &self.learned {
            let signed = self.support.iter().map(|(_, a)| a.abs()).sum::<f64>();
            emit("Half-width", tube.width);
            emit("Mass per side", tube.mass);
            emit("Cancelled per side", tube.mass - signed / 2.);
        }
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
    expansion(dual, bias, zero, compressed, None)
}

fn learned(nu: f64, zero: usize, compressed: bool, refit: bool) -> Line {
    let mass = nu * if refit { 19. / 8. } else { 7. / 8. };
    let (dual, bias, width) = if refit {
        // With either winning ν, slope 1 and zero bias and width fit
        // the new ±2 rows exactly. The ±1 caps bind. Both runs put zero
        // signed weight at 0; Σa=0 and Σax=1 then fix the last two terms.
        (vec![-0.25, 0., 1., -5. / 16., -7. / 16.], 0., 0.)
    } else {
        // For slope s ≤ 1, the residuals (s−2, 0, 2−s) stay ordered.
        // Put the upper mass at +1. Fill the lower tail from −1, then
        // 0, then +1. At ν=1 both tails reach +1 and the edges meet.
        let left = mass.min(0.25);
        let middle = (mass - left).min(0.5);
        let slope = 2. * left + middle;
        let hi = 2. - slope;
        let lo = if mass < 0.25 {
            -hi
        } else if mass < 0.75 {
            0.
        } else {
            hi
        };
        (
            vec![-left, -middle, left + middle],
            (hi + lo) / 2.,
            (hi - lo) / 2.,
        )
    };
    expansion(dual, bias, zero, compressed, Some(Learned { width, mass }))
}

fn expansion(
    dual: Vec<f64>,
    bias: f64,
    zero: usize,
    compressed: bool,
    learned: Option<Learned>,
) -> Line {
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
        learned,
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
                    learned: None,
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
    if hash == NU_LINE {
        for layout in ["dense", "CSR"] {
            for nu in [0.5, 1.] {
                learned(nu, 3, false, false).append(
                    &mut out,
                    &format!("{layout} · ν {nu}"),
                    true,
                    &[-2, 2],
                );
            }
        }
        return out;
    }
    let compressed = reference && !matches!(hash, FEATURES | NU_FEATURES);
    let nu = matches!(hash, NU_MOVED | NU_KERNEL | NU_FEATURES);
    let (symbol, candidates): (_, &[f64]) = if nu {
        ("ν", &[0.125, 0.25, 0.5, 0.75, 1.])
    } else {
        ("ε", &[2., 1., 0.25, 0.])
    };
    let solve = if nu { learned } else { weighted };
    for (pos, zero) in [("first", 0), ("fourth", 3), ("last", 5)] {
        if matches!(hash, MOVED | NU_MOVED) {
            if pos != "fourth" {
                solve(if nu { 0.5 } else { 0.25 }, zero, compressed, false).append(
                    &mut out,
                    pos,
                    true,
                    &[-2, 2],
                );
            }
            continue;
        }
        let mut best = (0., f64::NEG_INFINITY);
        for &value in candidates {
            let fit = solve(value, zero, compressed, false);
            let prefix = format!("{pos} · {symbol} {value}");
            fit.append(&mut out, &prefix, false, &[-2, 2]);
            let score = 1. - ((fit.at(-2.) + 2.).powi(2) + (fit.at(2.) - 2.).powi(2)) / 8.;
            out.push((format!("{prefix} · R²"), score));
            if score > best.1 {
                best = (value, score);
            }
        }
        out.push((format!("{pos} · Selected {symbol}"), best.0));
        out.push((format!("{pos} · Best score"), best.1));
        solve(best.0, zero, compressed, true).append(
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
    let recorded = |study: &str, grid: &str| {
        report.revision == study || report.records.iter().any(|r| r.operation == grid)
    };
    let fixed = recorded(STUDY, GRID);
    let learned = recorded(NU_STUDY, NU_GRID);
    if !fixed && !learned {
        return Ok(());
    }
    ensure!(report.format == Some(3) && report.reference_version == "1.10.0");
    let fixed_cases = [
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
    ];
    let learned_cases = [
        (
            NU_LINE,
            "ordinary",
            "dense and CSR",
            "raise ν → reload → learned half-width, cancelled mass and signed supports",
        ),
        (
            NU_MOVED,
            "difficult",
            GRAM,
            "move a zero-weight row → reload → learned tube and signed kernel columns",
        ),
        (
            NU_ZERO,
            "invalid",
            "dense",
            "fit → reject zero total weight for both sides of the tube (ValueError)",
        ),
        (NU_FEATURES, "pipeline", "CSR linear", NU_GRID),
        (NU_KERNEL, "pipeline", GRAM, NU_GRID),
    ];
    for (required, model, cases) in [
        (fixed, MODEL, fixed_cases),
        (learned, NU_MODEL, learned_cases),
    ] {
        if !required {
            continue;
        }
        for (hash, case, layout, operation) in cases {
            let row = report
                .records
                .iter()
                .find(|r| r.fixture_sha256 == hash)
                .with_context(|| format!("missing {model} {case} on {layout}"))?;
            if case == "pipeline" {
                ensure!(row.models == ["model_selection.GridSearchCV", "pipeline.Pipeline", model]);
            } else {
                ensure!(row.models == [model]);
            }
            ensure!(row.case == case && row.representation == layout && row.operation == operation);
            let outcome = if matches!(hash, MOVED | KERNEL | NU_MOVED | NU_KERNEL) {
                "known difference"
            } else {
                "passed"
            };
            ensure!(row.tolerance == if hash == LINE { 1e-14 } else { 0. });
            ensure!(row.outcome()? == outcome);
            if hash == NU_ZERO {
                row.verify_format(3)?;
                let err = row
                    .rejection
                    .as_ref()
                    .context("missing NuSVR weight error")?;
                ensure!(
                    err.rust
                        .as_deref()
                        .is_some_and(|msg| msg.contains("all weights are zero"))
                );
                ensure!(
                    err.reference
                        .contains("all samples have zero or negative weights")
                );
            } else if hash == EMPTY {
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

    fn nu_archive() -> Report {
        serde_json::from_str(include_str!(
            "../../../../docs/reliability/runs/operations-e9d996c.json"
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
            (NU_LINE, "CSR · ν 0.5 · Half-width", 0.),
            (NU_LINE, "dense · ν 1 · Cancelled per side", 0.),
            (NU_MOVED, "last · Support 1", 1.),
            (NU_MOVED, "first · Dual 2", -0.25),
            (NU_FEATURES, "first · ν 0.75 · R²", 0.75),
            (NU_KERNEL, "first · Selected ν", 0.75),
            (NU_KERNEL, "fourth · Refit · Prediction at 2", 2.),
            (NU_KERNEL, "last · Refit · Mass per side", 7. / 8.),
        ] {
            let mut report = nu_archive();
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
    fn require_positive_mass_and_both_learned_tube_layouts() -> Result<()> {
        let mut report = nu_archive();
        assert_eq!(report.revision, NU_STUDY);
        verify(&report)?;
        let bad = report
            .records
            .iter_mut()
            .find(|r| r.fixture_sha256 == NU_ZERO)
            .unwrap();
        bad.rejection.as_mut().unwrap().rust = Some("ValueError: bad kernel".into());
        bad.verify_format(3)?;
        assert!(verify(&report).is_err());
        for hash in [NU_FEATURES, NU_KERNEL, NU_LINE, NU_MOVED, NU_ZERO] {
            let mut report = nu_archive();
            report.records.retain(|r| r.fixture_sha256 != hash);
            assert!(verify(&report).is_err());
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
