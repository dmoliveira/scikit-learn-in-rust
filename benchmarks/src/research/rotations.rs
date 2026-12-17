//! Show which part of the predeclared rule each eight-seed panel passed.
use super::{new_report, run, worker};
use anyhow::{Result, ensure};
use clap::Parser;
use serde::Deserialize;
use std::{env, fmt::Write, fs, path::PathBuf};

const PUBLISHED: &str = "docs/research/rotations-0be50352.json";

#[derive(Parser)]
#[command(
    bin_name = "cargo xtask rotations",
    about = "Check the cloud diagram, three historical controls and the published axis vs oblique forests."
)]
struct Options {
    /// Replay this report instead of the published forests.
    #[arg(long, value_name = "FILE")]
    check: Option<PathBuf>,
    /// Fit and time new forests, writing a new report instead of replaying one.
    #[arg(long, value_name = "FILE", conflicts_with = "check")]
    output: Option<PathBuf>,
}

pub fn rotations() -> Result<()> {
    let options = Options::parse_from(env::args().skip(1));
    let path = if let Some(path) = options.output {
        new_report(&path)?;
        run(worker("rotations")?.arg("--output").arg(&path))?;
        path
    } else {
        let path = options.check.unwrap_or_else(|| PUBLISHED.into());
        ensure!(path.is_file(), "missing study: {}", path.display());
        run(worker("check-rotations")?.arg("--").arg(&path))?;
        path
    };
    let report: Report = serde_json::from_slice(&fs::read(path)?)?;
    print!("{}", report.results.decisions.summary()?);
    Ok(())
}

#[derive(Deserialize)]
struct Report {
    results: Results,
}

#[derive(Deserialize)]
struct Results {
    decisions: Decisions,
}

#[derive(Deserialize)]
struct Decisions {
    breast_cancer: Task,
    novel_digit: Task,
}

#[derive(Deserialize)]
struct Task {
    panels: [Panel; 2],
    proceed: bool,
}

#[derive(Deserialize)]
struct Panel {
    gains: Gains,
    throughput_ratio: f64,
    median_paired_ratio: f64,
    passed: bool,
}

#[derive(Deserialize)]
struct Gains {
    original: f64,
    rotated: f64,
}

impl Decisions {
    fn summary(&self) -> Result<String> {
        let mut text = String::from(
            "Oblique − axis: require positive gains in both views and a mean ≥ 0.01.\n\
             Oblique / axis throughput: require a ratio of medians ≥ 0.5 in each panel.\n",
        );
        for (name, task) in [
            ("Wisconsin · balanced accuracy", &self.breast_cancer),
            ("Unseen nines · average precision", &self.novel_digit),
        ] {
            let mut proceed = true;
            writeln!(text, "{name}")?;
            for (seeds, panel) in ["42–49", "50–57"].into_iter().zip(&task.panels) {
                let Gains { original, rotated } = panel.gains;
                let mean = (original + rotated) / 2.;
                let quality = original > 0. && rotated > 0. && mean >= 0.01;
                // The historical rule divides medians. Taking the median
                // *after* division can put the same runs over the threshold.
                let speed = panel.throughput_ratio >= 0.5;
                ensure!(
                    panel.passed == (quality && speed),
                    "{name} {seeds}: decision disagrees with gains or throughput"
                );
                proceed &= panel.passed;
                let status = |pass| if pass { "pass" } else { "fail" };
                writeln!(
                    text,
                    "  {seeds}: original {original:+.5}, rotated {rotated:+.5}, mean {mean:+.5} ({}); \
                     throughput {:.4} ({}), median paired {:.4}",
                    status(quality),
                    panel.throughput_ratio,
                    status(speed),
                    panel.median_paired_ratio,
                )?;
            }
            ensure!(task.proceed == proceed, "{name}: both panels must pass");
            writeln!(
                text,
                "  Decision: {}",
                if proceed { "continue" } else { "stop" }
            )?;
        }
        Ok(text)
    }
}

#[test]
fn a_paired_speed_win_or_a_flat_view_cannot_rescue_a_panel() -> Result<()> {
    let report: Report = serde_json::from_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../docs/research/rotations-0be50352.json"
    )))?;
    let mut study = report.results.decisions;
    let text = study.summary()?;
    assert!(text.contains("mean +0.03112 (pass); throughput 0.3307 (fail)"));
    let [first, second] = &mut study.novel_digit.panels;
    first.gains = Gains {
        original: 0.,
        rotated: 0.03,
    };
    first.throughput_ratio = 0.6;
    second.throughput_ratio = 0.494;
    second.median_paired_ratio = 0.526;
    assert!(study.summary()?.contains("mean +0.01500 (fail)"));
    let [first, second] = &mut study.novel_digit.panels;
    first.gains = Gains {
        original: 0.01,
        rotated: 0.01,
    };
    first.passed = true;
    second.throughput_ratio = 0.5;
    assert!(study.summary().is_err());
    study.novel_digit.panels[1].passed = true;
    assert!(study.summary().is_err());
    study.novel_digit.proceed = true;
    assert!(study.summary()?.contains("Decision: continue"));
    Ok(())
}
