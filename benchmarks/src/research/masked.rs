//! Use the same five starts to compare the two objectives and the bias control.
use super::{native_worker, new_report, run, worker};
use anyhow::{Result, ensure};
use clap::Parser;
use serde::Deserialize;
use sklearn_bench::cache::MOVIELENS;
use std::{env, fs, path::PathBuf};

const PUBLISHED: &str = "docs/research/masked-14e62d71.json";

#[derive(Parser)]
#[command(
    bin_name = "cargo xtask masked-nmf",
    about = "Replay the published masked ratings study with sparse products and Rust SGD. Requires the verified MovieLens cache."
)]
struct Options {
    /// Check a different report alongside the historical control.
    #[arg(long, value_name = "FILE")]
    check: Option<PathBuf>,
    /// Run the dense experiment and write a new report instead of checking one.
    #[arg(long, value_name = "FILE", conflicts_with = "check")]
    output: Option<PathBuf>,
}

pub fn masked_nmf() -> Result<()> {
    let options = Options::parse_from(env::args().skip(1));
    let path = if let Some(path) = options.output {
        new_report(&path)?;
        MOVIELENS.verify()?;
        run(worker("masked-nmf")?.arg("--output").arg(&path))?;
        path
    } else {
        let path = options.check.unwrap_or_else(|| PUBLISHED.into());
        ensure!(path.is_file(), "missing study: {}", path.display());
        MOVIELENS.verify()?;
        run(native_worker("check-masked-nmf")?.arg(&path))?;
        path
    };
    let report: Report = serde_json::from_slice(&fs::read(path)?)?;
    println!("{}", report.results.movielens.summary()?);
    Ok(())
}

#[derive(Deserialize)]
struct Report {
    results: Results,
}

#[derive(Deserialize)]
struct Results {
    movielens: Ratings,
}

#[derive(Deserialize)]
struct Ratings {
    users_scored: usize,
    trials: [Trial; 5],
    wins: usize,
    decision: String,
}

#[derive(Deserialize)]
struct Trial {
    test: usize,
    bias_rmse: f64,
    masked: Fit,
    zero: Fit,
}

#[derive(Deserialize)]
struct Fit {
    rmse: f64,
}

impl Ratings {
    fn summary(&self) -> Result<String> {
        let test = self.trials[0].test;
        let mut wins = 0;
        let (mut masked, mut zero, mut bias) = (0., 0., 0.);
        for trial in &self.trials {
            ensure!(trial.test == test && test > 0, "different holdout sizes");
            masked += trial.masked.rmse;
            zero += trial.zero.rmse;
            bias += trial.bias_rmse;
            if trial.masked.rmse < trial.zero.rmse.min(trial.bias_rmse) {
                wins += 1;
            }
        }
        // Compare each start with both controls before averaging. A single
        // very good fit can win on mean error but fail the stopping rule.
        let decision = if wins >= 4 { "continue" } else { "stop" };
        ensure!(
            wins == self.wins && decision == self.decision,
            "decision disagrees with paired errors"
        );
        Ok(format!(
            "MovieLens · {test} held-out ratings from {} users\n\
             Mean RMSE over five starts (stars): zero-filled {:.5} · masked {:.5} · bias {:.5}\n\
             Decision: {decision}. Masking beat both controls in {wins}/5 starts; 4 required.",
            self.users_scored,
            zero / 5.,
            masked / 5.,
            bias / 5.
        ))
    }
}

#[test]
fn a_tie_does_not_count_toward_the_four_win_threshold() -> Result<()> {
    let mut report: Report = serde_json::from_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../docs/research/masked-14e62d71.json"
    )))?;
    let ratings = &mut report.results.movielens;
    let saved = ratings.summary()?;
    assert!(saved.contains("zero-filled 2.64483 · masked 0.87649 · bias 0.85804"));
    for trial in &mut ratings.trials[..3] {
        trial.masked.rmse = 0.1;
    }
    ratings.trials[3].masked.rmse = ratings.trials[3].bias_rmse;
    ratings.wins = 3;
    assert!(ratings.summary()?.contains("stop"));
    ratings.trials[3].masked.rmse -= 1e-3;
    assert!(ratings.summary().is_err());
    ratings.wins = 4;
    ratings.decision = "continue".into();
    assert!(ratings.summary()?.contains("continue"));
    Ok(())
}
