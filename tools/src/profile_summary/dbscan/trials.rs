//! One wall and process CPU median per worker. Keep the ten rounds in
//! order until the five complete launch blocks have been resampled.
use super::super::{median_in_place, ratios};
use super::{Case, ENGINES};
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use std::fmt::Write;

// The worker writes floating point samples, including exact millisecond
// values. Reject integer counts and placeholders rather than coercing them.
#[derive(Clone, Copy, Deserialize)]
#[serde(try_from = "serde_json::Number")]
struct Sample(f64);

impl TryFrom<serde_json::Number> for Sample {
    type Error = &'static str;

    fn try_from(n: serde_json::Number) -> Result<Self, Self::Error> {
        match n.as_f64() {
            Some(x) if n.is_f64() && x.is_finite() => Ok(Self(x)),
            _ => Err("expected a finite floating point measurement"),
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Worker {
    trials_ms: [Sample; 5],
    process_cpu_ms: [Sample; 5],
    median_ms: Sample,
    baseline_mib: Sample,
    peak_mib: Sample,
    extra_mib: Sample,
}

impl Worker {
    fn measurements(&self) -> Result<[f64; 5]> {
        let mut wall = self.trials_ms.map(|v| v.0);
        let mut cpu = self.process_cpu_ms.map(|v| v.0);
        ensure!(wall.iter().all(|&v| v > 0.), "invalid wall time");
        ensure!(cpu.iter().all(|&v| v > 0.), "invalid process CPU time");
        let time = median_in_place(&mut wall);
        ensure!(time == self.median_ms.0, "inconsistent wall median");
        let (start, peak, growth) = (self.baseline_mib.0, self.peak_mib.0, self.extra_mib.0);
        ensure!(
            start > 0. && peak >= start && growth == peak - start,
            "inconsistent RSS"
        );
        Ok([time, median_in_place(&mut cpu), start, peak, growth])
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Comparison {
    median: Sample,
    interval: [Sample; 2],
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Comparisons {
    old_dense_over_new_dense: Comparison,
    old_csr_over_new_csr: Comparison,
    new_dense_over_new_csr: Comparison,
    sklearn_csr_over_new_csr: Comparison,
}

impl Case {
    pub(super) fn summarize(
        &self,
        name: &str,
        orders: &[[String; 5]; 10],
        times: &mut String,
        comparisons: &mut String,
    ) -> Result<f64> {
        let mut workers = [[[0.; 5]; 10]; 5];
        let mut positions = [[0; 10]; 5];
        for (round, (trial, order)) in self.trials.iter().zip(orders).enumerate() {
            ensure!(
                trial.0.iter().map(|(engine, _)| engine).eq(order),
                "wrong worker order in round {}",
                round + 1
            );
            for (slot, (engine, worker)) in trial.0.iter().enumerate() {
                let i = ENGINES
                    .iter()
                    .position(|s| s == engine)
                    .context("unknown engine")?;
                positions[i][round] = slot;
                workers[i][round] = worker
                    .measurements()
                    .with_context(|| format!("{engine}, round {}", round + 1))?;
            }
        }
        for (engine, data) in ENGINES.into_iter().zip(&workers) {
            let [wall, cpu, start, peak, growth] =
                [0, 1, 2, 3, 4].map(|k| median_in_place(&mut data.map(|m| m[k])));
            writeln!(
                times,
                "| {name} | {engine} | {wall:.3} | {cpu:.3} | {start:.3} | {peak:.3} | {growth:.3} |"
            )?;
        }
        let mut csr_lower = None;
        for (a, b, recorded) in [
            (0, 1, &self.ratios.old_dense_over_new_dense),
            (2, 3, &self.ratios.old_csr_over_new_csr),
            (1, 3, &self.ratios.new_dense_over_new_csr),
            (4, 3, &self.ratios.sklearn_csr_over_new_csr),
        ] {
            let mut paired = [0.; 10];
            let mut by_launch = [0.; 10];
            for round in 0..10 {
                let x = workers[a][round][0];
                let y = workers[b][round][0];
                paired[round] = x / y;
                by_launch[round] = if positions[a][round] < positions[b][round] {
                    x / y
                } else {
                    y / x
                };
            }
            let (numerator, denominator) = (ENGINES[a], ENGINES[b]);
            ensure!(
                paired
                    .iter()
                    .chain(&by_launch)
                    .all(|r| r.is_finite() && *r > 0.),
                "invalid time ratio"
            );
            let (lo, hi) = ratios::interval(&paired);
            if (numerator, denominator) == ("old_csr", "new_csr") {
                // The decision uses the recomputed, unrounded endpoint.
                csr_lower = Some(lo);
            }
            let middle = median_in_place(&mut paired);
            ensure!(
                middle == recorded.median.0,
                "wrong median for {numerator}/{denominator}"
            );
            for (saved, expected) in recorded.interval.into_iter().zip([lo, hi]) {
                ensure!(
                    (saved.0 - expected).abs() <= 1e-12 * expected,
                    "wrong block range for {numerator}/{denominator}"
                );
            }
            let wins = paired.iter().filter(|&&r| r > 1.).count();
            let losses = paired.iter().filter(|&&r| r < 1.).count();
            writeln!(
                comparisons,
                "| {name} | {numerator} / {denominator} | {wins} / {} / {losses} | {middle:.3} [{lo:.3}, {hi:.3}] | {:.3} |",
                10 - wins - losses,
                median_in_place(&mut by_launch)
            )?;
        }
        csr_lower.context("missing paired CSR comparison")
    }
}
