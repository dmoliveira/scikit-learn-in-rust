//! One wall and process CPU median per worker. Keep the ten rounds in
//! order until the five complete launch blocks have been resampled.
use super::super::{median_in_place, ratios};
use super::{Orders, Recorded};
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
pub(crate) struct Worker {
    trials_ms: [Sample; 5],
    process_cpu_ms: [Sample; 5],
    median_ms: Sample,
    baseline_mib: Sample,
    peak_mib: Sample,
    extra_mib: Sample,
}

impl Worker {
    // Wall and CPU samples come from integer nanosecond clocks, even
    // when a sample doesn't determine the median.
    fn clock(ms: f64) -> bool {
        let ns = (ms * 1e6).round();
        (1.0..=(1_u64 << 53) as f64).contains(&ns) && ns / 1e6 == ms
    }

    pub fn wall_over_twice_cpu(&self) -> usize {
        self.trials_ms
            .iter()
            .zip(&self.process_cpu_ms)
            .filter(|(wall, cpu)| wall.0 > 2. * cpu.0)
            .count()
    }

    fn measurements(&self) -> Result<[f64; 5]> {
        let mut wall = self.trials_ms.map(|v| v.0);
        let mut cpu = self.process_cpu_ms.map(|v| v.0);
        ensure!(wall.into_iter().all(Self::clock), "invalid wall time");
        ensure!(cpu.into_iter().all(Self::clock), "invalid process CPU time");
        let time = median_in_place(&mut wall);
        ensure!(time == self.median_ms.0, "inconsistent wall median");
        let (start, peak, growth) = (self.baseline_mib.0, self.peak_mib.0, self.extra_mib.0);
        ensure!(
            start > 0.
                && peak >= start
                && growth == peak - start
                && [start, peak]
                    .iter()
                    .all(|mib| (mib * 1_048_576.).fract() == 0.),
            "inconsistent RSS"
        );
        Ok([time, median_in_place(&mut cpu), start, peak, growth])
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Comparison {
    median: Sample,
    interval: [Sample; 2],
}

// Calculated from the workers, never copied from a rounded report.
pub(crate) struct Paired {
    pub wins: usize,
    pub lower: f64,
    median: f64,
    upper: f64,
}

impl std::fmt::Display for Paired {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{:.3} [{:.3}, {:.3}]",
            self.median, self.lower, self.upper
        )
    }
}

pub(crate) struct Table {
    engines: [&'static str; 5],
    workers: [[[f64; 5]; 10]; 5],
    positions: [[usize; 10]; 5],
}

impl Table {
    pub fn collect<T>(
        engines: [&'static str; 5],
        trials: &[Recorded<T>; 10],
        orders: &Orders,
        phase: impl Fn(&T) -> &Worker,
    ) -> Result<Self> {
        let mut workers = [[[0.; 5]; 10]; 5];
        let mut positions = [[0; 10]; 5];
        for (round, (trial, order)) in trials.iter().zip(orders).enumerate() {
            ensure!(
                trial.0.iter().map(|(engine, _)| engine).eq(order),
                "wrong worker order in round {}",
                round + 1
            );
            for (slot, (engine, worker)) in trial.0.iter().enumerate() {
                let i = engines
                    .iter()
                    .position(|s| s == engine)
                    .context("unknown engine")?;
                positions[i][round] = slot;
                workers[i][round] = phase(worker)
                    .measurements()
                    .with_context(|| format!("{engine}, round {}", round + 1))?;
            }
        }
        Ok(Self {
            engines,
            workers,
            positions,
        })
    }

    // Each worker has five samples, so its median is an observed time.
    pub fn wall_ns(&self, engine: usize) -> [u64; 10] {
        self.workers[engine].map(|m| (m[0] * 1e6).round() as u64)
    }

    pub fn growth(&self, engine: usize) -> [f64; 10] {
        self.workers[engine].map(|m| m[4])
    }

    pub fn times(&self, name: &str, times: &mut String) -> Result<()> {
        for (engine, data) in self.engines.into_iter().zip(&self.workers) {
            let [wall, cpu, start, peak, growth] =
                [0, 1, 2, 3, 4].map(|k| median_in_place(&mut data.map(|m| m[k])));
            writeln!(
                times,
                "| {name} | {engine} | {wall:.3} | {cpu:.3} | {start:.3} | {peak:.3} | {growth:.3} |"
            )?;
        }
        Ok(())
    }

    pub fn compare(
        &self,
        name: &str,
        a: usize,
        b: usize,
        recorded: &Comparison,
        comparisons: &mut String,
    ) -> Result<Paired> {
        let mut paired = [0.; 10];
        let mut by_launch = [0.; 10];
        for round in 0..10 {
            let x = self.workers[a][round][0];
            let y = self.workers[b][round][0];
            paired[round] = x / y;
            by_launch[round] = if self.positions[a][round] < self.positions[b][round] {
                x / y
            } else {
                y / x
            };
        }
        let (numerator, denominator) = (self.engines[a], self.engines[b]);
        ensure!(
            paired
                .iter()
                .chain(&by_launch)
                .all(|r| r.is_finite() && *r > 0.),
            "invalid time ratio"
        );
        let (lo, hi) = ratios::interval(&paired);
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
        let result = Paired {
            wins,
            lower: lo,
            median: middle,
            upper: hi,
        };
        writeln!(
            comparisons,
            "| {name} | {numerator} / {denominator} | {wins} / {} / {losses} | {result} | {:.3} |",
            10 - wins - losses,
            median_in_place(&mut by_launch)
        )?;
        Ok(result)
    }
}
