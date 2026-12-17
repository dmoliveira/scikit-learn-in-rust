//! Replay the three-engine JSONL reports written by workload_curve.
//! Match inputs across files, but never pool measurements across hosts.
use super::{Measurement, measurement, median, ratios, sha256};
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use serde_json::Value;
use std::{fmt::Write, fs};

mod evidence;
mod recovery;

#[derive(Deserialize)]
struct Header {
    cpu: String,
    revision: String,
    seed: u64,
    threads: usize,
    rounds: usize,
    repeats: usize,
    // The original three-round archives predate both fields.
    suite: Option<String>,
    #[serde(default)]
    balanced: bool,
}

#[derive(Deserialize)]
struct Case {
    name: String,
    model: String,
    shape: [usize; 3],
    sha256: Value,
    quality: Value,
    trials: Vec<Round>,
    orders: Option<Vec<[String; 3]>>,
    #[serde(default)]
    balanced: bool,
    summary: Value,
}

// Named fields reject duplicate workers, even if both copies agree.
// Their order in a JSON object is not evidence of execution order.
#[derive(Deserialize)]
#[serde(untagged, deny_unknown_fields)]
enum Round {
    Linear {
        native: Value,
        sklearn: Value,
        binding: Value,
    },
    Images {
        native: Value,
        default: Value,
        brute: Value,
    },
}

impl Round {
    fn workers(&self, model: &str) -> Result<[&Value; 3]> {
        match self {
            Self::Linear {
                native,
                sklearn,
                binding,
            } if model != "knn" => Ok([native, sklearn, binding]),
            Self::Images {
                native,
                default,
                brute,
            } if model == "knn" => Ok([native, default, brute]),
            _ => anyhow::bail!("wrong engines for {model}"),
        }
    }
}

#[derive(Default)]
struct Engine {
    fit: Vec<Measurement>,
    predict: Vec<Measurement>,
}

impl Engine {
    fn record(&mut self, worker: &Value, repeats: usize) -> Result<()> {
        for (phase, values) in [("fit", &mut self.fit), ("predict", &mut self.predict)] {
            let data = &worker[phase];
            ensure!(
                data["trials_ms"]
                    .as_array()
                    .is_some_and(|v| v.len() == repeats),
                "wrong trial count for {phase}"
            );
            values.push(measurement(data).with_context(|| format!("checking {phase}"))?);
        }
        Ok(())
    }
}

fn typical(phase: &[Measurement], metric: usize) -> f64 {
    median(phase.iter().map(|m| m[metric]).collect())
}

fn check(value: &Value, expected: f64, field: &str) -> Result<()> {
    let actual = value.as_f64().with_context(|| format!("missing {field}"))?;
    ensure!(
        expected.is_finite() && (actual - expected).abs() <= 1e-12 * expected.abs(),
        "inconsistent {field}: recorded {actual}, computed {expected}"
    );
    Ok(())
}

#[derive(Default)]
struct Tables {
    evidence: String,
    time: String,
    recovery: String,
    memory: String,
}

impl Tables {
    fn compare(
        &mut self,
        id: usize,
        name: &str,
        native: &Engine,
        other: &Engine,
        case: &Case,
    ) -> Result<()> {
        let pairs = || other.predict.iter().zip(&native.predict);
        let ratios: Vec<_> = pairs().map(|(o, n)| o[0] / n[0]).collect();
        ensure!(
            ratios.iter().all(|r| r.is_finite() && *r > 0.),
            "invalid ratio"
        );
        let wins = pairs().filter(|(o, n)| n[0] < o[0]).count();
        let losses = pairs().filter(|(o, n)| n[0] > o[0]).count();
        let s = &case.summary[name];
        let predict = typical(&other.predict, 0);
        check(&s["predict_ms"], predict, "prediction median")?;
        let balanced = case.balanced && matches!(ratios.len(), 10 | 12);
        let mut interval = String::new();
        if balanced {
            let (lo, hi) = ratios::interval(&ratios);
            // The runner enumerates all five-block samples, but samples
            // longer runs randomly. Only compare like-for-like endpoints.
            if ratios.len() == 10 {
                ensure!(
                    s["interval"].as_array().is_some_and(|v| v.len() == 2),
                    "expected two endpoints"
                );
                check(&s["interval"][0], lo, "lower endpoint")?;
                check(&s["interval"][1], hi, "upper endpoint")?;
            }
            write!(interval, " [{lo:.4}, {hi:.4}]")?;
        }
        let ratio = median(ratios);
        check(&s["ratio"], ratio, "paired prediction ratio")?;
        writeln!(
            self.time,
            "| {id} | {name} | {:.6} / {:.6} | {:.6} / {predict:.6} | {wins} / {} / {losses} | {ratio:.4}{interval} |",
            typical(&native.fit, 0),
            typical(&other.fit, 0),
            typical(&native.predict, 0),
            case.trials.len() - wins - losses
        )?;
        let costs = recovery::describe(native, other, s, balanced)?;
        writeln!(self.recovery, "| {id} | {name} | {costs} |")?;
        Ok(())
    }

    fn case(&mut self, id: usize, case: &Case, header: &Header, rss: bool) -> Result<()> {
        let names = case.engines(header)?;
        let mut workers = [Engine::default(), Engine::default(), Engine::default()];
        for (round, trial) in case.trials.iter().enumerate() {
            for ((engine, name), measurements) in workers
                .iter_mut()
                .zip(names)
                .zip(trial.workers(&case.model)?)
            {
                engine
                    .record(measurements, header.repeats)
                    .with_context(|| format!("{name}, round {}", round + 1))?;
            }
        }
        check(
            &case.summary["native_ms"],
            typical(&workers[0].predict, 0),
            "native median",
        )?;
        let [n, p, q] = case.shape;
        writeln!(
            self.evidence,
            "| {id} | {} · {} | {n} × {p} | {q} | `{}` | {} |",
            case.model,
            case.name,
            &sha256(&case.sha256)?[..12],
            case.quality(names)?
        )?;
        for (i, (engine, name)) in workers.iter().zip(names).enumerate() {
            if i != 0 {
                self.compare(id, name, &workers[0], engine, case)
                    .with_context(|| format!("comparing to {name}"))?;
            }
            if rss {
                for (phase, values) in [("fit", &engine.fit), ("predict", &engine.predict)] {
                    writeln!(
                        self.memory,
                        "| {id} | {name} | {phase} | {:.3} | {:.3} | {:.3} |",
                        typical(values, 1),
                        typical(values, 2),
                        typical(values, 3)
                    )?;
                }
            }
        }
        Ok(())
    }
}

fn report(text: &str, inputs: &mut evidence::Inputs, rss: bool) -> Result<String> {
    let mut lines = text.lines();
    let h: Header = serde_json::from_str(lines.next().context("empty report")?)?;
    ensure!(
        h.rounds > 0 && (1..=100).contains(&h.repeats),
        "invalid rounds or repeats"
    );
    ensure!(
        h.seed == 42 && h.threads == 1,
        "workload curves require seed 42 and one thread"
    );
    let mut tables = Tables::default();
    let mut cases = Vec::new();
    for (i, line) in lines.enumerate() {
        let case: Case = serde_json::from_str(line).with_context(|| format!("line {}", i + 2))?;
        tables
            .case(i + 1, &case, &h, rss)
            .with_context(|| format!("case {}", i + 1))?;
        cases.push((case.name, case.model, case.shape, case.sha256));
    }
    let count = cases.len();
    let suite = inputs.match_cases(cases, h.suite.as_deref())?;
    let mut out = format!(
        "{} · {suite} · `{}` · 1 thread · seed 42 · {count} cases · {} rounds · {} calls per phase\n\n\
         ### Inputs and numerical evidence\n\n\
         | Case | Model · data | Training | Queries | Input SHA-256 | Largest differences |\n\
         |---:|---|---:|---:|---|---|\n{}\n\
         ### Time per call (ms)\n\n\
         | Case | Other | Fit native / other | Predict native / other | Native predictions faster / equal / slower | Other ÷ native |\n\
         |---:|---|---:|---:|---:|---:|\n{}\n",
        h.cpu, h.revision, h.rounds, h.repeats, tables.evidence, tables.time
    );
    if h.balanced && matches!(h.rounds, 10 | 12) {
        out.push_str("Brackets: 2.5th and 97.5th percentiles over all resamples of reversed two-round blocks.\n");
    } else {
        out.push_str("No block interval: requires 10 or 12 verified, order-balanced rounds.\n");
    }
    write!(
        out,
        "\n### When does prediction repay fit?\n\n\
        | Case | Other | Extra native fit (ms) | Saved per batch (ms) | Native costs no more | Rounds at first such batch | First batch, middle 95% | Never / draws |\n\
        |---:|---|---:|---:|---:|---:|---:|---:|\n{}",
        tables.recovery
    )?;
    if rss {
        write!(
            out,
            "\n### Worker RSS (MiB)\n\n\
            | Case | Engine | Phase | Start | Peak | Extra |\n\
            |---:|---|---|---:|---:|---:|\n{}",
            tables.memory
        )?;
    }
    Ok(out)
}

pub fn show(args: &[&str]) -> Result<()> {
    let rss = args.first() == Some(&"--rss");
    let paths = &args[usize::from(rss)..];
    ensure!(
        !paths.is_empty(),
        "usage: cargo xtask curve-summary [--rss] FILE..."
    );
    let mut inputs = evidence::Inputs::default();
    let mut output = String::new();
    for path in paths {
        let text = fs::read_to_string(path).with_context(|| format!("reading {path}"))?;
        let body = report(&text, &mut inputs, rss).with_context(|| format!("checking {path}"))?;
        writeln!(output, "## {path}\n\n{body}")?;
    }
    println!(
        "Times are medians of worker medians. Prediction ratios above 1 favor native. \
        Ratios and cost differences are paired before taking medians. \
        Batch counts project one fit plus repeated predictions, starting at zero. \
        The rounds column counts individual pairs that also break even at the first projected batch.\n\n{output}"
    );
    Ok(())
}

#[cfg(test)]
mod tests;
