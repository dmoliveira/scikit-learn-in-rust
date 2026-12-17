//! Fit, extrapolate, clip and invert in separate processes. In particular,
//! neither build supplies the scores (or their strides) for its own inverse.
use anyhow::{Error, Result, ensure};
use clap::Parser;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use sklearn_bench::{Phase, builds, measure};
use sklearn_rust::{Matrix, preprocessing::MinMaxScaler};
use std::collections::BTreeMap;

mod paired;

const TRAIN: usize = 32_771;
const HELD: usize = 65_537;
const WIDTH: usize = 33;

#[derive(Parser)]
#[command(about = "Compare MinMaxScaler on identical row- and column-major readings.")]
struct Args {
    #[command(flatten)]
    pairs: paired::Options,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
enum Layout {
    Rows,
    Columns,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
enum Operation {
    Fit,
    Transform,
    Clip,
    Inverse,
}

#[derive(Clone, Copy, Serialize, Deserialize)]
struct Job {
    layout: Layout,
    operation: Operation,
    repeats: usize,
}

#[derive(Serialize, Deserialize)]
struct Trial {
    operation: Phase,
    runner_sources_sha256: String,
    scaler_sha256: String,
    training_strides: [isize; 2],
    input_strides: [isize; 2],
    training_sha256: String,
    input_sha256: String,
    output_sha256: String,
}

impl Layout {
    fn matrix(self, rows: usize, cell: impl Fn(usize, usize) -> f64) -> Matrix {
        match self {
            Self::Rows => Matrix::from_shape_fn((rows, WIDTH), |(i, j)| cell(i, j)),
            Self::Columns => {
                Matrix::from_shape_fn((WIDTH, rows), |(j, i)| cell(i, j)).reversed_axes()
            }
        }
    }

    fn strides(self, x: &Matrix) -> Result<[isize; 2]> {
        let expected = match self {
            Self::Rows => [WIDTH as isize, 1],
            Self::Columns => [1, x.nrows() as isize],
        };
        ensure!(x.strides() == expected, "unexpected {self:?} strides");
        Ok(expected)
    }
}

// (minimum, observed span). The first column uses a substituted unit
// divisor. At 10^15 one tick of the held-out grid is exactly one ulp.
fn column(j: usize) -> (f64, f64) {
    match j {
        0 => (3., 0.),
        1 => (1e15, 256.),
        _ => {
            let radius = (1 << (j % 5)) as f64;
            (-radius, 2. * radius)
        }
    }
}

fn training(i: usize, j: usize) -> f64 {
    let (low, span) = column(j);
    let tick = (i * 73 + j * 31) % 1025;
    low + span * tick as f64 / 1024.
}

// Training positions have even numerators over 2048. Every probe has an
// odd numerator, including the readings on either side of each endpoint.
fn score(i: usize, j: usize) -> f64 {
    let tick = (i * 313 + j * 773 + 11) % 2048;
    (2. * tick as f64 - 1023.) / 2048.
}

fn reading(i: usize, j: usize) -> f64 {
    let (low, span) = column(j);
    low + span.max(1.) * score(i, j)
}

// Before native clipping, a caller needed a second pass. Rust prefers
// the inherent method when present. Keep the same worker source on both
// revisions and check the two-pass answer outside the clock.
trait SeparateClip {
    fn transform_with(
        &self,
        x: &Matrix,
        bounds: Option<(f64, f64)>,
    ) -> sklearn_rust::Result<Matrix>;
}

impl SeparateClip for MinMaxScaler {
    fn transform_with(
        &self,
        x: &Matrix,
        bounds: Option<(f64, f64)>,
    ) -> sklearn_rust::Result<Matrix> {
        let mut out = self.transform(x)?;
        if let Some((lo, hi)) = bounds {
            out.mapv_inplace(|v| v.clamp(lo, hi));
        }
        Ok(out)
    }
}

fn query(job: Job, model: &MinMaxScaler) -> Result<(Phase, [isize; 2], String, String)> {
    use Operation::*;
    let operation = job.operation;
    let input = job
        .layout
        .matrix(HELD, if operation == Inverse { score } else { reading });
    let strides = job.layout.strides(&input)?;
    let bounds = Some((0., 1.));
    let (phase, out) = measure(HELD, job.repeats, || {
        match operation {
            Transform => model.transform(&input),
            Clip => model.transform_with(&input, bounds),
            Inverse => model.inverse_transform(&input),
            Fit => unreachable!(),
        }
        .map_err(Error::msg)
    })?;
    ensure!(out.dim() == (HELD, WIDTH));
    for ((i, j), &actual) in out.indexed_iter() {
        let expected = match operation {
            Transform => score(i, j),
            Clip => score(i, j).clamp(0., 1.),
            Inverse => reading(i, j),
            Fit => unreachable!(),
        };
        ensure!(
            actual.to_bits() == expected.to_bits(),
            "{operation:?} at ({i}, {j}): {actual} vs {expected}"
        );
    }
    if operation == Clip {
        ensure!(out == SeparateClip::transform_with(model, &input, bounds).map_err(Error::msg)?);
    }
    Ok((
        phase,
        strides,
        builds::hash_values(input.iter().copied()),
        builds::hash_values(out.iter().copied()),
    ))
}

fn worker(job: Job) -> Result<Trial> {
    use Operation::*;
    let train = job.layout.matrix(TRAIN, training);
    let training_strides = job.layout.strides(&train)?;
    let fit = || MinMaxScaler::fit(&train).map_err(Error::msg);
    let (phase, model) = if job.operation == Fit {
        let (phase, model) = measure(TRAIN, job.repeats, fit)?;
        (Some(phase), model)
    } else {
        (None, fit()?)
    };
    for j in 0..WIDTH {
        let (low, span) = column(j);
        ensure!(
            model.data_min()[j] == low
                && model.data_max()[j] == low + span
                && model.scale()[j] == 1. / span.max(1.),
            "incorrect map at column {j}"
        );
    }
    let training_sha256 = builds::hash_values(train.iter().copied());
    let (phase, input_strides, input_sha256, output_sha256) = if let Some(phase) = phase {
        let stats = model
            .data_min()
            .iter()
            .chain(model.data_max())
            .chain(model.scale());
        (
            phase,
            training_strides,
            training_sha256.clone(),
            builds::hash_values(stats.copied()),
        )
    } else {
        query(job, &model)?
    };
    let sources = Sha256::new()
        .chain_update(include_bytes!("extrema.rs"))
        .chain_update(include_bytes!("paired/mod.rs"))
        .chain_update(include_bytes!("../src/builds.rs"))
        .chain_update(include_bytes!("../src/lib.rs"));
    Ok(Trial {
        operation: phase,
        runner_sources_sha256: paired::hex(sources),
        scaler_sha256: paired::hex(
            Sha256::new().chain_update(include_bytes!("../../src/preprocessing/scaling.rs")),
        ),
        training_strides,
        input_strides,
        training_sha256,
        input_sha256,
        output_sha256,
    })
}

fn main() -> Result<()> {
    if paired::worker(worker)? {
        return Ok(());
    }
    let pairs = Args::parse().pairs;
    let mut jobs = Vec::new();
    for layout in [Layout::Rows, Layout::Columns] {
        for operation in [
            Operation::Fit,
            Operation::Transform,
            Operation::Clip,
            Operation::Inverse,
        ] {
            jobs.push(Job {
                layout,
                operation,
                repeats: pairs.repeats.get(),
            });
        }
    }
    let mut common = None;
    let mut answers = BTreeMap::new();
    let mut implementations = BTreeMap::new();
    pairs.run(
        &jobs,
        serde_json::json!({
            "study": "extrema-v1", "host": builds::system()?,
            "rows": TRAIN, "holdout": HELD, "features": WIDTH,
        }),
        |build, round, job, trial: &Trial| {
            let (runner, train) = common.get_or_insert_with(|| {
                (
                    trial.runner_sources_sha256.clone(),
                    trial.training_sha256.clone(),
                )
            });
            ensure!(
                *runner == trial.runner_sources_sha256 && *train == trial.training_sha256,
                "worker sources or training readings changed"
            );
            ensure!(
                implementations
                    .entry(build.to_owned())
                    .or_insert_with(|| trial.scaler_sha256.clone())
                    == &trial.scaler_sha256,
                "scaler changed within a build"
            );
            let (input, output) = answers
                .entry(job.operation)
                .or_insert_with(|| (trial.input_sha256.clone(), trial.output_sha256.clone()));
            ensure!(
                *input == trial.input_sha256 && *output == trial.output_sha256,
                "different input or output across layouts, builds or rounds"
            );
            println!(
                "{build} round {round} {:?} {:?}: {:.4} ms",
                job.layout, job.operation, trial.operation.median_ms
            );
            Ok(())
        },
    )
}
