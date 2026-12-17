//! Compare mean imputation across builds. Time fit and transform separately;
//! afterwards check the statistics with integer sums and every projected cell.
use anyhow::{Error, Result, ensure};
use clap::Parser;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use sklearn_bench::{Phase, builds, measure};
use sklearn_rust::{
    Matrix,
    csr::CsrMatrix,
    impute::{SimpleImputer, Strategy},
};
use std::collections::BTreeMap;

mod paired;

const ROWS: usize = 32_768;

#[derive(Parser)]
#[command(about = "Check mean fills on three CSR densities and their dense controls.")]
struct Args {
    #[command(flatten)]
    pairs: paired::Options,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
enum Layout {
    StudyDense,
    StudyCsr,
    SpreadCsr,
    FullCsr,
    Rows,
    Columns,
}

impl Layout {
    // The same logical input must give the same statistics and every
    // output value, independent of strides, storage, round and build.
    fn input(self) -> Self {
        match self {
            Self::StudyDense | Self::StudyCsr => Self::StudyDense,
            Self::FullCsr | Self::Rows | Self::Columns => Self::Rows,
            Self::SpreadCsr => Self::SpreadCsr,
        }
    }
}

#[derive(Serialize, Deserialize)]
struct Job {
    layout: Layout,
    repeats: usize,
}

#[derive(Serialize, Deserialize)]
struct Trial {
    fit: Phase,
    transform: Phase,
    runner_sources_sha256: String,
    input_sha256: String,
    statistics_sha256: String,
    output_sha256: String,
    first_mean: f64,
    max_abs_error: f64,
}

fn study() -> Result<CsrMatrix<true>> {
    let mut columns = Vec::with_capacity(4 * ROWS);
    let mut values = Vec::with_capacity(4 * ROWS);
    for i in 0..ROWS {
        columns.extend([0, 1 + i % 253, 254, 255]);
        values.extend([
            [1., f64::NAN, 1., 4.][i % 4],
            (i % 5) as f64 - 2.,
            if i % 8 == 0 { f64::NAN } else { 0. },
            f64::NAN,
        ]);
    }
    CsrMatrix::with_missing(
        (ROWS, 256),
        (0..=ROWS).map(|i| 4 * i).collect(),
        columns,
        values,
    )
    .map_err(Error::msg)
}

fn reading(i: usize, j: usize) -> f64 {
    if (i + 3 * j).is_multiple_of(17) {
        f64::NAN
    } else {
        ((i * 13 + j * 7) % 31) as f64 - 15.
    }
}

// Rotate the first column each row to visit the entire width. With a
// stride of one even the zeros are explicit: a storage stress control.
fn regular_csr(width: usize, stride: usize) -> Result<CsrMatrix<true>> {
    let per_row = width / stride;
    let mut columns = Vec::with_capacity(ROWS * per_row);
    let mut values = Vec::with_capacity(ROWS * per_row);
    for i in 0..ROWS {
        for j in (i % stride..width).step_by(stride) {
            columns.push(j);
            values.push(reading(i, j));
        }
    }
    CsrMatrix::with_missing(
        (ROWS, width),
        (0..=ROWS).map(|i| per_row * i).collect(),
        columns,
        values,
    )
    .map_err(Error::msg)
}

fn worker(Job { layout, repeats }: Job) -> Result<Trial> {
    let rule = SimpleImputer::new(Strategy::Mean);
    let sparse = match layout {
        Layout::StudyCsr => Some(study()?),
        Layout::SpreadCsr => Some(regular_csr(256, 8)?),
        Layout::FullCsr => Some(regular_csr(64, 1)?),
        Layout::StudyDense | Layout::Rows | Layout::Columns => None,
    };
    let (fit, model, transform, x, out) = if let Some(x) = sparse {
        let (fit, model) = measure(ROWS, repeats, || {
            rule.fit_sparse_with_options(&x, true).map_err(Error::msg)
        })?;
        let (transform, out) = measure(ROWS, repeats, || {
            model.transform_sparse(&x).map_err(Error::msg)
        })?;
        (fit, model, transform, x.to_dense(), out.to_dense())
    } else {
        let x = match layout {
            Layout::Rows => Matrix::from_shape_fn((ROWS, 64), |(i, j)| reading(i, j)),
            Layout::Columns => {
                Matrix::from_shape_fn((64, ROWS), |(j, i)| reading(i, j)).reversed_axes()
            }
            Layout::StudyDense => study()?.to_dense(),
            _ => unreachable!("CSR layouts are handled above"),
        };
        let (fit, model) = measure(ROWS, repeats, || {
            rule.fit_with_options(&x, true).map_err(Error::msg)
        })?;
        let (transform, out) = measure(ROWS, repeats, || model.transform(&x).map_err(Error::msg))?;
        (fit, model, transform, x, out)
    };

    let mut flags = Vec::new();
    let mut retained = Vec::new();
    let stats = model.statistics();
    ensure!(stats.len() == x.ncols());
    let mut max_abs_error = 0_f64;
    for (j, col) in x.columns().into_iter().enumerate() {
        let (mut total, mut n) = (0_i64, 0);
        for &v in col {
            if !v.is_nan() {
                total += v as i64;
                n += 1;
            }
        }
        if n < ROWS {
            flags.push(j);
        }
        if n == 0 {
            ensure!(stats[j].is_nan());
        } else {
            retained.push(j);
            let error = (stats[j] - total as f64 / n as f64).abs();
            ensure!(error == 0., "column {j}: mean error {error}");
            max_abs_error = max_abs_error.max(error);
        }
    }
    ensure!(model.retained_features() == retained && model.indicator_features() == flags);
    ensure!(out.dim() == (ROWS, retained.len() + flags.len()));
    for i in 0..ROWS {
        for (k, &j) in retained.iter().enumerate() {
            let v = x[[i, j]];
            ensure!(out[[i, k]] == if v.is_nan() { stats[j] } else { v });
        }
        for (k, &j) in flags.iter().enumerate() {
            ensure!(out[[i, retained.len() + k]] == f64::from(x[[i, j]].is_nan()));
        }
    }
    let sources = Sha256::new()
        .chain_update(include_bytes!("impute_mean.rs"))
        .chain_update(include_bytes!("paired/mod.rs"))
        .chain_update(include_bytes!("../src/builds.rs"))
        .chain_update(include_bytes!("../src/lib.rs"));
    Ok(Trial {
        fit,
        transform,
        runner_sources_sha256: paired::hex(sources),
        input_sha256: builds::hash_values(x.iter().copied()),
        statistics_sha256: builds::hash_values(stats.iter().copied()),
        output_sha256: builds::hash_values(out.iter().copied()),
        first_mean: stats[0],
        max_abs_error,
    })
}

fn main() -> Result<()> {
    if paired::worker(worker)? {
        return Ok(());
    }
    let pairs = Args::parse().pairs;
    let jobs = [
        Layout::StudyDense,
        Layout::StudyCsr,
        Layout::SpreadCsr,
        Layout::FullCsr,
        Layout::Rows,
        Layout::Columns,
    ]
    .map(|layout| Job {
        layout,
        repeats: pairs.repeats.get(),
    });
    let mut inputs = BTreeMap::new();
    let mut results = BTreeMap::new();
    let mut sources = None;
    pairs.run(
        &jobs,
        serde_json::json!({"rows": ROWS, "host": builds::system()?}),
        |build, round, job, trial: &Trial| {
            ensure!(
                sources.get_or_insert_with(|| trial.runner_sources_sha256.clone())
                    == &trial.runner_sources_sha256,
                "different benchmark sources"
            );
            let first = inputs
                .entry(job.layout.input())
                .or_insert_with(|| trial.input_sha256.clone());
            ensure!(*first == trial.input_sha256, "logical input changed");
            let hashes = (&trial.statistics_sha256, &trial.output_sha256);
            let expected = results
                .entry(job.layout.input())
                .or_insert_with(|| (hashes.0.clone(), hashes.1.clone()));
            ensure!(
                (&expected.0, &expected.1) == hashes,
                "different mean statistics or projected cells"
            );
            println!(
                "{build} round {round} {:?}: fit {:.3} ms, transform {:.3} ms, max error {:.3e}",
                job.layout, trial.fit.median_ms, trial.transform.median_ms, trial.max_abs_error
            );
            Ok(())
        },
    )
}
