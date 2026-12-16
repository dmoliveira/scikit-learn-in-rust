//! Measure CV index lifetimes separately from a complete binding search.
//! The two worker groups share inputs but never share a process or allocator.
use anyhow::{Result, ensure};
use clap::Parser;
use numpy::IntoPyArray;
use pyo3::{prelude::*, types::PyDict};
use rand::{Rng, SeedableRng, rngs::StdRng};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use sklearn_bench::{Phase, binding, builds, measure, measure_passes};
use sklearn_rust::{Matrix, Vector};
use std::{
    collections::BTreeMap,
    hint::black_box,
    path::PathBuf,
    time::{Duration, Instant},
};

#[path = "cv_binding/check.rs"]
mod check;
mod paired;

const WRAPPER: &[u8] = include_bytes!("../../python/sklearn_rust/model_selection.py");
const WIDTH: usize = 4;
const HOLDOUT: usize = 1024;
const SEED: u64 = 227;
const ALPHAS: [f64; 3] = [0.1, 1., 100.];
const GAP: usize = 3;

#[derive(Parser)]
#[command(about = "Compare integer, streamed, retained and gapped folds with the same Ridge.")]
struct Args {
    /// Rust extension used by both frozen wrappers.
    #[arg(long)]
    extension: PathBuf,
    #[arg(long, default_value_t = 2003)]
    rows: usize,
    #[arg(long, default_value_t = 5)]
    folds: usize,
    #[command(flatten)]
    pairs: paired::Options,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
enum Plan {
    Integer,
    KFold,
    Stored,
    Gap,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
enum Pass {
    Splits,
    Search,
}

#[derive(Serialize, Deserialize)]
struct Job {
    plan: Plan,
    pass: Pass,
    rows: usize,
    folds: usize,
    repeats: usize,
    extension: PathBuf,
}

#[derive(Serialize, Deserialize)]
struct Trial {
    #[serde(flatten)]
    phases: BTreeMap<String, Phase>,
    wrapper_sha256: String,
    package_sha256: String,
    versions: String,
    caller_bytes: usize,
    retained_bytes: usize,
    traversal_bytes: usize,
    outcome: check::Outcome,
    detail: check::Detail,
    // Earlier frozen workers exposed only the means on the search model.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    reported_scores_sha256: Option<String>,
}

fn data(rows: usize, seed: u64) -> (Matrix, Vector) {
    let mut rng = StdRng::seed_from_u64(seed);
    let x = Matrix::from_shape_fn((rows, WIDTH), |_| rng.random_range(-1.0..1.0));
    let y = Vector::from_shape_fn(rows, |i| {
        2. + 3. * x[[i, 0]] - x[[i, 2]] + rng.random_range(-0.5..0.5)
    });
    (x, y)
}

struct Study<'py> {
    x: Bound<'py, PyAny>,
    y: Bound<'py, PyAny>,
    ridge: Bound<'py, PyAny>,
    grid: Bound<'py, PyAny>,
    prepare: Bound<'py, PyAny>,
    source: Bound<'py, PyAny>,
    streaming: bool,
}

impl<'py> Study<'py> {
    fn new(
        py: Python<'py>,
        lib: &Bound<'py, PyModule>,
        job: &Job,
        x: Matrix,
        y: Vector,
    ) -> Result<Self> {
        // Equalize imports, including for integer CV. The stored list belongs
        // to the caller and is live before either memory pass begins.
        let cv = py.import("sklearn.model_selection")?;
        let x = x.into_pyarray(py).into_any();
        let source = match job.plan {
            Plan::Integer => job.folds.into_pyobject(py)?.into_any(),
            Plan::KFold => cv.getattr("KFold")?.call1((job.folds,))?,
            Plan::Stored => {
                let splits = cv
                    .getattr("KFold")?
                    .call1((job.folds,))?
                    .call_method1("split", (&x,))?;
                py.import("builtins")?.call_method1("list", (splits,))?
            }
            Plan::Gap => {
                let opts = PyDict::new(py);
                opts.set_item("gap", GAP)?;
                cv.getattr("TimeSeriesSplit")?
                    .call((job.folds,), Some(&opts))?
            }
        };
        Ok(Self {
            x,
            y: y.into_pyarray(py).into_any(),
            ridge: lib.getattr("Ridge")?,
            grid: lib.getattr("GridSearchCV")?,
            prepare: py
                .import("sklearn_rust.model_selection")?
                .getattr("_cv_splits")?,
            source,
            streaming: matches!(job.plan, Plan::KFold | Plan::Gap),
        })
    }

    fn cv(&self) -> PyResult<Bound<'py, PyAny>> {
        if self.streaming {
            self.source.call_method1("split", (&self.x,))
        } else {
            Ok(self.source.clone())
        }
    }

    fn plan(&self) -> Result<Bound<'py, PyAny>> {
        Ok(self.prepare.call1((self.cv()?, &self.x, &self.y))?)
    }

    fn splits(&self, job: &Job, phases: &mut BTreeMap<String, Phase>) -> Result<Measurement<'py>> {
        let (prepare, plan) = measure(job.rows, job.repeats, || self.plan())?;
        phases.insert("prepare".into(), prepare);
        for (name, copy) in [("iterate", false), ("gather", true)] {
            let (phase, ()) = measure(job.rows, job.repeats, || {
                for pair in plan.try_iter()? {
                    let pair = pair?;
                    for side in 0..2 {
                        let indices = pair.get_item(side)?;
                        if copy {
                            black_box((self.x.get_item(&indices)?, self.y.get_item(&indices)?));
                        } else {
                            black_box(indices);
                        }
                    }
                }
                Ok(())
            })?;
            phases.insert(name.into(), phase);
        }

        // The clock covers only Ridge.fit on gathered training rows. Check
        // every score outside the clock, on the final timed models.
        let (fit, scores) = measure_passes(job.rows, job.repeats, |last| {
            let mut elapsed = Duration::ZERO;
            let mut scores = Vec::new();
            for alpha in ALPHAS {
                for pair in plan.try_iter()? {
                    let pair = pair?;
                    let train = pair.get_item(0)?;
                    let a = self.x.get_item(&train)?;
                    let b = self.y.get_item(&train)?;
                    let model = self.ridge.call1((alpha,))?;
                    let start = Instant::now();
                    model.call_method1("fit", (&a, &b))?;
                    elapsed += start.elapsed();
                    if last {
                        let test = pair.get_item(1)?;
                        let validation = (self.x.get_item(&test)?, self.y.get_item(&test)?);
                        scores.push(model.call_method1("score", validation)?.extract::<f64>()?);
                    }
                }
            }
            Ok((elapsed, scores))
        })?;
        phases.insert("fold_fits".into(), fit);
        let (means, alpha, detail) = check::scores(self.x.py(), scores, job.folds)?;
        Ok(Measurement {
            plan,
            means,
            alpha,
            detail,
            reported_scores_sha256: None,
        })
    }

    fn search(&self, job: &Job, phases: &mut BTreeMap<String, Phase>) -> Result<Measurement<'py>> {
        let py = self.x.py();
        let grid = PyDict::new(py);
        grid.set_item("alpha", ALPHAS.to_vec())?;
        let opts = PyDict::new(py);
        let (search, model) = measure(job.rows, job.repeats, || {
            opts.set_item("cv", self.cv()?)?;
            let model = self.grid.call((self.ridge.call0()?, &grid), Some(&opts))?;
            Ok(model.call_method1("fit", (&self.x, &self.y))?)
        })?;
        phases.insert("search".into(), search);
        let means = model
            .getattr("cv_results_")?
            .get_item("mean_test_score")?
            .extract()?;
        let alpha: f64 = model
            .getattr("best_params_")?
            .get_item("alpha")?
            .extract()?;
        let (refit, line) = measure(job.rows, job.repeats, || {
            Ok(self
                .ridge
                .call1((alpha,))?
                .call_method1("fit", (&self.x, &self.y))?)
        })?;
        phases.insert("refit".into(), refit);
        let detail = check::held_out(&self.y, &model, &line)?;
        // Never place a second materialized split plan under the search sampler.
        Ok(Measurement {
            plan: self.plan()?,
            means,
            alpha,
            detail,
            reported_scores_sha256: Some(check::reported_scores(&model, job.folds, alpha)?),
        })
    }
}

struct Measurement<'py> {
    plan: Bound<'py, PyAny>,
    means: Vec<f64>,
    alpha: f64,
    detail: check::Detail,
    reported_scores_sha256: Option<String>,
}

fn worker(job: Job) -> Result<Trial> {
    binding::with_module(
        &job.extension,
        "model_selection.py",
        WRAPPER,
        |py, lib, package_sha256| {
            let (x, y) = data(job.rows, SEED);
            let input_sha256 = builds::hash_values(x.iter().chain(&y).copied());
            let study = Study::new(py, &lib, &job, x, y)?;
            let mut phases = BTreeMap::new();
            let result = match job.pass {
                Pass::Splits => study.splits(&job, &mut phases)?,
                Pass::Search => study.search(&job, &mut phases)?,
            };
            let (indices_sha256, traversal_bytes) = check::indices(&job, &result.plan)?;
            let retained_bytes = check::retained(&result.plan)?;
            let caller_bytes = if job.plan == Plan::Stored {
                check::retained(&study.source)?
            } else {
                0
            };
            ensure!(job.plan == Plan::Integer || retained_bytes == traversal_bytes);
            ensure!(job.plan != Plan::Stored || caller_bytes == traversal_bytes);
            Ok(Trial {
                phases,
                wrapper_sha256: paired::hex(Sha256::new().chain_update(WRAPPER)),
                package_sha256,
                versions: check::versions(py)?,
                caller_bytes,
                retained_bytes,
                traversal_bytes,
                outcome: check::Outcome {
                    input_sha256,
                    indices_sha256,
                    means: result.means,
                    alpha: result.alpha,
                },
                detail: result.detail,
                reported_scores_sha256: result.reported_scores_sha256,
            })
        },
    )
}

fn main() -> Result<()> {
    if paired::worker(worker)? {
        return Ok(());
    }
    let args = Args::parse();
    ensure!(
        (101..=500_000).contains(&args.rows),
        "expected 101–500000 rows"
    );
    ensure!(
        (2..=32).contains(&args.folds) && args.rows / (args.folds + 1) >= 8,
        "need 2–32 folds with at least eight rows per time block"
    );
    let mut jobs = Vec::new();
    for plan in [Plan::Integer, Plan::KFold, Plan::Stored, Plan::Gap] {
        for pass in [Pass::Splits, Pass::Search] {
            jobs.push(Job {
                plan,
                pass,
                rows: args.rows,
                folds: args.folds,
                repeats: args.pairs.repeats.get(),
                extension: args.extension.clone(),
            });
        }
    }
    let mut checks = check::Controls::default();
    args.pairs.run(
        &jobs,
        serde_json::json!({"system": builds::system()?, "seeds": [SEED, SEED+1], "holdout": HOLDOUT,
            "width": WIDTH, "alphas": ALPHAS, "gap": GAP, "blas_threads": 1}),
        |build, round, job, result| checks.record(build, round, job, result),
    )
}
