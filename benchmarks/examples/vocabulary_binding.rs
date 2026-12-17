//! Same frozen driver and documents for two installed text implementations.
//! Each worker measures only one operation. Import the oracle afterwards.
use anyhow::{Result, ensure};
use clap::Parser;
use pyo3::{
    prelude::*,
    types::{PyBytes, PyDict},
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use sklearn_bench::{Phase, binding, builds, measure};
use std::{collections::BTreeMap, path::PathBuf};

#[path = "vocabulary_binding/corpus.rs"]
mod corpus;
mod paired;
use corpus::{QUERY, SEED, TERMS, TRAIN, documents};

#[derive(Parser)]
struct Args {
    /// Installed _native library beside its matching feature_extraction.py.
    #[arg(long)]
    extension: PathBuf,
    #[command(flatten)]
    pairs: paired::Options,
}

#[derive(Serialize, Deserialize, Clone, Copy, Debug)]
#[serde(rename_all = "snake_case")]
enum Operation {
    Fit,
    FitTransform,
    Transform,
}

#[derive(Serialize, Deserialize)]
struct Job {
    estimator: String,
    operation: Operation,
    width: usize,
    sparse: bool,
    repeats: usize,
}

#[derive(Serialize, Deserialize, Clone, PartialEq)]
struct Evidence {
    outputs_sha256: String,
    train_entries: usize,
    query_entries: usize,
    max_abs_error: f64,
}

#[derive(Serialize, Deserialize)]
struct Trial {
    call: Phase,
    wrapper_sha256: String,
    shared_modules_sha256: String,
    inputs_sha256: String,
    versions: String,
    #[serde(flatten)]
    evidence: Evidence,
}

fn verify(
    job: &Job,
    model: &Bound<'_, PyAny>,
    reference: &Bound<'_, PyAny>,
    train: (&Bound<'_, PyAny>, &Bound<'_, PyAny>),
    query: (&Bound<'_, PyAny>, &Bound<'_, PyAny>),
) -> Result<Evidence> {
    let mut digest = Sha256::new();
    let terms = |m: &Bound<'_, PyAny>| {
        m.call_method0("get_feature_names_out")?
            .extract::<Vec<String>>()
    };
    let names = terms(model)?;
    ensure!(names.len() == job.width && names == terms(reference)?);
    ensure!(
        model
            .getattr("vocabulary_")?
            .eq(reference.getattr("vocabulary_")?)?
    );
    for term in names {
        digest.update((term.len() as u64).to_le_bytes());
        digest.update(term.as_bytes());
    }
    let weighted = job.estimator == "TfidfVectorizer";
    let mut max_abs_error = 0_f64;
    let mut check = |a: &Bound<'_, PyAny>, b: &Bound<'_, PyAny>, exact: bool| -> Result<()> {
        ensure!(a.getattr("shape")?.eq(b.getattr("shape")?)?);
        ensure!(a.getattr("dtype")?.eq(b.getattr("dtype")?)?);
        let bytes = a.call_method0("tobytes")?;
        digest.update(bytes.cast::<PyBytes>().map_err(PyErr::from)?.as_bytes());
        if exact {
            ensure!(
                bytes.eq(b.call_method0("tobytes")?)?,
                "different counts or positions"
            );
        } else {
            let error = a.sub(b)?.abs()?.call_method0("max")?.extract::<f64>()?;
            // An absolute bound alone is at least as strict as also allowing
            // a relative tolerance of 1e-13.
            ensure!(error <= 1e-13, "TF-IDF differs by {error}");
            max_abs_error = max_abs_error.max(error);
        }
        Ok(())
    };
    if weighted {
        check(&model.getattr("idf_")?, &reference.getattr("idf_")?, false)?;
    }
    for (rows, (actual, expected)) in [(TRAIN, train), (QUERY, query)] {
        ensure!(actual.getattr("shape")?.eq((rows, job.width))?);
        ensure!(actual.getattr("dtype")?.eq("float64")?);
        if job.sparse {
            ensure!(actual.getattr("format")?.eq("csr")?);
            ensure!(actual.getattr("has_canonical_format")?.is_truthy()?);
            expected.call_method0("sort_indices")?;
            for field in ["indptr", "indices", "data"] {
                check(
                    &actual.getattr(field)?,
                    &expected.getattr(field)?,
                    field != "data" || !weighted,
                )?;
            }
        } else {
            check(actual, &expected.call_method0("toarray")?, !weighted)?;
        }
    }
    Ok(Evidence {
        outputs_sha256: paired::hex(digest),
        train_entries: train.1.getattr("nnz")?.extract()?,
        query_entries: query.1.getattr("nnz")?.extract()?,
        max_abs_error,
    })
}

fn worker((extension, expected, job): (PathBuf, String, Job)) -> Result<Trial> {
    binding::with_sibling_module(
        &extension,
        &expected,
        "feature_extraction.py",
        |py, lib, shared_modules_sha256, wrapper_sha256| {
            let np = py.import("numpy")?;
            let versions = format!(
                "CPython {} · NumPy {} · SciPy {} · scikit-learn 1.10.0",
                py.import("platform")?.call_method0("python_version")?,
                np.getattr("__version__")?,
                py.import("scipy")?.getattr("__version__")?,
            );
            if job.sparse {
                py.import("scipy.sparse")?;
            }
            let mut digest = Sha256::new();
            let train = documents(py, job.width, true, &mut digest)?;
            let query = documents(py, job.width, false, &mut digest)?;
            let class = lib.getattr(&job.estimator)?;
            let options = PyDict::new(py);
            options.set_item("sparse_output", job.sparse)?;
            // The earlier wheel only supports float64 and has no dtype option.
            if class
                .call0()?
                .call_method0("get_params")?
                .contains("dtype")?
            {
                options.set_item("dtype", np.getattr("float64")?)?;
            }
            let fresh = || class.call((), Some(&options));
            let fit = || Ok(fresh()?.call_method1("fit", (&train,))?);
            let (call, model, x, q) = match job.operation {
                Operation::Fit => {
                    let (phase, model) = measure(TRAIN, job.repeats, fit)?;
                    (phase, model, None, None)
                }
                Operation::FitTransform => {
                    let (phase, (model, x)) = measure(TRAIN, job.repeats, || {
                        let model = fresh()?;
                        let x = model.call_method1("fit_transform", (&train,))?;
                        Ok((model, x))
                    })?;
                    (phase, model, Some(x), None)
                }
                Operation::Transform => {
                    let model = fit()?;
                    let (phase, q) = measure(QUERY, job.repeats, || {
                        Ok(model.call_method1("transform", (&query,))?)
                    })?;
                    (phase, model, None, Some(q))
                }
            };
            // Also check the untimed split. Each operation must produce the
            // same training columns and query values in all fresh processes.
            let x = match x {
                Some(x) => x,
                None => model.call_method1("transform", (&train,))?,
            };
            let q = match q {
                Some(q) => q,
                None => model.call_method1("transform", (&query,))?,
            };
            ensure!(py.import("sklearn")?.getattr("__version__")?.eq("1.10.0")?);
            options.del_item("sparse_output")?;
            options.set_item("dtype", np.getattr("float64")?)?;
            let reference = py
                .import("sklearn.feature_extraction.text")?
                .getattr(&job.estimator)?
                .call((), Some(&options))?;
            let xr = reference.call_method1("fit_transform", (&train,))?;
            let qr = reference.call_method1("transform", (&query,))?;
            Ok(Trial {
                call,
                wrapper_sha256,
                shared_modules_sha256,
                inputs_sha256: paired::hex(digest),
                versions,
                evidence: verify(&job, &model, &reference, (&x, &xr), (&q, &qr))?,
            })
        },
    )
}

fn main() -> Result<()> {
    if paired::worker(worker)? {
        return Ok(());
    }
    let mut args = Args::parse();
    args.pairs.extension = Some(args.extension);
    let mut jobs = Vec::new();
    for estimator in ["CountVectorizer", "TfidfVectorizer"] {
        for (width, sparse) in [(32, false), (16_384, true)] {
            for operation in [
                Operation::Fit,
                Operation::FitTransform,
                Operation::Transform,
            ] {
                jobs.push(Job {
                    estimator: estimator.to_owned(),
                    operation,
                    width,
                    sparse,
                    repeats: args.pairs.repeats.get(),
                });
            }
        }
    }
    let sources = Sha256::new()
        .chain_update(include_bytes!("vocabulary_binding.rs"))
        .chain_update(include_bytes!("vocabulary_binding/corpus.rs"))
        .chain_update(include_bytes!("paired/mod.rs"))
        .chain_update(include_bytes!("../src/binding.rs"))
        .chain_update(include_bytes!("../src/builds.rs"))
        .chain_update(include_bytes!("../src/lib.rs"));
    let mut common = None;
    let mut inputs = BTreeMap::new();
    let mut wrappers = BTreeMap::new();
    let mut outputs = BTreeMap::new();
    args.pairs.run(
        &jobs,
        serde_json::json!({
            "study":"vocabulary-binding-v1", "host":builds::system()?,
            "rows":TRAIN, "holdout":QUERY, "fields":TERMS, "seeds":[SEED, SEED+1],
            "runner_sources_sha256":paired::hex(sources)
        }),
        |build, round, job, t: &Trial| {
            let shared = (t.shared_modules_sha256.clone(), t.versions.clone());
            ensure!(
                common.get_or_insert_with(|| shared.clone()) == &shared,
                "different environment"
            );
            let input = inputs
                .entry(job.width)
                .or_insert_with(|| t.inputs_sha256.clone());
            ensure!(input == &t.inputs_sha256, "different documents");
            let wrapper = wrappers
                .entry(build.to_owned())
                .or_insert_with(|| t.wrapper_sha256.clone());
            ensure!(
                wrapper == &t.wrapper_sha256,
                "wrapper changed within a build"
            );
            let evidence = outputs
                .entry((job.estimator.clone(), job.width))
                .or_insert_with(|| t.evidence.clone());
            ensure!(
                evidence == &t.evidence,
                "different columns, weights or outputs"
            );
            println!(
                "{build} round {round}, {} width {} {:?}: {:.3} ms, max error {:e}",
                job.estimator, job.width, job.operation, t.call.median_ms, t.evidence.max_abs_error
            );
            Ok(())
        },
    )
}
