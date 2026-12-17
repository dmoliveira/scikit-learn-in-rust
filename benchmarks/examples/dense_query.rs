//! Query an already fitted vocabulary. Check the retained dense bytes
//! against the same model's CSR output and an independent fit after timing.
use anyhow::{Result, ensure};
use clap::Parser;
use pyo3::{
    prelude::*,
    types::{PyBytes, PyDict, PyList},
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use sklearn_bench::{Phase, binding, builds, measure};
use std::{collections::BTreeMap, path::PathBuf};

#[path = "vocabulary_binding/corpus.rs"]
mod corpus;
mod paired;
use corpus::{QUERY, SEED, TERMS, TRAIN, documents};

const ABSENT_WIDTH: usize = 8192;
const ABSENT_ROWS: usize = 2048;

#[derive(Parser)]
struct Args {
    /// Installed _native extension beside its own _vocabulary.py.
    #[arg(long)]
    extension: PathBuf,
    /// Stress zero-page residency with a 128 MiB result and no known terms.
    #[arg(long)]
    all_absent: bool,
    #[command(flatten)]
    pairs: paired::Options,
}

#[derive(Serialize, Deserialize, Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
#[serde(rename_all = "snake_case")]
enum Output {
    CountI64,
    CountF64,
    TfidfF64,
}

#[derive(Serialize, Deserialize)]
struct Job {
    output: Output,
    width: usize,
    repeats: usize,
}

#[derive(Serialize, Deserialize, Clone, PartialEq)]
struct Evidence {
    inputs_sha256: String,
    vocabulary_sha256: String,
    query_sha256: String,
    csr_sha256: String,
    query_entries: usize,
    max_abs_error: f64,
}

#[derive(Serialize, Deserialize)]
struct Trial {
    transform: Phase,
    extension_sha256: String,
    wrapper_sha256: String,
    shared_modules_sha256: String,
    versions: String,
    #[serde(flatten)]
    evidence: Evidence,
}

fn absent<'py>(py: Python<'py>, train: bool, digest: &mut Sha256) -> Result<Bound<'py, PyList>> {
    let data = PyList::empty(py);
    for i in 0..if train { ABSENT_WIDTH } else { ABSENT_ROWS } {
        let doc = if train {
            format!("word{i}")
        } else if i % 2 == 0 {
            String::new()
        } else {
            "unknown".to_owned()
        };
        digest.update((doc.len() as u64).to_le_bytes());
        digest.update(doc.as_bytes());
        data.append(doc)?;
    }
    Ok(data)
}

fn bytes(array: &Bound<'_, PyAny>, digest: &mut Sha256) -> Result<()> {
    let value = array.call_method0("tobytes")?;
    digest.update(value.cast::<PyBytes>().map_err(PyErr::from)?.as_bytes());
    Ok(())
}

fn compare(a: &Bound<'_, PyAny>, b: &Bound<'_, PyAny>, weighted: bool) -> Result<f64> {
    ensure!(a.getattr("shape")?.eq(b.getattr("shape")?)?);
    ensure!(a.getattr("dtype")?.eq(b.getattr("dtype")?)?);
    if weighted && !a.getattr("size")?.eq(0)? {
        let err = a.sub(b)?.abs()?.call_method0("max")?.extract::<f64>()?;
        ensure!(err <= 1e-13, "different IDF or TF-IDF: {err}");
        Ok(err)
    } else {
        ensure!(
            a.call_method0("tobytes")?.eq(b.call_method0("tobytes")?)?,
            "different bytes"
        );
        Ok(0.)
    }
}

fn worker((extension, expected, job): (PathBuf, String, Job)) -> Result<Trial> {
    binding::with_sibling_module(
        &extension,
        &expected,
        "_vocabulary.py",
        |py, lib, shared_modules_sha256, wrapper_sha256| {
            let np = py.import("numpy")?;
            let versions = format!(
                "CPython {} · NumPy {} · SciPy {} · scikit-learn 1.10.0",
                py.import("platform")?.call_method0("python_version")?,
                np.getattr("__version__")?,
                py.import("scipy")?.getattr("__version__")?,
            );
            let mut input = Sha256::new();
            let mut split = |train| {
                if job.width == ABSENT_WIDTH {
                    absent(py, train, &mut input)
                } else {
                    documents(py, job.width, train, &mut input)
                }
            };
            let train = split(true)?;
            let query = split(false)?;
            let rows = query.len();
            let weighted = job.output == Output::TfidfF64;
            let name = if weighted {
                "TfidfVectorizer"
            } else {
                "CountVectorizer"
            };
            let options = PyDict::new(py);
            if job.output == Output::CountF64 {
                options.set_item("dtype", np.getattr("float64")?)?;
            }
            let model = lib
                .getattr(name)?
                .call((), Some(&options))?
                .call_method1("fit", (&train,))?;
            let (transform, dense) = measure(rows, job.repeats, || {
                Ok(model.call_method1("transform", (&query,))?)
            })?;
            ensure!(dense.getattr("shape")?.eq((rows, job.width))?);
            let dtype = if job.output == Output::CountI64 {
                "int64"
            } else {
                "float64"
            };
            ensure!(dense.getattr("dtype")?.eq(dtype)?);
            ensure!(py.import("sklearn")?.getattr("__version__")?.eq("1.10.0")?);
            let reference = py
                .import("sklearn.feature_extraction.text")?
                .getattr(name)?
                .call((), Some(&options))?
                .call_method1("fit", (&train,))?;
            ensure!(
                model
                    .getattr("vocabulary_")?
                    .eq(reference.getattr("vocabulary_")?)?
            );
            let names = |m: &Bound<'_, PyAny>| {
                m.call_method0("get_feature_names_out")?
                    .extract::<Vec<String>>()
            };
            let terms = names(&model)?;
            ensure!(terms.len() == job.width && terms == names(&reference)?);
            let mut vocabulary = Sha256::new();
            for term in terms {
                vocabulary.update((term.len() as u64).to_le_bytes());
                vocabulary.update(term.as_bytes());
            }
            let mut max_abs_error = 0_f64;
            if weighted {
                let idf = model.getattr("idf_")?;
                max_abs_error = compare(&idf, &reference.getattr("idf_")?, true)?;
                bytes(&idf, &mut vocabulary)?;
            }
            model.setattr("sparse_output", true)?;
            let sparse = model.call_method1("transform", (&query,))?;
            ensure!(sparse.getattr("has_canonical_format")?.is_truthy()?);
            compare(&dense, &sparse.call_method0("toarray")?, false)?;
            let oracle = reference.call_method1("transform", (&query,))?;
            oracle.call_method0("sort_indices")?;
            if job.width == ABSENT_WIDTH {
                ensure!(oracle.getattr("nnz")?.eq(0)?);
            }
            let mut csr = Sha256::new();
            for key in ["indptr", "indices", "data"] {
                let part = sparse.getattr(key)?;
                max_abs_error = max_abs_error.max(compare(
                    &part,
                    &oracle.getattr(key)?,
                    weighted && key == "data",
                )?);
                bytes(&part, &mut csr)?;
            }
            let mut result = Sha256::new();
            bytes(&dense, &mut result)?;
            Ok(Trial {
                transform,
                extension_sha256: expected.clone(),
                wrapper_sha256,
                shared_modules_sha256,
                versions,
                evidence: Evidence {
                    inputs_sha256: paired::hex(input),
                    vocabulary_sha256: paired::hex(vocabulary),
                    query_sha256: paired::hex(result),
                    csr_sha256: paired::hex(csr),
                    query_entries: oracle.getattr("nnz")?.extract()?,
                    max_abs_error,
                },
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
    let (widths, mut report): (&[usize], _) = if args.all_absent {
        (
            &[ABSENT_WIDTH],
            serde_json::json!({
                "study":"dense-query-absent-v1", "rows":ABSENT_WIDTH, "holdout":ABSENT_ROWS,
                "query":"alternating blank and unknown"
            }),
        )
    } else {
        (
            &[32, 512],
            serde_json::json!({
                "study":"dense-query-v1", "rows":TRAIN, "holdout":QUERY,
                "fields":TERMS, "seeds":[SEED, SEED+1]
            }),
        )
    };
    let mut jobs = Vec::new();
    for output in [Output::CountI64, Output::CountF64, Output::TfidfF64] {
        for &width in widths {
            jobs.push(Job {
                output,
                width,
                repeats: args.pairs.repeats.get(),
            });
        }
    }
    let sources = Sha256::new()
        .chain_update(include_bytes!("dense_query.rs"))
        .chain_update(include_bytes!("vocabulary_binding/corpus.rs"))
        .chain_update(include_bytes!("paired/mod.rs"))
        .chain_update(include_bytes!("../src/binding.rs"))
        .chain_update(include_bytes!("../src/builds.rs"))
        .chain_update(include_bytes!("../src/lib.rs"));
    let mut common = None;
    let mut wrappers = BTreeMap::new();
    let mut cases = BTreeMap::new();
    let mut inputs = BTreeMap::new();
    report["host"] = serde_json::json!(builds::system()?);
    report["runner_sources_sha256"] = serde_json::json!(paired::hex(sources));
    args.pairs
        .run(&jobs, report, |build, round, job, t: &Trial| {
            let shared = (t.shared_modules_sha256.clone(), t.versions.clone());
            ensure!(
                common.get_or_insert_with(|| shared.clone()) == &shared,
                "different environment"
            );
            let wrapper = wrappers
                .entry(build.to_owned())
                .or_insert_with(|| t.wrapper_sha256.clone());
            ensure!(
                wrapper == &t.wrapper_sha256,
                "wrapper changed within a build"
            );
            let input = inputs
                .entry(job.width)
                .or_insert_with(|| t.evidence.inputs_sha256.clone());
            ensure!(input == &t.evidence.inputs_sha256, "different documents");
            let evidence = cases
                .entry((job.output, job.width))
                .or_insert_with(|| t.evidence.clone());
            ensure!(
                evidence == &t.evidence,
                "different vocabulary, output or coordinates"
            );
            println!(
                "{build} round {round} {:?} width {}: {:.3} ms, {:.2} MiB extra, error {:e}",
                job.output,
                job.width,
                t.transform.median_ms,
                t.transform.extra_mib,
                t.evidence.max_abs_error
            );
            Ok(())
        })
}
