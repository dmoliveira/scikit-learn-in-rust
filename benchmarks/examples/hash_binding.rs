//! Compare numeric dictionaries or raw documents across two wheel builds.
//! Each extension travels with its own feature_extraction.py. Only the
//! final transform is retained for comparison against scikit-learn.
use anyhow::{Result, ensure};
use clap::Parser;
use pyo3::{
    prelude::*,
    types::{PyBytes, PyDict, PyList, PyString},
};
use rand::{Rng, SeedableRng, rngs::StdRng};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use sklearn_bench::{Phase, binding, builds, measure};
use std::{collections::BTreeMap, path::PathBuf};

mod paired;

const SEED: u64 = 539;
const TEXT_SEED: u64 = 546;
const ROWS: usize = 65_537;
const FIELDS: usize = 8;
const TERMS: usize = 16;

#[derive(Parser)]
struct Args {
    /// Installed _native library beside the matching feature_extraction.py.
    /// Supply the corresponding earlier library via --baseline.
    #[arg(long)]
    extension: PathBuf,
    /// Hash mixed and repeated words instead of numeric mappings.
    #[arg(long)]
    documents: bool,
    #[command(flatten)]
    pairs: paired::Options,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
enum Corpus {
    Dictionaries,
    Mixed,
    Repeated,
}

#[derive(Serialize, Deserialize)]
struct Job {
    corpus: Corpus,
    width: usize,
    sparse: bool,
    repeats: usize,
}

#[derive(Serialize, Deserialize)]
struct Trial {
    transform: Phase,
    wrapper_sha256: String,
    shared_modules_sha256: String,
    inputs_sha256: String,
    outputs_sha256: String,
    versions: String,
    entries: usize,
}

fn records(py: Python<'_>) -> Result<(Bound<'_, PyList>, String)> {
    let mut rng = StdRng::seed_from_u64(SEED);
    let mut digest = Sha256::new();
    let names = (0..FIELDS * 1024)
        .map(|j| PyString::new(py, &format!("sensor-{j:04}")))
        .collect::<Vec<_>>();
    let data = PyList::empty(py);
    for i in 0..ROWS {
        let row = PyDict::new(py);
        digest.update(i.to_le_bytes());
        if i % 17 != 0 {
            // Distinct magnitudes ensure exact sums with no cancellation:
            // older builds dropped stored zeros after a collision.
            for field in 0..FIELDS {
                let key = &names[field * 1024 + rng.random_range(0..1024)];
                let value = (1 << field) as f64;
                row.set_item(key, value)?;
                digest.update(key.to_str()?.as_bytes());
                digest.update(value.to_le_bytes());
            }
        }
        data.append(row)?;
    }
    Ok((data, paired::hex(digest)))
}

fn documents(py: Python<'_>, repeated: bool) -> Result<(Bound<'_, PyList>, String)> {
    let mut rng = StdRng::seed_from_u64(TEXT_SEED);
    let mut digest = Sha256::new();
    // Three base-26 letters give 17,576 suffixes. Use disjoint blocks
    // to guarantee 16 distinct words without rejecting hash collisions.
    let letter = |j: usize| char::from(b'a' + (j % 26) as u8);
    let terms = (0..TERMS * 1024)
        .map(|j| format!("word{}{}{}", letter(j / 676), letter(j / 26), letter(j)))
        .collect::<Vec<_>>();
    let data = PyList::empty(py);
    let mut doc = String::new();
    for i in 0..ROWS {
        doc.clear();
        if i % 17 != 0 {
            let first = rng.random_range(0..1024);
            doc.push_str(&terms[first]);
            for j in 1..TERMS {
                let next = j * 1024 + rng.random_range(0..1024);
                doc.push(' ');
                doc.push_str(&terms[if repeated { first } else { next }]);
            }
        }
        digest.update((doc.len() as u64).to_le_bytes());
        digest.update(doc.as_bytes());
        data.append(&doc)?;
    }
    Ok((data, paired::hex(digest)))
}

fn check(actual: &Bound<'_, PyAny>, reference: &Bound<'_, PyAny>, job: &Job) -> Result<String> {
    let mut digest = Sha256::new();
    let mut compare = |a: &Bound<'_, PyAny>, b: &Bound<'_, PyAny>| -> Result<()> {
        ensure!(a.getattr("shape")?.eq(b.getattr("shape")?)?);
        ensure!(a.getattr("dtype")?.eq(b.getattr("dtype")?)?);
        let bytes = a.call_method0("tobytes")?;
        ensure!(
            bytes.eq(b.call_method0("tobytes")?)?,
            "different array bytes"
        );
        digest.update(bytes.cast::<PyBytes>().map_err(PyErr::from)?.as_bytes());
        Ok(())
    };
    ensure!(actual.getattr("shape")?.eq((ROWS, job.width))?);
    if job.sparse {
        ensure!(actual.getattr("format")?.eq("csr")?);
        for key in ["indptr", "indices", "data"] {
            compare(&actual.getattr(key)?, &reference.getattr(key)?)?;
        }
    } else {
        compare(actual, &reference.call_method0("toarray")?)?;
    }
    Ok(paired::hex(digest))
}

fn worker((extension, expected, job): (PathBuf, String, Job)) -> Result<Trial> {
    binding::with_sibling_module(
        &extension,
        &expected,
        "feature_extraction.py",
        |py, lib, shared_modules_sha256, wrapper_sha256| {
            let versions = format!(
                "CPython {} · NumPy {} · SciPy {} · scikit-learn 1.10.0",
                py.import("platform")?.call_method0("python_version")?,
                py.import("numpy")?.getattr("__version__")?,
                py.import("scipy")?.getattr("__version__")?,
            );
            if job.sparse {
                py.import("scipy.sparse")?;
            }
            let (module, class, (data, inputs_sha256)) = match job.corpus {
                Corpus::Dictionaries => {
                    ("sklearn.feature_extraction", "FeatureHasher", records(py)?)
                }
                corpus => (
                    "sklearn.feature_extraction.text",
                    "HashingVectorizer",
                    documents(py, corpus == Corpus::Repeated)?,
                ),
            };
            let options = PyDict::new(py);
            options.set_item("n_features", job.width)?;
            options.set_item("sparse_output", job.sparse)?;
            let model = lib.getattr(class)?.call((), Some(&options))?;
            let (transform, actual) = measure(ROWS, job.repeats, || {
                Ok(model.call_method1("transform", (&data,))?)
            })?;
            // Import and run the independent oracle after the memory and
            // timing passes, even for a one-build repeatability control.
            ensure!(py.import("sklearn")?.getattr("__version__")?.eq("1.10.0")?);
            options.del_item("sparse_output")?;
            let reference = py
                .import(module)?
                .getattr(class)?
                .call((), Some(&options))?
                .call_method1("transform", (&data,))?;
            Ok(Trial {
                transform,
                wrapper_sha256,
                shared_modules_sha256,
                inputs_sha256,
                outputs_sha256: check(&actual, &reference, &job)?,
                versions,
                entries: reference.getattr("nnz")?.extract()?,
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
    let (study, fields, seed, corpus) = if args.documents {
        ("hash-documents-v1", TERMS, TEXT_SEED, Corpus::Mixed)
    } else {
        ("hash-binding-v1", FIELDS, SEED, Corpus::Dictionaries)
    };
    let job = |corpus, width, sparse| Job {
        corpus,
        width,
        sparse,
        repeats: args.pairs.repeats.get(),
    };
    let mut jobs = vec![job(corpus, 16, false), job(corpus, 1 << 20, true)];
    if args.documents {
        jobs.push(job(Corpus::Repeated, 1 << 20, true));
    }
    let sources = Sha256::new()
        .chain_update(include_bytes!("hash_binding.rs"))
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
            "study":study, "host":builds::system()?, "rows":ROWS,
            "fields":fields, "seed":seed, "runner_sources_sha256":paired::hex(sources)
        }),
        |build, round, job, t: &Trial| {
            let shared = (t.shared_modules_sha256.clone(), t.versions.clone());
            ensure!(
                common.get_or_insert_with(|| shared.clone()) == &shared,
                "different environment"
            );
            ensure!(
                inputs
                    .entry(job.corpus)
                    .or_insert_with(|| t.inputs_sha256.clone())
                    == &t.inputs_sha256,
                "different inputs for {:?}",
                job.corpus
            );
            let wrapper = wrappers
                .entry(build.to_owned())
                .or_insert_with(|| t.wrapper_sha256.clone());
            ensure!(
                wrapper == &t.wrapper_sha256,
                "wrapper changed within a build"
            );
            let output = (t.outputs_sha256.clone(), t.entries);
            ensure!(
                outputs
                    .entry((job.corpus, job.width))
                    .or_insert_with(|| output.clone())
                    == &output,
                "different outputs"
            );
            println!(
                "{build} round {round}, {:?} width {}: {:.3} ms, {} stored entries",
                job.corpus, job.width, t.transform.median_ms, t.entries
            );
            Ok(())
        },
    )
}
