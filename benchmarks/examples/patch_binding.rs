//! Compare only the shared single-image API. Batch and sampling correctness
//! are checked separately in patch_reference, without timing an emulation.
use anyhow::{Result, ensure};
use clap::Parser;
use numpy::{PyReadonlyArray2, PyReadonlyArray3};
use pyo3::{prelude::*, types::PyDict};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use sklearn_bench::{Phase, binding, builds, measure};
use std::{collections::BTreeMap, path::PathBuf};

mod paired;

const HEIGHT: usize = 256;
const WIDTH: usize = 320;

#[derive(Parser)]
struct Args {
    /// Installed _native library beside its matching feature_extraction.py.
    #[arg(long)]
    extension: PathBuf,
    #[command(flatten)]
    pairs: paired::Options,
}

#[derive(Serialize, Deserialize)]
struct Job {
    side: usize,
    reverse_columns: bool,
    repeats: usize,
}

#[derive(Serialize, Deserialize, PartialEq, Clone)]
struct Evidence {
    input_sha256: String,
    output_sha256: String,
    patches: usize,
}

#[derive(Serialize, Deserialize)]
struct Trial {
    transform: Phase,
    wrapper_sha256: String,
    shared_modules_sha256: String,
    versions: String,
    #[serde(flatten)]
    evidence: Evidence,
}

fn worker((extension, expected, job): (PathBuf, String, Job)) -> Result<Trial> {
    binding::with_sibling_module(
        &extension,
        &expected,
        "feature_extraction.py",
        |py, lib, shared_modules_sha256, wrapper_sha256| {
            let np = py.import("numpy")?;
            let mut image = np
                .call_method1("arange", ((HEIGHT * WIDTH) as f64,))?
                .call_method1("reshape", (HEIGHT, WIDTH))?;
            if job.reverse_columns {
                image = np.call_method1("fliplr", (&image,))?;
            }
            let input = image
                .extract::<PyReadonlyArray2<'_, f64>>()
                .map_err(PyErr::from)?;
            ensure!(input.as_array().strides()[1] == if job.reverse_columns { -1 } else { 1 });
            let input_sha256 = builds::hash_values(input.as_array().iter().copied());
            drop(input);

            let side = job.side;
            let patches = (HEIGHT - side + 1) * (WIDTH - side + 1);
            let opts = PyDict::new(py);
            opts.set_item("patch_size", (side, side))?;
            let model = lib.getattr("PatchExtractor")?.call((), Some(&opts))?;
            let (transform, actual) = measure(patches, job.repeats, || {
                Ok(model.call_method1("transform", (&image,))?)
            })?;
            // Do not let the oracle's imports or patch buffers affect RSS.
            ensure!(py.import("sklearn")?.getattr("__version__")?.eq("1.10.0")?);
            let batch = np.call_method1("expand_dims", (&image, 0))?;
            let reference = py
                .import("sklearn.feature_extraction.image")?
                .getattr("PatchExtractor")?
                .call((), Some(&opts))?
                .call_method1("transform", (&batch,))?;
            let actual = actual
                .extract::<PyReadonlyArray2<'_, f64>>()
                .map_err(PyErr::from)?;
            let reference = reference
                .extract::<PyReadonlyArray3<'_, f64>>()
                .map_err(PyErr::from)?;
            ensure!(actual.as_array().dim() == (patches, side * side));
            ensure!(reference.as_array().dim() == (patches, side, side));
            let pixels = actual.as_slice()?;
            ensure!(
                bytemuck::cast_slice::<_, u8>(pixels)
                    == bytemuck::cast_slice::<_, u8>(reference.as_slice()?),
                "different patch order or pixel values"
            );
            let output_sha256 = builds::hash_values(pixels.iter().copied());
            Ok(Trial {
                transform,
                wrapper_sha256,
                shared_modules_sha256,
                versions: format!(
                    "CPython {} · NumPy {} · SciPy {} · scikit-learn 1.10.0",
                    py.import("platform")?.call_method0("python_version")?,
                    np.getattr("__version__")?,
                    py.import("scipy")?.getattr("__version__")?,
                ),
                evidence: Evidence {
                    input_sha256,
                    output_sha256,
                    patches,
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
    let mut jobs = Vec::new();
    for side in [3, 8] {
        for reverse_columns in [false, true] {
            jobs.push(Job {
                side,
                reverse_columns,
                repeats: args.pairs.repeats.get(),
            });
        }
    }
    let sources = Sha256::new()
        .chain_update(include_bytes!("patch_binding.rs"))
        .chain_update(include_bytes!("paired/mod.rs"))
        .chain_update(include_bytes!("../src/binding.rs"))
        .chain_update(include_bytes!("../src/builds.rs"))
        .chain_update(include_bytes!("../src/lib.rs"));
    let mut common = None;
    let mut wrappers = BTreeMap::new();
    let mut cases = BTreeMap::new();
    args.pairs.run(
        &jobs,
        serde_json::json!({
            "study":"patch-binding-v1", "host":builds::system()?,
            "image":[HEIGHT, WIDTH], "pixel":"row * width + column", "dtype":"float64",
            "runner_sources_sha256":paired::hex(sources)
        }),
        |build, round, job, t: &Trial| {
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
            let evidence = cases
                .entry((job.side, job.reverse_columns))
                .or_insert_with(|| t.evidence.clone());
            ensure!(evidence == &t.evidence, "different images or patches");
            println!(
                "{build} round {round}, side {}, reverse {}: {:.3} ms, {} exact patches",
                job.side, job.reverse_columns, t.transform.median_ms, t.evidence.patches
            );
            Ok(())
        },
    )
}
