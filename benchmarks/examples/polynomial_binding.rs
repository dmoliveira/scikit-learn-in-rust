//! Freeze the Python wrapper, not the extension. Separate the cost of
//! expanding held-out rows from explicitly requesting the exponent table.
use anyhow::{Result, ensure};
use clap::Parser;
use numpy::{IntoPyArray, PyReadonlyArray1};
use pyo3::{prelude::*, types::PyDict};
use rand::{Rng, SeedableRng, rngs::StdRng};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use sklearn_bench::{Phase, binding, measure};
use sklearn_rust::Matrix;
use std::{collections::BTreeMap, path::PathBuf};

mod paired;

const WRAPPER: &[u8] = include_bytes!("../../python/sklearn_rust/preprocessing.py");
const HOLDOUT: usize = 16_385;
const SEED: u64 = 238;

#[derive(Parser)]
struct Args {
    #[arg(long)]
    extension: PathBuf,
    #[arg(long, default_value_t = 65_536)]
    rows: usize,
    #[command(flatten)]
    pairs: paired::Options,
}

#[derive(Serialize, Deserialize)]
struct Job {
    rows: usize,
    width: usize,
    sparse: bool,
    repeats: usize,
    extension: PathBuf,
}

#[derive(Serialize, Deserialize)]
struct Trial {
    fit: Phase,
    transform: Phase,
    read_powers: Phase,
    retained_bytes: usize,
    table_bytes: usize,
    inputs_sha256: String,
    outputs_sha256: String,
    wrapper_sha256: String,
    package_sha256: String,
    reference_versions: BTreeMap<String, String>,
}

fn data<'py>(py: Python<'py>, job: &Job, train: bool) -> Result<Bound<'py, PyAny>> {
    let mut rng = StdRng::seed_from_u64(SEED + u64::from(!train));
    let rows = if train { job.rows } else { HOLDOUT };
    let width = job.width;
    if !job.sparse {
        let x = Matrix::from_shape_fn((rows, width), |_| rng.random_range(-64..=64) as f64 / 8.);
        return Ok(x.into_pyarray(py).into_any());
    }
    let (mut offsets, mut columns, mut values) = (vec![0_i32], Vec::new(), Vec::new());
    for i in 0..rows {
        // Only queries can activate the last column. Every 17th query
        // is empty and should expand to the bias alone.
        if train || i % 17 != 0 {
            let a = rng.random_range(0..width / 2);
            let b = rng.random_range(width / 2..width - usize::from(train));
            columns.extend([a as i32, b as i32]);
            values.push(rng.random_range(1..=64) as f64 / 8.);
            values.push(rng.random_range(-64..0) as f64 / 8.);
        }
        offsets.push(columns.len() as i32);
    }
    let parts = (
        values.into_pyarray(py),
        columns.into_pyarray(py),
        offsets.into_pyarray(py),
    );
    Ok(py
        .import("scipy.sparse")?
        .call_method1("csr_matrix", (parts, (rows, width)))?)
}

// Hash contiguous arrays without copying the large exponent table.
fn fingerprint(digest: &mut Sha256, array: &Bound<'_, PyAny>) -> Result<()> {
    let bytes = array.call_method0("ravel")?.call_method1("view", ("u1",))?;
    let bytes: PyReadonlyArray1<'_, u8> = bytes.extract().map_err(PyErr::from)?;
    let bytes = bytes.as_slice()?;
    digest.update(bytes.len().to_le_bytes());
    digest.update(bytes);
    Ok(())
}

fn parts<'py>(array: &Bound<'py, PyAny>, sparse: bool) -> PyResult<Vec<Bound<'py, PyAny>>> {
    if sparse {
        ["indptr", "indices", "data"]
            .map(|key| array.getattr(key))
            .into_iter()
            .collect()
    } else {
        Ok(vec![array.clone()])
    }
}

fn worker(job: Job) -> Result<Trial> {
    binding::with_module(
        &job.extension,
        "preprocessing.py",
        WRAPPER,
        |py, lib, package_sha256| {
            let np = py.import("numpy")?;
            let ndarray = np.getattr("ndarray")?;
            let x = data(py, &job, true)?;
            let q = data(py, &job, false)?;
            let mut inputs = Sha256::new();
            for array in [&x, &q] {
                for part in parts(array, job.sparse)? {
                    fingerprint(&mut inputs, &part)?;
                }
            }
            let class = lib.getattr("PolynomialFeatures")?;
            let (fit, model) = measure(job.rows, job.repeats, || {
                Ok(class.call0()?.call_method1("fit", (&x,))?)
            })?;
            let mut retained_bytes = 0;
            let attrs = model.getattr("__dict__")?;
            for (_, value) in attrs.cast::<PyDict>().map_err(PyErr::from)?.iter() {
                if value.is_instance(&ndarray)? {
                    retained_bytes += value.getattr("nbytes")?.extract::<usize>()?;
                }
            }
            let (transform, z) = measure(HOLDOUT, job.repeats, || {
                Ok(model.call_method1("transform", (&q,))?)
            })?;
            let output_width = (job.width + 1) * (job.width + 2) / 2;
            let (read_powers, table) =
                measure(output_width, job.repeats, || Ok(model.getattr("powers_")?))?;
            let table_bytes = table.getattr("nbytes")?.extract()?;
            ensure!(table_bytes == output_width * job.width * size_of::<usize>());

            // Import the independent reference only after taking all measurements.
            let mut reference_versions = BTreeMap::new();
            for name in ["numpy", "scipy", "sklearn"] {
                let version = py.import(name)?.getattr("__version__")?.extract()?;
                reference_versions.insert(name.to_owned(), version);
            }
            let reference = py
                .import("sklearn.preprocessing")?
                .getattr("PolynomialFeatures")?
                .call0()?
                .call_method1("fit", (&x,))?;
            let expected = reference.call_method1("transform", (&q,))?;
            ensure!(z.getattr("shape")?.eq((HOLDOUT, output_width))?);
            if job.sparse {
                ensure!(z.getattr("format")?.eq("csr")?);
            }
            let mut outputs = Sha256::new();
            let actual = parts(&z, job.sparse)?;
            let control = parts(&expected, job.sparse)?;
            for (a, b) in actual
                .iter()
                .zip(&control)
                .chain([(&table, &reference.getattr("powers_")?)])
            {
                ensure!(
                    np.call_method1("array_equal", (a, b))?.is_truthy()?,
                    "reference disagreement"
                );
                fingerprint(&mut outputs, a)?;
            }
            Ok(Trial {
                fit,
                transform,
                read_powers,
                retained_bytes,
                table_bytes,
                inputs_sha256: paired::hex(inputs),
                outputs_sha256: paired::hex(outputs),
                wrapper_sha256: paired::hex(Sha256::new().chain_update(WRAPPER)),
                package_sha256,
                reference_versions,
            })
        },
    )
}

fn main() -> Result<()> {
    if paired::worker(worker)? {
        return Ok(());
    }
    let args = Args::parse();
    ensure!((1_024..=1_000_000).contains(&args.rows));
    let jobs = [(16, false), (128, true), (256, true)].map(|(width, sparse)| Job {
        rows: args.rows,
        width,
        sparse,
        repeats: args.pairs.repeats.get(),
        extension: args.extension.clone(),
    });
    let mut package = None;
    let mut versions = None;
    let mut wrappers = BTreeMap::new();
    let mut controls = BTreeMap::new();
    args.pairs.run(
        &jobs,
        serde_json::json!({"seeds":[SEED, SEED+1], "holdout":HOLDOUT, "degree":2}),
        |build, round, job, t: &Trial| {
            ensure!(*package.get_or_insert_with(|| t.package_sha256.clone()) == t.package_sha256);
            ensure!(*versions.get_or_insert_with(|| t.reference_versions.clone()) == t.reference_versions);
            let hash = wrappers.entry(build.to_owned()).or_insert_with(|| t.wrapper_sha256.clone());
            ensure!(*hash == t.wrapper_sha256);
            if let (Some(a), Some(b)) = (wrappers.get("baseline"), wrappers.get("current")) {
                ensure!(a != b, "identical polynomial wrappers");
            }
            let evidence = (t.inputs_sha256.clone(), t.outputs_sha256.clone());
            let first = controls.entry(job.width).or_insert_with(|| evidence.clone());
            ensure!(*first == evidence, "inputs or outputs changed");
            println!("{build} round {round}, width {}: fit {:.4} ms, {:.2} MiB peak, {} B retained; transform {:.4} ms; powers {:.6} ms",
                     job.width, t.fit.median_ms, t.fit.peak_mib, t.retained_bytes, t.transform.median_ms, t.read_powers.median_ms);
            Ok(())
        },
    )
}
