//! Measure loading the saved rows, including any tree rebuild. Keep queries
//! out of both memory and timing passes, and compare every held-out edge.
use super::{
    Control, HOLDOUT, Job, Method, PROTOCOL, SEED, Trial, features, model_cycle, trace_drops,
};
use anyhow::{Result, ensure};
use numpy::IntoPyArray;
use pyo3::{prelude::*, types::PyBytes};
use sha2::{Digest, Sha256};
use sklearn_bench::{builds, measure};

pub(super) const K: usize = 5;
// The first two rebuild trees. The last two scan exactly the same prefix
// of rows and have identical holdouts, one on either side of 8 MiB.
pub(super) const SHAPES: [(usize, usize); 4] =
    [(16_384, 4), (16_384, 12), (16_384, 64), (16_385, 64)];

pub(super) fn reload(
    py: Python<'_>,
    lib: Bound<'_, PyModule>,
    rows: usize,
    job: &Job,
    sources_sha256: String,
    versions: String,
) -> Result<Trial> {
    let Method::AfterDrops(n) = job.method else {
        anyhow::bail!("expected --load-after for neighbor indices");
    };
    let x = features(SEED, rows, job.features);
    let q = features(SEED + 2, HOLDOUT, job.features);
    let input_sha256 = builds::hash_values(x.iter().chain(&q).copied());
    let model = lib
        .getattr("NearestNeighbors")?
        .call0()?
        .call_method1("fit", (x.into_pyarray(py),))?;
    ensure!(model.getattr("n_neighbors")?.extract::<usize>()? == K);
    let pickle = py.import("pickle")?;
    let saved = pickle.call_method1("dumps", (&model, PROTOCOL))?;
    let loads = pickle.getattr("loads")?;
    let weakref = py.import("weakref")?.getattr("ref")?;
    let load = || Ok(loads.call1((&saved,))?);
    let trace = trace_drops(n, || model_cycle(load()?, &weakref))?;
    let (copy, other) = measure(1, job.repeats, load)?;

    ensure!(!other.getattr("_model")?.is(model.getattr("_model")?));
    let q = q.into_pyarray(py);
    let query = |index: &Bound<'_, PyAny>| -> Result<_> {
        let edges = index.call_method1("kneighbors", (&q,))?;
        let distances: Vec<Vec<f64>> = edges.get_item(0)?.extract()?;
        let ids: Vec<Vec<usize>> = edges.get_item(1)?.extract()?;
        ensure!(ids.len() == HOLDOUT && distances.len() == HOLDOUT);
        let mut indices = Sha256::new();
        for (row, d) in ids.iter().zip(&distances) {
            ensure!(row.len() == K && d.len() == K && d.is_sorted());
            ensure!(d.iter().all(|v| v.is_finite() && *v >= 0.));
            for &i in row {
                ensure!(i < rows);
                indices.update((i as u64).to_le_bytes());
            }
        }
        Ok((
            builds::hex(indices),
            builds::hash_values(distances.into_iter().flatten()),
        ))
    };
    let result = query(&other)?;
    ensure!(
        result == query(&model)?,
        "reloaded neighbor IDs or distances changed"
    );
    let (indices_sha256, distances_sha256) = result;
    let bytes = saved.cast::<PyBytes>().map_err(PyErr::from)?.as_bytes();
    Ok(Trial {
        copy,
        load_trace: Some(trace),
        sources_sha256,
        versions,
        pickle_bytes: bytes.len(),
        outcome: Control::Neighbors {
            input_sha256,
            indices_sha256,
            distances_sha256,
            pickle_sha256: builds::hex(Sha256::new().chain_update(bytes)),
        },
    })
}
