#![cfg(feature = "reference")]

//! Rebuilding a tree changes search order. Reloading a strided matrix
//! can also switch the wide search from a scalar scan to query panels.
use numpy::ToPyArray;
use pyo3::{prelude::*, types::PyDict};
use rand::{Rng, SeedableRng, rngs::StdRng};
use sklearn_rust::{
    Matrix,
    neighbors::{DistanceMetric, Index, NearestNeighbors},
};

#[test]
#[ignore = "requires the pinned scikit-learn reference environment"]
fn rebuilt_rows_match_brute_force_in_both_search_paths() -> anyhow::Result<()> {
    Python::initialize();
    Python::attach(|py| {
        let class = py
            .import("sklearn.neighbors")?
            .getattr("NearestNeighbors")?;
        let kw = PyDict::new(py);
        kw.set_item("algorithm", "brute")?;
        kw.set_item("n_neighbors", 11)?;
        for (width, metric, name) in [
            (3, DistanceMetric::Euclidean, "euclidean"),
            (33, DistanceMetric::Euclidean, "euclidean"),
            (3, DistanceMetric::Manhattan, "manhattan"),
            (33, DistanceMetric::Manhattan, "manhattan"),
        ] {
            kw.set_item("metric", name)?;
            let mut rng = StdRng::seed_from_u64(326 + width as u64);
            let mut rows = |n| {
                Matrix::from_shape_fn((width, n), |_| rng.random_range(-1.0..1.0)).reversed_axes()
            };
            let x = rows(4_097);
            let q = rows(257);
            let fit = NearestNeighbors::new()
                .with_n_neighbors(11)
                .fit_with_metric(&x, metric)
                .unwrap();
            let saved: Index = serde_json::from_slice(&serde_json::to_vec(&fit)?)?;
            assert_eq!(saved.effective_metric(), metric);
            let edges = saved.kneighbors(Some(&q), None).unwrap();
            assert_eq!(edges, fit.kneighbors(Some(&q), None).unwrap());
            let reference = class
                .call((), Some(&kw))?
                .call_method1("fit", (x.to_pyarray(py),))?;
            let expected = reference.call_method1("kneighbors", (q.to_pyarray(py),))?;
            let distances: Vec<Vec<f64>> = expected.get_item(0)?.extract()?;
            let ids: Vec<Vec<usize>> = expected.get_item(1)?.extract()?;
            assert_eq!(edges.len(), q.nrows());
            for (i, row) in edges.iter().enumerate() {
                assert_eq!(row.len(), 11);
                for (rank, &(id, d)) in row.iter().enumerate() {
                    assert_eq!(id, ids[i][rank], "width {width}, row {i}, rank {rank}");
                    assert!((d - distances[i][rank]).abs() < 1e-12);
                }
            }
        }
        Ok(())
    })
}
