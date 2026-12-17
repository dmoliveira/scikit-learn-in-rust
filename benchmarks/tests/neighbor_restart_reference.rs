#![cfg(feature = "reference")]

//! Rebuilding a tree changes search order. Reloading a strided matrix
//! can also switch the wide search from a scalar scan to query panels.
use numpy::{IntoPyArray, ToPyArray};
use pyo3::{prelude::*, types::PyDict};
use rand::{Rng, SeedableRng, rngs::StdRng};
use sklearn_rust::{
    Matrix,
    csr::CsrMatrix,
    neighbors::{DistanceMetric, Index, NearestNeighbors, SparseIndex},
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
            (3, DistanceMetric::SquaredEuclidean, "sqeuclidean"),
            (33, DistanceMetric::SquaredEuclidean, "sqeuclidean"),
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

// One observation in each disjoint band gives sorted, unique columns.
// Dyadic readings keep squared sums exact before the final square root.
fn documents(n: usize, seed: u64) -> CsrMatrix {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut ids = Vec::with_capacity(n * 8);
    let mut values = Vec::with_capacity(n * 8);
    for _ in 0..n {
        for band in 0..8 {
            ids.push(band * 8192 + rng.random_range(1..=8192));
            values.push(f64::from(rng.random_range(1..=1 << 20)) / (1 << 20) as f64);
        }
    }
    CsrMatrix::new((n, 65_537), (0..=n * 8).step_by(8).collect(), ids, values).unwrap()
}

fn compressed<'py>(py: Python<'py>, x: &CsrMatrix) -> PyResult<Bound<'py, PyAny>> {
    let (ptr, ids, values) = x.clone().into_parts();
    let parts = (
        values.into_pyarray(py),
        ids.into_pyarray(py),
        ptr.into_pyarray(py),
    );
    py.import("scipy.sparse")?
        .getattr("csr_matrix")?
        .call1((parts, x.shape()))
}

#[test]
#[ignore = "requires the pinned scikit-learn reference environment"]
fn sparse_transformer_edges_survive_reload() -> anyhow::Result<()> {
    let x = documents(4_097, 578);
    let q = documents(257, 579);
    Python::initialize();
    Python::attach(|py| -> anyhow::Result<()> {
        let api = py.import("sklearn.neighbors")?;
        let train = compressed(py, &x)?;
        let queries = compressed(py, &q)?;
        for (metric, name, radius) in [
            (DistanceMetric::Euclidean, "euclidean", 1.5),
            (DistanceMetric::Manhattan, "manhattan", 4.5),
        ] {
            let index = NearestNeighbors::new()
                .with_radius(radius)
                .fit_sparse_with_metric(&x, metric)
                .unwrap();
            let saved: SparseIndex = serde_json::from_slice(&serde_json::to_vec(&index)?)?;
            let nearest = index.kneighbors(Some((&q).into()), Some(7)).unwrap();
            // Compare IDs only on a fixture with unambiguous cutoffs.
            for row in &nearest {
                assert!(row[4].1 < row[5].1 && row[5].1 < row[6].1);
            }
            for mode in ["distance", "connectivity"] {
                for class in ["KNeighborsTransformer", "RadiusNeighborsTransformer"] {
                    let options = PyDict::new(py);
                    options.set_item("metric", name)?;
                    options.set_item("algorithm", "brute")?;
                    options.set_item("mode", mode)?;
                    let rows = if class == "KNeighborsTransformer" {
                        options.set_item("n_neighbors", 5)?;
                        let k = 5 + usize::from(mode == "distance");
                        let rows = saved.kneighbors(Some((&q).into()), Some(k)).unwrap();
                        for (row, full) in rows.iter().zip(&nearest) {
                            assert_eq!(row, &full[..k]);
                        }
                        rows
                    } else {
                        options.set_item("radius", radius)?;
                        let mut rows = saved.radius_neighbors(Some((&q).into()), None).unwrap();
                        if mode == "connectivity" {
                            for row in &mut rows {
                                row.sort_unstable_by_key(|edge| edge.0);
                            }
                        }
                        rows
                    };
                    let graph = api
                        .getattr(class)?
                        .call((), Some(&options))?
                        .call_method1("fit", (&train,))?
                        .call_method1("transform", (&queries,))?;
                    let ptr: Vec<usize> = graph.getattr("indptr")?.extract()?;
                    let ids: Vec<usize> = graph.getattr("indices")?.extract()?;
                    let data: Vec<f64> = graph.getattr("data")?.extract()?;
                    assert_eq!(rows.len(), 257);
                    let mut pos = 0;
                    for (i, row) in rows.iter().enumerate() {
                        assert_eq!(ptr[i], pos);
                        for &(id, d) in row {
                            assert_eq!(ids[pos], id, "{name} {class} {mode} row {i}");
                            assert_eq!(data[pos], if mode == "distance" { d } else { 1. });
                            pos += 1;
                        }
                    }
                    assert_eq!(pos, ids.len());
                    assert_eq!(ptr[rows.len()], pos);
                    println!("{class} {name} {mode}: {pos} stored edges, 257 queries");
                }
            }
        }
        Ok(())
    })
}
