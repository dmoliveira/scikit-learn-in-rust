#![cfg(feature = "reference")]

use anyhow::{Error, Result};
use numpy::ToPyArray;
use pyo3::{
    prelude::*,
    types::{PyDict, PySlice},
};
use sklearn_bench::hdbscan::{Job, MIN_CLUSTER, MIN_SAMPLES};
use sklearn_rust::{
    Axis, array,
    cluster::{ClusterCenters, HDBSCAN},
};

#[test]
#[ignore = "requires the pinned scikit-learn reference environment"]
fn nonfinite_rows_do_not_enter_memberships_or_centers() -> Result<()> {
    let x = array![
        [0.],
        [f64::NAN],
        [0.01],
        [0.04],
        [0.05],
        [10.],
        [10.01],
        [f64::INFINITY],
        [10.04],
        [10.05]
    ];
    let rows = [0, 2, 3, 4, 5, 6, 8, 9];
    let ours = HDBSCAN {
        min_samples: Some(2),
        store_centers: Some(ClusterCenters::Both),
        ..HDBSCAN::new(2)
    }
    .fit(&x)
    .map_err(Error::msg)?;
    assert_eq!((ours.labels[1], ours.labels[7]), (-3, -2));
    assert!(ours.probabilities[1].is_nan());
    assert_eq!(ours.probabilities[7], 0.);
    Python::initialize();
    Python::attach(|py| -> Result<()> {
        // The pin can index a finite-only array with the original row IDs
        // while computing centers. Give it exactly the eight valid rows.
        let kw = PyDict::new(py);
        kw.set_item("min_samples", 2)?;
        kw.set_item("min_cluster_size", 2)?;
        kw.set_item("store_centers", "both")?;
        let fit = py
            .import("sklearn.cluster")?
            .getattr("HDBSCAN")?
            .call((), Some(&kw))?
            .call_method1("fit", (x.select(Axis(0), &rows).to_pyarray(py),))?;
        let labels: Vec<isize> = fit.getattr("labels_")?.extract()?;
        let probabilities: Vec<f64> = fit.getattr("probabilities_")?.extract()?;
        let centroids: Vec<Vec<f64>> = fit.getattr("centroids_")?.extract()?;
        let medoids: Vec<Vec<f64>> = fit.getattr("medoids_")?.extract()?;
        let means = ours.centroids.unwrap();
        let centers = ours.medoids.unwrap();
        // Each 0.01-wide pair survives the 0.03 gap to its nearest pair.
        assert_eq!((means.nrows(), centroids.len()), (4, 4));
        for (i, &row) in rows.iter().enumerate() {
            for (j, &other) in rows.iter().enumerate() {
                assert_eq!(ours.labels[row] == ours.labels[other], i / 2 == j / 2);
                assert_eq!(labels[i] == labels[j], i / 2 == j / 2);
            }
            assert!((ours.probabilities[row] - probabilities[i]).abs() < 1e-12);
            let (a, b) = (ours.labels[row] as usize, labels[i] as usize);
            assert!((means[[a, 0]] - centroids[b][0]).abs() < 1e-12);
            assert_eq!(centers[[a, 0]], medoids[b][0]);
        }
        Ok(())
    })
}

#[test]
#[ignore = "requires the pinned scikit-learn reference environment"]
fn replay_equal_weight_edges_in_insertion_order() -> Result<()> {
    Python::initialize();
    Python::attach(|py| -> Result<()> {
        let module = py.import("sklearn.cluster._hdbscan.hdbscan")?;
        let np = py.import("numpy")?;
        let ari = py
            .import("sklearn.metrics")?
            .getattr("adjusted_rand_score")?;
        let metric = module
            .getattr("DistanceMetric")?
            .call_method1("get_metric", ("euclidean",))?;
        let kw = PyDict::new(py);
        kw.set_item("min_cluster_size", MIN_CLUSTER)?;
        kw.set_item("min_samples", MIN_SAMPLES)?;
        kw.set_item("n_jobs", 1)?;
        let stable = PyDict::new(py);
        stable.set_item("kind", "stable")?;
        for rows in [1000, 2000, 4000] {
            let x = Job {
                rows,
                features: 2,
                seed: 226,
                repeats: 1,
            }
            .data();
            let native = HDBSCAN {
                min_samples: Some(MIN_SAMPLES),
                ..HDBSCAN::new(MIN_CLUSTER)
            }
            .fit(&x)
            .map_err(Error::msg)?;
            let x = x.to_pyarray(py);
            let fit = module
                .getattr("HDBSCAN")?
                .call((), Some(&kw))?
                .call_method1("fit", (&x,))?;
            // Rebuild the pin's Euclidean MST once. Both decodings use
            // those very same edges, including the same core-distance ties.
            let neighbors = module
                .getattr("NearestNeighbors")?
                .call0()?
                .call_method1("fit", (&x,))?;
            let distances = neighbors
                .call_method1("kneighbors", (&x, MIN_SAMPLES))?
                .get_item(0)?;
            let last = distances.get_item((PySlice::new(py, 0, rows as isize, 1), -1))?;
            let core = np.call_method1("ascontiguousarray", (last,))?;
            let edges = module.call_method1("mst_from_data_matrix", (&x, core, &metric, 1.))?;
            let decode = |tree: Bound<'_, PyAny>| -> PyResult<(Vec<isize>, Vec<f64>)> {
                module
                    .call_method1(
                        "tree_to_labels",
                        (tree, MIN_CLUSTER, "eom", false, 0., py.None()),
                    )?
                    .extract()
            };
            let (public, p) = decode(module.call_method1("_process_mst", (&edges,))?)?;
            assert_eq!(public, fit.getattr("labels_")?.extract::<Vec<isize>>()?);
            assert_eq!(p, fit.getattr("probabilities_")?.extract::<Vec<f64>>()?);
            let order = np.call_method("argsort", (edges.get_item("distance")?,), Some(&stable))?;
            let (labels, probabilities) =
                decode(module.call_method1("make_single_linkage", (edges.get_item(order)?,))?)?;
            let score: f64 = ari.call1((native.labels.to_vec(), &labels))?.extract()?;
            assert_eq!(score, 1., "stable partition on {rows} rows");
            assert_eq!(labels.len(), rows);
            assert_eq!(probabilities.len(), rows);
            for i in 0..rows {
                assert_eq!(labels[i] == -1, native.labels[i] == -1);
                assert!((probabilities[i] - native.probabilities[i]).abs() < 1e-12);
            }
        }
        Ok(())
    })
}
