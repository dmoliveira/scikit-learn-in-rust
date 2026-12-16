#![cfg(feature = "reference")]

//! Compare resumed models with fresh scikit-learn fits on the same data.
use anyhow::{Error, Result};
use numpy::{PyReadonlyArray2, ToPyArray};
use pyo3::{prelude::*, types::PyDict};
use rand::{Rng, SeedableRng, rngs::StdRng};
use sklearn_rust::{
    Axis, Matrix, Vector,
    covariance::{CovarianceStats, Shrinkage},
    csr::Features,
    kernel_approximation::{
        PolynomialCountSketch, RBFSampler, RandomFeatures, SkewedChi2Sampler, TensorSketch,
    },
    kernel_ridge::{Kernel, KernelFit, KernelRidge},
    preprocessing::KernelCenterer,
};

fn readings(n: usize, seed: u64) -> Matrix {
    let mut rng = StdRng::seed_from_u64(seed);
    // Column-major input, with empty rows and nonuniform feature scales.
    Matrix::from_shape_fn((17, n), |(j, i)| {
        if i % 41 == 0 || rng.random_bool(0.7) {
            0.
        } else {
            (j + 1) as f64 * rng.random_range(-0.125..0.125)
        }
    })
    .reversed_axes()
}

#[test]
#[ignore = "requires the pinned scikit-learn reference environment"]
fn sampled_columns_and_centered_cross_kernels_survive_a_restart() -> Result<()> {
    let x = readings(257, 400).mapv_into(f64::abs);
    let q = readings(521, 401).mapv_into(f64::abs);
    let sparse = Features::from(&q).to_csr().map_err(Error::msg)?;
    let rbf = RBFSampler {
        gamma: None,
        components: 97,
        seed: 17,
    }
    .fit(&x)
    .map_err(Error::msg)?;
    let log = SkewedChi2Sampler {
        skew: 0.35,
        components: 97,
        seed: 17,
    }
    .fit(&x)
    .map_err(Error::msg)?;
    let sketch = PolynomialCountSketch {
        degree: 3,
        gamma: 0.5,
        coef0: 1.5,
        components: 97,
        seed: 17,
    }
    .fit(&x)
    .map_err(Error::msg)?;
    let gram = x.dot(&x.t());
    let cross = q.dot(&x.t());
    let center = KernelCenterer::fit(&gram).map_err(Error::msg)?;
    Python::initialize();
    Python::attach(|py| -> Result<()> {
        let check = |model: Bound<'_, PyAny>,
                     train: &Matrix,
                     test: &Matrix,
                     actual: Matrix|
         -> Result<()> {
            model.call_method1("fit", (train.to_pyarray(py),))?;
            let expected = model
                .call_method1("transform", (test.to_pyarray(py),))?
                .extract::<PyReadonlyArray2<f64>>()
                .map_err(PyErr::from)?;
            let expected = expected.as_array();
            assert_eq!(actual.dim(), expected.dim());
            for (ij, &v) in actual.indexed_iter() {
                let r = expected[ij];
                assert!((v - r).abs() < 1e-10, "{ij:?}: {v} vs {r}");
            }
            Ok(())
        };
        let maps = py.import("sklearn.kernel_approximation")?;
        let opts = PyDict::new(py);
        opts.set_item("random_state", 17)?;
        opts.set_item("n_components", 97)?;
        for (name, fit) in [("RBFSampler", rbf), ("SkewedChi2Sampler", log)] {
            let settings = opts.copy()?;
            if fit.gamma.is_some() {
                settings.set_item("gamma", "scale")?;
            } else {
                settings.set_item("skewedness", 0.35)?;
            }
            let saved: RandomFeatures = serde_json::from_slice(&serde_json::to_vec(&fit)?)?;
            let z = saved.transform(&sparse).map_err(Error::msg)?;
            assert_eq!(z, fit.transform(&sparse).map_err(Error::msg)?);
            check(maps.getattr(name)?.call((), Some(&settings))?, &x, &q, z)?;
        }
        opts.set_item("degree", 3)?;
        opts.set_item("gamma", 0.5)?;
        opts.set_item("coef0", 1.5)?;
        let saved: TensorSketch = serde_json::from_slice(&serde_json::to_vec(&sketch)?)?;
        let z = saved.transform(&sparse).map_err(Error::msg)?;
        assert_eq!(z, sketch.transform(&sparse).map_err(Error::msg)?);
        check(
            maps.getattr("PolynomialCountSketch")?
                .call((), Some(&opts))?,
            &x,
            &q,
            z,
        )?;

        let saved: KernelCenterer = serde_json::from_slice(&serde_json::to_vec(&center)?)?;
        let z = saved.transform(&cross).map_err(Error::msg)?;
        assert_eq!(z, center.transform(&cross).map_err(Error::msg)?);
        check(
            py.import("sklearn.preprocessing")?
                .getattr("KernelCenterer")?
                .call0()?,
            &gram,
            &cross,
            z,
        )
    })
}

#[test]
#[ignore = "requires the pinned scikit-learn reference environment"]
fn changing_the_center_after_a_restart_matches_one_batch() -> Result<()> {
    let mut x = readings(4097, 329);
    let (first, mut next) = x.view_mut().split_at(Axis(0), 3001);
    next.column_mut(0).mapv_inplace(|v| v + 2.);
    next.column_mut(3).mapv_inplace(|v| v - 1.);
    let before = CovarianceStats::from_blocks(&first.to_owned(), false, 61).map_err(Error::msg)?;
    let mut resumed: CovarianceStats = serde_json::from_slice(&serde_json::to_vec(&before)?)?;
    resumed.partial_fit(&next.to_owned()).map_err(Error::msg)?;
    let fit = resumed
        .estimate(Shrinkage::LedoitWolf, true)
        .map_err(Error::msg)?;
    let q = readings(521, 330);
    Python::initialize();
    Python::attach(|py| -> Result<()> {
        let model = py
            .import("sklearn.covariance")?
            .getattr("LedoitWolf")?
            .call0()?;
        model.call_method1("fit", (x.to_pyarray(py),))?;
        let shrinkage: f64 = model.getattr("shrinkage_")?.extract()?;
        assert!(shrinkage > 0. && shrinkage < 1.);
        assert!((fit.shrinkage() - shrinkage).abs() < 1e-12);
        let scores: Vec<f64> = model
            .call_method1("mahalanobis", (q.to_pyarray(py),))?
            .extract()?;
        assert_eq!(scores.len(), q.nrows());
        for (d, expected) in fit.mahalanobis(&q).map_err(Error::msg)?.iter().zip(scores) {
            assert!((d - expected).abs() < 1e-10, "{d} vs {expected}");
        }
        let score: f64 = model
            .call_method1("score", (q.to_pyarray(py),))?
            .extract()?;
        assert!((fit.score(&q).map_err(Error::msg)? - score).abs() < 1e-10);
        Ok(())
    })
}

#[test]
#[ignore = "requires the pinned scikit-learn reference environment"]
fn weighted_rbf_predictions_survive_three_training_representations() -> Result<()> {
    let x = readings(257, 331);
    let q = readings(521, 332);
    let sparse = Features::from(&x).to_csr().map_err(Error::msg)?;
    let kernel = Kernel::Rbf(0.125);
    let gram = kernel.gram(&x).map_err(Error::msg)?;
    let cross = kernel.matrix(&q, &x).map_err(Error::msg)?;
    let y = Matrix::from_shape_fn((x.nrows(), 2), |(i, j)| x[[i, 8 + j]].sin() + x[[i, 2 * j]]);
    let weights = Vector::from_shape_fn(x.nrows(), |i| (i % 5) as f64 / 3.);
    let alpha = [0.25, 1.5];
    Python::initialize();
    Python::attach(|py| -> Result<()> {
        // The oracle sees ordinary features even for the precomputed case.
        let opts = PyDict::new(py);
        opts.set_item("kernel", "rbf")?;
        opts.set_item("gamma", 0.125)?;
        opts.set_item("alpha", alpha)?;
        let model = py
            .import("sklearn.kernel_ridge")?
            .getattr("KernelRidge")?
            .call((), Some(&opts))?;
        model.call_method1(
            "fit",
            (x.to_pyarray(py), y.to_pyarray(py), weights.to_pyarray(py)),
        )?;
        let expected = model
            .call_method1("predict", (q.to_pyarray(py),))?
            .extract::<PyReadonlyArray2<f64>>()
            .map_err(PyErr::from)?;
        for (k, train, query) in [
            (kernel, Features::from(&x), &q),
            (kernel, Features::from(&sparse), &q),
            (Kernel::Precomputed, Features::from(&gram), &cross),
        ] {
            let fit = KernelRidge::default()
                .with_kernel(k)
                .fit_targets(train, &y, Some(&weights), Some(&alpha))
                .map_err(Error::msg)?;
            let saved: KernelFit = serde_json::from_slice(&serde_json::to_vec(&fit)?)?;
            let actual = saved.predict_targets(query).map_err(Error::msg)?;
            assert_eq!(actual, fit.predict_targets(query).map_err(Error::msg)?);
            assert_eq!(actual.dim(), expected.as_array().dim());
            for (v, r) in actual.iter().zip(expected.as_array()) {
                assert!((v - r).abs() < 1e-10, "{k:?}: {v} vs {r}");
            }
        }
        Ok(())
    })
}
