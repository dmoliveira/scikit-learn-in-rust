#![cfg(feature = "reference")]

//! Fit on ordinary measurements. The Rust worker receives only a checkpoint
//! and independent queries; scikit-learn builds its own map from training rows.
use anyhow::{Error, Result};
use numpy::{PyReadonlyArray2, ToPyArray};
use pyo3::{prelude::*, types::PyDict};
use rand::{Rng, SeedableRng, rngs::StdRng};
use sklearn_rust::{
    Axis, Matrix,
    decomposition::{KernelPCA, KernelProjection},
    kernel_approximation::{Kernel, LandmarkMap, Nystroem},
    preprocessing::{QuantileMap, QuantileOutput, QuantileTransformer},
};

fn readings(n: usize, seed: u64) -> Matrix {
    let mut rng = StdRng::seed_from_u64(seed);
    Matrix::from_shape_fn((n, 17), |(_, j)| {
        let v: f64 = rng.random_range(-2.0..2.0);
        // Several sensors report only whole units. Others report continuously.
        if j % 3 == 0 { v.round() } else { v }
    })
}

fn compare(actual: &Matrix, expected: &Bound<'_, PyAny>, atol: f64) -> Result<()> {
    let expected = expected
        .extract::<PyReadonlyArray2<f64>>()
        .map_err(PyErr::from)?;
    let expected = expected.as_array();
    assert_eq!(actual.dim(), expected.dim());
    for (ij, &v) in actual.indexed_iter() {
        let r = expected[ij];
        assert!((v - r).abs() <= atol, "{ij:?}: {v} vs {r}");
    }
    Ok(())
}

#[test]
#[ignore = "requires the pinned scikit-learn reference environment"]
fn restored_ranks_follow_clipping_ties_and_the_inverse_grid() -> Result<()> {
    let x = readings(4097, 392);
    let mut q = readings(521, 393);
    q.row_mut(0).fill(-9.);
    q.row_mut(1).fill(9.);
    Python::initialize();
    Python::attach(|py| -> Result<()> {
        let class = py
            .import("sklearn.preprocessing")?
            .getattr("QuantileTransformer")?;
        for (count, output, name) in [
            (1000, QuantileOutput::Uniform, "uniform"),
            (257, QuantileOutput::Normal, "normal"),
        ] {
            let settings = PyDict::new(py);
            settings.set_item("n_quantiles", count)?;
            settings.set_item("output_distribution", name)?;
            let reference = class.call((), Some(&settings))?;
            reference.call_method1("fit", (x.to_pyarray(py),))?;
            let expected = reference.call_method1("transform", (q.to_pyarray(py),))?;
            let expected_back = reference.call_method1("inverse_transform", (&expected,))?;

            let fit = QuantileTransformer {
                output_distribution: output,
                ..QuantileTransformer::new(count)
            }
            .fit(&x)
            .map_err(Error::msg)?;
            let saved: QuantileMap = serde_json::from_slice(&serde_json::to_vec(&fit)?)?;
            let scores = saved.transform(&q).map_err(Error::msg)?;
            let back = saved.inverse_transform(&scores).map_err(Error::msg)?;
            assert_eq!(scores, fit.transform(&q).map_err(Error::msg)?);
            assert_eq!(back, fit.inverse_transform(&scores).map_err(Error::msg)?);
            compare(&scores, &expected, 1e-9)?;
            compare(&back, &expected_back, 1e-8)?;
        }
        Ok(())
    })
}

#[test]
#[ignore = "requires the pinned scikit-learn reference environment"]
fn normal_tails_clip_in_both_reading_and_rank_units() -> Result<()> {
    // For the wide interval, 1e-6 of a reading is only 5e-8 of a rank.
    // For the narrow one, 5e-8 of a reading is 5e-7 of a rank.
    let x = sklearn_rust::array![[0., 0.], [20., 0.1]];
    let q = sklearn_rust::array![[1e-6, 5e-8], [20. - 1e-6, 0.1 - 5e-8], [2., 0.01]];
    let fit = QuantileTransformer {
        output_distribution: QuantileOutput::Normal,
        ..QuantileTransformer::new(2)
    }
    .fit(&x)
    .map_err(Error::msg)?;
    let z = fit.transform(&q).map_err(Error::msg)?;
    let back = fit.inverse_transform(&z).map_err(Error::msg)?;
    assert_eq!(back.row(0), x.row(0));
    assert_eq!(back.row(1), x.row(1));
    Python::initialize();
    Python::attach(|py| -> Result<()> {
        let settings = PyDict::new(py);
        settings.set_item("n_quantiles", 2)?;
        settings.set_item("output_distribution", "normal")?;
        let reference = py
            .import("sklearn.preprocessing")?
            .getattr("QuantileTransformer")?
            .call((), Some(&settings))?;
        reference.call_method1("fit", (x.to_pyarray(py),))?;
        let expected = reference.call_method1("transform", (q.to_pyarray(py),))?;
        compare(&z, &expected, 1e-9)?;
        compare(
            &back,
            &reference.call_method1("inverse_transform", (&expected,))?,
            1e-9,
        )
    })
}

#[test]
#[ignore = "requires the pinned scikit-learn reference environment"]
fn resumed_rbf_maps_keep_their_sampled_or_centered_basis() -> Result<()> {
    let x = readings(4097, 394);
    let q = readings(521, 395);
    let gamma = 0.125;
    let kernel = Kernel::Rbf(gamma);
    let fit = Nystroem {
        kernel,
        components: 97,
        seed: 17,
    }
    .fit(&x)
    .map_err(Error::msg)?;
    let landmarks: LandmarkMap = serde_json::from_slice(&serde_json::to_vec(&fit)?)?;
    let z = landmarks.transform(&q).map_err(Error::msg)?;
    assert_eq!(z, fit.transform(&q).map_err(Error::msg)?);

    // Use a smaller training set for the full Gram matrix and the learned inverse.
    let small = x.slice_axis(Axis(0), (..129).into()).to_owned();
    let axes = KernelPCA::new(7)
        .with_kernel(kernel)
        .with_inverse(0.4)
        .fit(&small)
        .map_err(Error::msg)?;
    let saved: KernelProjection = serde_json::from_slice(&serde_json::to_vec(&axes)?)?;
    let scores = saved.transform(&q).map_err(Error::msg)?;
    let back = saved.inverse_transform(&scores).map_err(Error::msg)?;
    assert_eq!(scores, axes.transform(&q).map_err(Error::msg)?);
    assert_eq!(back, axes.inverse_transform(&scores).map_err(Error::msg)?);

    Python::initialize();
    Python::attach(|py| -> Result<()> {
        let settings = PyDict::new(py);
        settings.set_item("kernel", "rbf")?;
        settings.set_item("gamma", gamma)?;
        settings.set_item("n_components", 97)?;
        settings.set_item("random_state", 17)?;
        let model = py
            .import("sklearn.kernel_approximation")?
            .getattr("Nystroem")?
            .call((), Some(&settings))?;
        model.call_method1("fit", (x.to_pyarray(py),))?;
        let ids: Vec<usize> = model.getattr("component_indices_")?.extract()?;
        assert_eq!(ids, landmarks.component_indices);
        compare(
            &z,
            &model.call_method1("transform", (q.to_pyarray(py),))?,
            1e-10,
        )?;
        settings.set_item("n_components", 7)?;
        settings.set_item("fit_inverse_transform", true)?;
        settings.set_item("alpha", 0.4)?;
        let model = py
            .import("sklearn.decomposition")?
            .getattr("KernelPCA")?
            .call((), Some(&settings))?;
        model.call_method1("fit", (small.to_pyarray(py),))?;
        let expected = model.call_method1("transform", (q.to_pyarray(py),))?;
        compare(&scores, &expected, 1e-10)?;
        compare(
            &back,
            &model.call_method1("inverse_transform", (&expected,))?,
            1e-10,
        )
    })
}
