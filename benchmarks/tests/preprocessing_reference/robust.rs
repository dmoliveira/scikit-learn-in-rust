use input::{PATTERNS, probes, training};
use numpy::{PyReadonlyArrayDyn, ToPyArray};
use pyo3::{prelude::*, types::PyDict};
use rand::{Rng, SeedableRng, rngs::StdRng};
use sklearn_rust::{
    csr::CsrMatrix,
    preprocessing::{RobustOptions, RobustScaler},
};

#[path = "../../examples/robust/input.rs"]
mod input;

fn reference<'py>(py: Python<'py>, opts: RobustOptions) -> PyResult<Bound<'py, PyAny>> {
    assert!(py.import("sklearn")?.getattr("__version__")?.eq("1.10.0")?);
    let kwargs = PyDict::new(py);
    kwargs.set_item("with_centering", opts.with_centering)?;
    kwargs.set_item("quantile_range", opts.quantile_range)?;
    kwargs.set_item("unit_variance", opts.unit_variance)?;
    py.import("sklearn.preprocessing")?
        .getattr("RobustScaler")?
        .call((), Some(&kwargs))
}

fn reload(fit: RobustScaler) -> RobustScaler {
    serde_json::from_slice(&serde_json::to_vec(&fit).unwrap()).unwrap()
}

fn compare<'a>(
    actual: impl IntoIterator<Item = &'a f64>,
    expected: Bound<'_, PyAny>,
    tol: f64,
) -> PyResult<()> {
    let mut actual = actual.into_iter();
    for &b in expected.extract::<PyReadonlyArrayDyn<f64>>()?.as_array() {
        let &a = actual.next().unwrap();
        assert!(
            (a.is_nan() && b.is_nan()) || (a - b).abs() <= tol * b.abs().max(1.),
            "{a} vs {b} (tolerance {tol})"
        );
    }
    assert!(actual.next().is_none());
    Ok(())
}

pub(super) fn dense(py: Python<'_>) -> PyResult<()> {
    for pattern in PATTERNS {
        let train = training(pattern);
        for adjusted in [false, true] {
            let opts = RobustOptions {
                quantile_range: if adjusted { (12.5, 87.5) } else { (25., 75.) },
                unit_variance: adjusted,
                ..Default::default()
            };
            let model = reload(opts.fit(&train).unwrap());
            let reference = reference(py, opts)?.call_method1("fit", (train.to_pyarray(py),))?;
            let tol = if adjusted { 2e-14 } else { 0. };
            compare(model.center(), reference.getattr("center_")?, 0.)?;
            compare(model.scale(), reference.getattr("scale_")?, tol)?;
            for inverse in [false, true] {
                let query = probes(inverse);
                let (method, out) = if inverse {
                    ("inverse_transform", model.inverse_transform(&query))
                } else {
                    ("transform", model.transform(&query))
                };
                let expected = reference.call_method1(method, (query.to_pyarray(py),))?;
                let out = out.unwrap();
                assert_eq!(out.dim(), expected.getattr("shape")?.extract()?);
                compare(&out, expected, tol)?;
            }
        }
    }
    Ok(())
}

fn readings(seed: u64, rows: usize) -> CsrMatrix<true> {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut offsets = vec![0];
    let mut cols = Vec::new();
    let mut values = Vec::new();
    for i in 0..rows {
        if i % 17 != 0 {
            for bank in 0..8 {
                cols.push(bank * 32 + rng.random_range(0..32));
                values.push(match (i + bank) % 31 {
                    0 => f64::NAN,
                    1 => 0.,
                    _ => f64::from(rng.random_range(-1024..=1024)) / 16.,
                });
            }
        }
        offsets.push(cols.len());
    }
    // The final feature has no stored entries.
    CsrMatrix::with_missing((rows, 257), offsets, cols, values).unwrap()
}

fn csr<'py>(py: Python<'py>, x: &CsrMatrix<true>) -> PyResult<Bound<'py, PyAny>> {
    let (rows, cols, data) = x.clone().into_parts();
    py.import("scipy.sparse")?
        .getattr("csr_matrix")?
        .call1(((data, cols, rows), x.shape()))
}

pub(super) fn sparse(py: Python<'_>) -> PyResult<()> {
    let train = readings(170, 16_387);
    let opts = RobustOptions {
        with_centering: false,
        quantile_range: (0.5, 99.5),
        ..Default::default()
    };
    let model = reload(opts.fit_sparse(&train).unwrap());
    let reference = reference(py, opts)?.call_method1("fit", (csr(py, &train)?,))?;
    assert!(reference.getattr("center_")?.is_none());
    compare(model.scale(), reference.getattr("scale_")?, 0.)?;
    for inverse in [false, true] {
        let query = readings(if inverse { 172 } else { 171 }, 4_097);
        let (method, out) = if inverse {
            ("inverse_transform", model.inverse_transform_sparse(&query))
        } else {
            ("transform", model.transform_sparse(&query))
        };
        let expected = reference.call_method1(method, (csr(py, &query)?,))?;
        let out = out.unwrap();
        assert_eq!(out.shape(), expected.getattr("shape")?.extract()?);
        let (rows, cols, data) = out.into_parts();
        assert_eq!(rows, expected.getattr("indptr")?.extract::<Vec<usize>>()?);
        assert_eq!(cols, expected.getattr("indices")?.extract::<Vec<usize>>()?);
        compare(&data, expected.getattr("data")?, 0.)?;
    }
    Ok(())
}
