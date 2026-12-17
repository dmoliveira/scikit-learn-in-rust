#![cfg(feature = "reference")]

//! Reconstruct learned or declared vocabularies before checking held-out rows.
//! A declared level can have a position without ever occurring in training.
use numpy::{PyReadonlyArray2, ToPyArray};
use pyo3::{exceptions::PyValueError, prelude::*, types::PyDict};
use rand::{Rng, SeedableRng, rngs::StdRng};
use sklearn_rust::{
    Array2, Matrix, array,
    preprocessing::{DropCategory, OneHotEncoder, OrdinalEncoder},
};

#[path = "ordinal_reference/declared.rs"]
mod declared;
#[path = "ordinal_reference/frequency.rs"]
mod frequency;

#[test]
#[ignore = "requires the pinned scikit-learn reference environment"]
fn tied_counts_preserve_declared_ordinal_order_after_grouping() -> PyResult<()> {
    Python::initialize();
    Python::attach(frequency::ordinal)
}

#[test]
#[ignore = "requires the pinned scikit-learn reference environment"]
fn grouped_sparse_columns_survive_automatic_and_manual_drops() -> anyhow::Result<()> {
    Python::initialize();
    Python::attach(frequency::one_hot)
}

#[test]
#[ignore = "requires the pinned scikit-learn reference environment"]
fn declared_ordinal_codes_and_independent_inverse_match() -> PyResult<()> {
    Python::initialize();
    Python::attach(declared::ordinal)
}

#[test]
#[ignore = "requires the pinned scikit-learn reference environment"]
fn declared_one_hot_blocks_and_independent_sparse_inverse_match_after_reload() -> anyhow::Result<()>
{
    Python::initialize();
    Python::attach(declared::one_hot)
}

fn equal(a: f64, b: f64) {
    assert!(a == b || (a.is_nan() && b.is_nan()), "{a} vs {b}");
}

#[test]
#[ignore = "requires the pinned scikit-learn reference environment"]
fn observed_missing_and_unknown_are_feature_local() -> PyResult<()> {
    let table = |rows, seed, train| {
        let mut rng = StdRng::seed_from_u64(seed);
        Matrix::from_shape_fn((rows, 8), |(_, j)| {
            if (train && j == 7) || ((!train || j % 2 == 0) && rng.random_ratio(1, 8)) {
                return f64::NAN;
            }
            let n = (1 << (j + 1)) + usize::from(!train);
            rng.random_range(0..n) as f64 * 0.25 - 8.
        })
    };
    let x = table(32_768, 164, true);
    let q = table(4_097, 165, false);
    Python::initialize();
    Python::attach(|py| {
        let class = py
            .import("sklearn.preprocessing")?
            .getattr("OrdinalEncoder")?;
        let train = x.to_pyarray(py);
        let query = q.to_pyarray(py);
        let nan = f64::NAN;
        for (missing, unknown) in [
            (nan, -1.),
            (-2., -1.),
            (-2., nan),
            (nan, nan),
            (-1., -1.),
            // Legal unknown code, but also the restored NaN index of column 6.
            (-2., 128.),
        ] {
            let fit = OrdinalEncoder::fit_with_missing(&x, |v| v.is_nan(), missing)
                .unwrap()
                .with_unknown_value(unknown)
                .unwrap();
            let (unknown_code, missing_code) = fit.codes();
            let columns = fit.categories().map(<[_]>::to_vec).collect();
            let rust = OrdinalEncoder::from_categories_with_missing(
                columns,
                |v| v.is_nan(),
                missing_code.unwrap(),
            )
            .unwrap()
            .with_unknown_value(unknown_code.unwrap())
            .unwrap();
            let kw = PyDict::new(py);
            kw.set_item("handle_unknown", "use_encoded_value")?;
            for (name, code) in [
                ("unknown_value", unknown),
                ("encoded_missing_value", missing),
            ] {
                if code.is_nan() {
                    kw.set_item(name, nan)?;
                } else {
                    kw.set_item(name, code as i64)?;
                }
            }
            let reference = class.call((), Some(&kw))?.call_method1("fit", (&train,))?;
            let categories: Vec<Vec<f64>> = reference.getattr("categories_")?.extract()?;
            assert_eq!(categories.len(), x.ncols());
            for (actual, expected) in rust.categories().zip(categories) {
                assert_eq!(actual.len(), expected.len());
                for (&a, b) in actual.iter().zip(expected) {
                    equal(a, b);
                }
            }
            let codes = rust.transform(&q).unwrap();
            let encoded = reference.call_method1("transform", (&query,))?;
            {
                let expected: PyReadonlyArray2<'_, f64> = encoded.extract()?;
                assert_eq!(codes.dim(), expected.as_array().dim());
                for (&a, &b) in codes.iter().zip(expected.as_array()) {
                    equal(a, b);
                }
            }
            let decoded = rust.inverse_transform(&codes).unwrap();
            let original: Vec<Vec<Option<f64>>> = reference
                .call_method1("inverse_transform", (encoded,))?
                .call_method0("tolist")?
                .extract()?;
            assert_eq!(original.len(), q.nrows());
            for (actual, expected) in decoded.rows().into_iter().zip(original) {
                assert_eq!(expected.len(), q.ncols());
                for (&a, b) in actual.iter().zip(expected) {
                    match (a, b) {
                        (Some(a), Some(b)) => equal(a, b),
                        _ => assert_eq!(a, b),
                    }
                }
            }
        }
        // Column one saw no missing training values.
        let absent = array![[-8., nan, -8., -8., -8., -8., -8., nan]];
        let fitted = class.call0()?.call_method1("fit", (&train,))?;
        let error = fitted
            .call_method1("transform", (absent.to_pyarray(py),))
            .unwrap_err();
        assert!(error.is_instance_of::<PyValueError>(py));
        let rust = OrdinalEncoder::fit_with_missing(&x, |v| v.is_nan(), nan).unwrap();
        assert!(rust.transform(&absent).is_err());
        Ok(())
    })
}

#[test]
#[ignore = "requires the pinned scikit-learn reference environment"]
fn reloaded_one_hot_preserves_sparse_columns_above_signed_range() -> anyhow::Result<()> {
    const WIDTH: usize = 32_768;
    // A constant, a binary feature, and adjacent unsigned IDs. A dense
    // comparison of the held-out indicators would cost over a GiB.
    let table = |rows, train: bool| {
        Array2::from_shape_fn((rows, 3), |(i, j)| match j {
            0 => 5,
            1 => (i % 2) as u64,
            _ if !train && i % 7 == 0 => 0,
            _ => u64::MAX - ((i * 17) % WIDTH) as u64,
        })
    };
    let x = table(WIDTH, true);
    let q = table(4_097, false);
    Python::initialize();
    Python::attach(|py| {
        let class = py
            .import("sklearn.preprocessing")?
            .getattr("OneHotEncoder")?;
        let train = x.to_pyarray(py);
        let query = q.to_pyarray(py);
        for (drop, name) in [
            (DropCategory::None, None),
            (DropCategory::First, Some("first")),
            (DropCategory::IfBinary, Some("if_binary")),
        ] {
            let model = OneHotEncoder::fit_with_options(&x, drop, true).unwrap();
            let saved = serde_json::to_vec(&model)?;
            let loaded: OneHotEncoder<u64> = serde_json::from_slice(&saved)?;
            let actual = loaded.transform_sparse(&q).unwrap();
            let kw = PyDict::new(py);
            kw.set_item("drop", name)?;
            kw.set_item("handle_unknown", "ignore")?;
            let reference = class.call((), Some(&kw))?.call_method1("fit", (&train,))?;
            let sparse = reference.call_method1("transform", (&query,))?;
            let shape: (usize, usize) = sparse.getattr("shape")?.extract()?;
            assert_eq!(actual.shape(), shape);
            let (offsets, ids, values) = actual.into_parts();
            assert_eq!(offsets, sparse.getattr("indptr")?.extract::<Vec<usize>>()?);
            assert_eq!(ids, sparse.getattr("indices")?.extract::<Vec<usize>>()?);
            assert_eq!(values, sparse.getattr("data")?.extract::<Vec<f64>>()?);
        }
        Ok(())
    })
}
