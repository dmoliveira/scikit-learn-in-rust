//! A tie at the width limit: 32,768 keys occur twice, but only 8,192 fit.
//! The first field has no pool and the last becomes binary after grouping.
use super::declared::{BASE, PROBES, catalog, objects};
use numpy::{PyReadonlyArray2, ToPyArray};
use pyo3::{prelude::*, types::PyDict};
use sklearn_rust::{
    Array2, Matrix,
    csr::CsrMatrix,
    preprocessing::{
        CategoryOptions, DecodedCategory, DropCategory, MinFrequency, OneHotEncoder,
        OrdinalEncoder, UnknownCategory,
    },
};

const CAP: usize = 8_193;
const MINIMUM: f64 = 1. / 65_536.; // 1.5 training occurrences

fn options() -> CategoryOptions<u64> {
    let mut levels = catalog();
    levels[2] = vec![42, 40, 41, 44];
    CategoryOptions {
        categories: Some(levels),
        min_frequency: Some(MinFrequency::Fraction(MINIMUM)),
        max_categories: Some(CAP),
    }
}

fn train() -> Array2<u64> {
    Array2::from_shape_fn((98_304, 3), |(i, j)| match j {
        0 => [19, 11][i % 2],
        1 => BASE + (i % 65_536) as u64,
        _ if i == 0 => 42,
        _ => 41,
    })
}

fn query() -> Array2<u64> {
    // Rotate the other fields, including an unknown in each. Visit every
    // observed ID in a new order, plus two unused IDs and an unknown.
    Array2::from_shape_fn((65_539, 3), |(i, j)| match j {
        0 => [7, 11, 19][i % 3],
        1 if i < 65_536 => BASE + (i * 2677 % 65_536) as u64,
        1 => [u64::MAX, BASE - 1, BASE + 65_536][i - 65_536],
        _ => [40, 42, 44, 0][i % 4],
    })
}

fn settings(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    let kw = PyDict::new(py);
    kw.set_item("min_frequency", MINIMUM)?;
    kw.set_item("max_categories", CAP)?;
    kw.set_item("categories", options().categories.unwrap())?;
    Ok(kw)
}

fn check_pools(reference: &Bound<'_, PyAny>, positions: Vec<Vec<usize>>) -> PyResult<()> {
    let expected: Vec<Option<Vec<u64>>> = reference.getattr("infrequent_categories_")?.extract()?;
    let levels = options().categories.unwrap();
    assert_eq!(positions.len(), 3);
    assert_eq!(expected.len(), 3);
    assert_eq!(positions[1].len(), 131_073 - (CAP - 1));
    for (j, indices) in positions.into_iter().enumerate() {
        let labels = indices.iter().map(|&i| levels[j][i]).collect::<Vec<_>>();
        assert_eq!(
            expected[j].as_deref(),
            (!labels.is_empty()).then_some(labels.as_slice())
        );
    }
    Ok(())
}

fn check_inverse(
    actual: Array2<DecodedCategory<&u64>>,
    expected: Bound<'_, PyAny>,
) -> PyResult<()> {
    let rows: Vec<Vec<Bound<'_, PyAny>>> = expected.call_method0("tolist")?.extract()?;
    assert_eq!(rows.len(), actual.nrows());
    for (a, b) in actual.rows().into_iter().zip(rows) {
        assert_eq!(b.len(), actual.ncols());
        for (value, label) in a.iter().zip(b) {
            match value {
                DecodedCategory::Value(v) => assert_eq!(**v, label.extract::<u64>()?),
                DecodedCategory::Unknown => assert!(label.is_none()),
                DecodedCategory::Infrequent => assert!(label.eq("infrequent_sklearn")?),
            }
        }
    }
    Ok(())
}

pub(super) fn ordinal(py: Python<'_>) -> PyResult<()> {
    let (x, q) = (train(), query());
    let kw = settings(py)?;
    kw.set_item("handle_unknown", "use_encoded_value")?;
    kw.set_item("unknown_value", -1)?;
    let reference = py
        .import("sklearn.preprocessing")?
        .getattr("OrdinalEncoder")?
        .call((), Some(&kw))?
        .call_method1("fit", (objects(py, &x)?,))?;
    let fit = options().fit_ordinal(&x, Some(-1.)).unwrap();
    let model = OrdinalEncoder::from_grouped_categories_with_missing(
        fit.categories().map(<[_]>::to_vec).collect(),
        fit.infrequent_indices(),
        |_| false,
        -2.,
    )
    .unwrap()
    .with_unknown_value(-1.)
    .unwrap();
    check_pools(&reference, model.infrequent_indices())?;
    let codes = reference.call_method1("transform", (objects(py, &q)?,))?;
    let expected: PyReadonlyArray2<'_, f64> = codes.extract()?;
    assert_eq!(model.transform(&q).unwrap(), expected.as_array());
    let probes = Matrix::from_shape_fn((PROBES, 3), |(i, j)| {
        if i == 1 {
            // Probe both last codes explicitly, including the wide pool.
            [1, CAP - 1, 1][j] as f64
        } else if i % (4 + j) == 0 {
            -1.
        } else {
            [i % 2, (CAP - 1) - (i * 53 % CAP), (i / 2) % 2][j] as f64
        }
    });
    check_inverse(
        model.inverse_categories(&probes).unwrap(),
        reference.call_method1("inverse_transform", (probes.to_pyarray(py),))?,
    )
}

pub(super) fn one_hot(py: Python<'_>) -> anyhow::Result<()> {
    let (x, q) = (train(), query());
    let (training, queries) = (objects(py, &x)?, objects(py, &q)?);
    let kw = settings(py)?;
    kw.set_item("handle_unknown", "infrequent_if_exist")?;
    let class = py
        .import("sklearn.preprocessing")?
        .getattr("OneHotEncoder")?;
    for manual in [false, true] {
        let drop = if manual {
            DropCategory::None
        } else {
            DropCategory::IfBinary
        };
        let model = options()
            .fit_one_hot(&x, drop, UnknownCategory::InfrequentIfExist)
            .unwrap();
        let (model, widths) = if manual {
            // Choose a tied key near the end of the original declaration.
            let ids = &catalog()[1];
            let id = ids
                .iter()
                .rev()
                .filter(|&&v| v < BASE + 32_768)
                .nth(101)
                .unwrap();
            let labels = [11, *id, 41];
            kw.set_item("drop", labels)?;
            (
                model.with_dropped_categories(&labels).unwrap(),
                [1, CAP - 1, 1],
            )
        } else {
            kw.set_item("drop", "if_binary")?;
            (model, [1, CAP, 1])
        };
        let reference = class
            .call((), Some(&kw))?
            .call_method1("fit", (&training,))?;
        let loaded: OneHotEncoder<u64> = serde_json::from_slice(&serde_json::to_vec(&model)?)?;
        check_pools(&reference, loaded.infrequent_indices())?;
        let expected: Vec<Option<usize>> = reference.getattr("drop_idx_")?.extract()?;
        assert_eq!(loaded.drop_indices(), Some(expected));
        let z = loaded.transform_sparse(&q).unwrap();
        let sparse = reference.call_method1("transform", (&queries,))?;
        assert_eq!(z.shape(), sparse.getattr("shape")?.extract()?);
        let (offsets, ids, values) = z.into_parts();
        assert_eq!(offsets, sparse.getattr("indptr")?.extract::<Vec<usize>>()?);
        assert_eq!(ids, sparse.getattr("indices")?.extract::<Vec<usize>>()?);
        assert_eq!(values, sparse.getattr("data")?.extract::<Vec<f64>>()?);

        // Empty blocks are valid exactly where we dropped a baseline.
        let mut offsets = vec![0];
        let mut indices = Vec::new();
        for i in 0..PROBES {
            let mut start = 0;
            for (j, width) in widths.into_iter().enumerate() {
                if (j == 1 && !manual) || i % (j + 3) != 0 {
                    let shift = if i == 1 { 0 } else { i * 89 % width };
                    indices.push(start + width - 1 - shift);
                }
                start += width;
            }
            offsets.push(indices.len());
        }
        let shape = (PROBES, widths.iter().sum());
        let data = vec![1.; indices.len()];
        let csr = py
            .import("scipy.sparse")?
            .getattr("csr_matrix")?
            .call1(((&data, &indices, &offsets), shape))?;
        let probe = CsrMatrix::new(shape, offsets, indices, data).unwrap();
        check_inverse(
            loaded.inverse_categories(&probe).unwrap(),
            reference.call_method1("inverse_transform", (csr,))?,
        )?;
    }
    Ok(())
}
