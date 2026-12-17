//! The same rows, three drop policies and a catalog wider than the training set.
use numpy::{PyReadonlyArray2, ToPyArray};
use pyo3::{prelude::*, types::PyDict};
use sklearn_rust::{
    Array2, Matrix,
    csr::CsrMatrix,
    preprocessing::{DropCategory, OneHotEncoder, OrdinalEncoder},
};

const LEVELS: usize = 131_073;
pub(super) const BASE: u64 = u64::MAX - (LEVELS - 1) as u64;
pub(super) const PROBES: usize = 4_097;

pub(super) fn catalog() -> Vec<Vec<u64>> {
    // 2 × 65,536 ≡ −1 modulo LEVELS. Every key occurs once, but sorted
    // rank, order of appearance and declared position all disagree.
    let ids = (0..LEVELS)
        .map(|i| BASE + ((i * 65_536 + 100_001) % LEVELS) as u64)
        .collect();
    vec![vec![19, 11], ids, vec![42]]
}

fn train() -> Array2<u64> {
    Array2::from_shape_fn((32_768, 3), |(i, j)| [11, BASE + i as u64, 42][j])
}

fn query() -> Array2<u64> {
    // None of these IDs occur in training. Include adjacent integers,
    // the declared first level and a value outside each vocabulary.
    Array2::from_shape_fn((32_769, 3), |(i, j)| match j {
        0 => [19, 11, 7][i % 3],
        1 if i == 0 => BASE + 100_001,
        1 if i % 7 == 0 => BASE - 1,
        1 => BASE + 65_536 + i as u64,
        _ if i % 11 == 0 => 0,
        _ => 42,
    })
}

// Numeric arrays require increasing categories in Python. Object arrays
// allow another order and keep these unsigned keys as exact Python ints.
pub(super) fn objects<'py>(py: Python<'py>, x: &Array2<u64>) -> PyResult<Bound<'py, PyAny>> {
    x.to_pyarray(py).call_method1("astype", ("object",))
}

fn same_inverse(actual: &Array2<Option<u64>>, expected: Bound<'_, PyAny>) -> PyResult<()> {
    let rows = expected
        .call_method0("tolist")?
        .extract::<Vec<Vec<Option<u64>>>>()?;
    assert_eq!(rows.len(), actual.nrows());
    for (a, b) in actual.rows().into_iter().zip(rows) {
        assert_eq!(a.as_slice().unwrap(), b);
    }
    Ok(())
}

pub(super) fn ordinal(py: Python<'_>) -> PyResult<()> {
    let (x, q) = (train(), query());
    let options = PyDict::new(py);
    options.set_item("categories", catalog())?;
    options.set_item("handle_unknown", "use_encoded_value")?;
    options.set_item("unknown_value", -1)?;
    let reference = py
        .import("sklearn.preprocessing")?
        .getattr("OrdinalEncoder")?
        .call((), Some(&options))?
        .call_method1("fit", (objects(py, &x)?,))?;
    let model = OrdinalEncoder::from_declared_categories(catalog()).unwrap();
    model.validate_input(&x).unwrap();
    assert!(model.validate_input(&q).is_err());
    let model = model.with_unknown_value(-1.).unwrap();
    let expected: Vec<Vec<u64>> = reference.getattr("categories_")?.extract()?;
    assert_eq!(model.categories().collect::<Vec<_>>(), expected);
    let codes = reference.call_method1("transform", (objects(py, &q)?,))?;
    let codes: PyReadonlyArray2<'_, f64> = codes.extract()?;
    assert_eq!(model.transform(&q).unwrap(), codes.as_array());

    // Decode raw positions, not the result of either forward transform.
    let probe = Matrix::from_shape_fn((PROBES, 3), |(i, j)| {
        if i % (j + 4) == 0 {
            -1.
        } else {
            [i % 2, (LEVELS - 1) - (i * 37 % LEVELS), 0][j] as f64
        }
    });
    same_inverse(
        &model.inverse_transform(&probe).unwrap(),
        reference.call_method1("inverse_transform", (probe.to_pyarray(py),))?,
    )
}

pub(super) fn one_hot(py: Python<'_>) -> anyhow::Result<()> {
    let (x, q) = (train(), query());
    let (training, queries) = (objects(py, &x)?, objects(py, &q)?);
    let class = py
        .import("sklearn.preprocessing")?
        .getattr("OneHotEncoder")?;
    let options = PyDict::new(py);
    options.set_item("categories", catalog())?;
    options.set_item("handle_unknown", "ignore")?;
    for (drop, name, widths) in [
        (DropCategory::None, None, [2, LEVELS, 1]),
        (DropCategory::First, Some("first"), [1, LEVELS - 1, 0]),
        (DropCategory::IfBinary, Some("if_binary"), [1, LEVELS, 1]),
    ] {
        options.set_item("drop", name)?;
        let reference = class
            .call((), Some(&options))?
            .call_method1("fit", (&training,))?;
        let model = OneHotEncoder::from_declared_categories(catalog(), drop, true).unwrap();
        model.validate_input(&x).unwrap();
        let saved = serde_json::to_vec(&model)?;
        let loaded: OneHotEncoder<u64> = serde_json::from_slice(&saved)?;
        let expected: Vec<Vec<u64>> = reference.getattr("categories_")?.extract()?;
        assert_eq!(loaded.categories().collect::<Vec<_>>(), expected);
        let actual = loaded.transform_sparse(&q).unwrap();
        let sparse = reference.call_method1("transform", (&queries,))?;
        assert_eq!(actual.shape(), sparse.getattr("shape")?.extract()?);
        let (offsets, ids, values) = actual.into_parts();
        assert_eq!(offsets, sparse.getattr("indptr")?.extract::<Vec<usize>>()?);
        assert_eq!(ids, sparse.getattr("indices")?.extract::<Vec<usize>>()?);
        assert_eq!(values, sparse.getattr("data")?.extract::<Vec<f64>>()?);

        // Build disjoint blocks by hand. Empty blocks can mean a dropped
        // baseline or an unknown, even when the last block has zero width.
        let mut offsets = vec![0];
        let mut indices = Vec::new();
        for i in 0..PROBES {
            let mut start = 0;
            for (j, width) in widths.into_iter().enumerate() {
                if width != 0 && i % (j + 4) != 0 {
                    indices.push(start + (i * 37 + j) % width);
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
        same_inverse(
            &loaded.inverse_transform(&probe).unwrap(),
            reference.call_method1("inverse_transform", (csr,))?,
        )?;
    }
    Ok(())
}
