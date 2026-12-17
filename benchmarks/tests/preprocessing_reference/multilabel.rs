use pyo3::{prelude::*, types::PyDict};
use sklearn_rust::{csr::CsrMatrix, preprocessing::MultiLabelBinarizer};

const WIDTH: usize = 131_073;
const ROWS: usize = 32_769;
const FIRST: i64 = 1 << 53;

pub(super) fn compare(py: Python<'_>) -> PyResult<()> {
    assert!(py.import("sklearn")?.getattr("__version__")?.eq("1.10.0")?);
    // 2 × 65,536 = -1 modulo WIDTH, so this visits each ID once.
    let classes: Vec<_> = (0..WIDTH)
        .map(|i| FIRST + ((i * 65_536 + 17) % WIDTH) as i64)
        .collect();
    let options = PyDict::new(py);
    options.set_item("classes", &classes)?;
    options.set_item("sparse_output", true)?;
    let reference = py
        .import("sklearn.preprocessing")?
        .getattr("MultiLabelBinarizer")?
        .call((), Some(&options))?
        .call_method1("fit", (py.None(),))?;
    let model = MultiLabelBinarizer::from_classes(classes).unwrap();
    let saved = serde_json::to_vec(&model).unwrap();
    let model: MultiLabelBinarizer<i64> = serde_json::from_slice(&saved).unwrap();
    assert_eq!(
        model.classes(),
        reference.getattr("classes_")?.extract::<Vec<i64>>()?
    );

    // Leave most classes unused. Adjacent IDs can coincide if cast to f64.
    let query: Vec<_> = (0..ROWS)
        .map(|i| {
            let id = FIRST + (i * 2) as i64;
            match i % 4 {
                0 => vec![],
                1 => vec![id, id],
                _ => vec![id + 1, id, id + 1],
            }
        })
        .collect();
    let expected = reference.call_method1("transform", (&query,))?;
    // Python builds each row from a set. Compare in canonical CSR order.
    expected.call_method0("sort_indices")?;
    let actual = model.transform_sparse(&query).unwrap();
    assert_eq!(actual.shape(), expected.getattr("shape")?.extract()?);
    let (offsets, indices, values) = actual.into_parts();
    assert_eq!(
        offsets,
        expected.getattr("indptr")?.extract::<Vec<usize>>()?
    );
    assert_eq!(
        indices,
        expected.getattr("indices")?.extract::<Vec<usize>>()?
    );
    assert_eq!(values, expected.getattr("data")?.extract::<Vec<f64>>()?);

    // Generate the inverse probe from column positions, not forward results.
    let mut offsets = vec![0];
    let mut indices = Vec::new();
    for i in 0..4_097 {
        if i % 5 != 0 {
            indices.extend([i, WIDTH / 2 + i, WIDTH - 1 - i]);
        }
        offsets.push(indices.len());
    }
    let values = vec![1.; indices.len()];
    let shape = (offsets.len() - 1, WIDTH);
    let csr = py
        .import("scipy.sparse")?
        .getattr("csr_matrix")?
        .call1(((&values, &indices, &offsets), shape))?;
    let expected = reference.call_method1("inverse_transform", (csr,))?;
    let probe = CsrMatrix::new(shape, offsets, indices, values).unwrap();
    assert_eq!(
        model.inverse_transform(&probe).unwrap(),
        expected.extract::<Vec<Vec<i64>>>()?
    );
    Ok(())
}
