use super::{CatVal, cat_to_py, cats_to_py, extract_cat};
use crate::{
    features::{Input, sparse_output},
    invalid, state,
};
use numpy::IntoPyArray;
use pyo3::{
    exceptions::PyTypeError,
    prelude::*,
    types::{PyList, PySet, PyString, PyTuple},
};
use sklearn_rust::{Array2, preprocessing::MultiLabelBinarizer};

// Keep the original scalar CBOR representation. A tuple is one label,
// distinct from both its elements and the string spelling of that tuple.
#[derive(Clone, PartialEq, PartialOrd, serde::Serialize, serde::Deserialize)]
#[serde(untagged)]
enum Label {
    Scalar(CatVal),
    Tuple(Vec<CatVal>),
}

fn scalar(item: &Bound<'_, PyAny>) -> PyResult<CatVal> {
    let key = extract_cat(item)?;
    if matches!(key, CatVal::Text(_)) && !item.is_instance_of::<PyString>() {
        return Err(PyTypeError::new_err("expected a scalar label"));
    }
    Ok(key)
}

fn read_row(row: &Bound<'_, PyAny>, values: &mut Vec<Label>) -> PyResult<()> {
    values.clear();
    for v in row.try_iter()? {
        let item = v?;
        let label = if let Ok(tuple) = item.cast::<PyTuple>() {
            Label::Tuple(tuple.iter().map(|v| scalar(&v)).collect::<PyResult<_>>()?)
        } else {
            Label::Scalar(scalar(&item)?)
        };
        values.push(label);
    }
    Ok(())
}

impl Label {
    fn to_py<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        match self {
            Self::Scalar(v) => cat_to_py(py, v),
            Self::Tuple(v) => Ok(cats_to_py(py, v)?.to_tuple().into_any()),
        }
    }
}

fn labels<'py>(py: Python<'py>, values: &[Label]) -> PyResult<Bound<'py, PyList>> {
    let list = PyList::empty(py);
    for v in values {
        list.append(v.to_py(py)?)?;
    }
    Ok(list)
}

type Vocabulary = MultiLabelBinarizer<Label>;

// The Python API uses integer indicators and permits zero-sized axes.
// Collect only their positions, then allocate one dense or CSR output.
struct Indicators {
    offsets: Vec<usize>,
    indices: Vec<usize>,
    active: Vec<usize>,
}

impl Indicators {
    fn new() -> Self {
        Self {
            offsets: vec![0],
            indices: Vec::new(),
            active: Vec::new(),
        }
    }

    fn push<'a>(
        &mut self,
        model: &Vocabulary,
        row: &'a [Label],
        unknown: impl FnMut(&'a Label),
    ) -> PyResult<()> {
        model
            .active_columns(row, &mut self.active, unknown)
            .map_err(invalid)?;
        self.indices.extend_from_slice(&self.active);
        self.offsets.push(self.indices.len());
        Ok(())
    }

    fn output(self, py: Python<'_>, width: usize, sparse: bool) -> PyResult<Bound<'_, PyAny>> {
        let Self {
            offsets, indices, ..
        } = self;
        let shape = (offsets.len() - 1, width);
        if sparse {
            let ones = vec![1_i64; indices.len()];
            return sparse_output(py, shape, (offsets, indices, ones));
        }
        let dense = py.detach(|| {
            let mut z = Array2::<i64>::zeros(shape);
            for (i, bounds) in offsets.windows(2).enumerate() {
                for &j in &indices[bounds[0]..bounds[1]] {
                    z[[i, j]] = 1;
                }
            }
            z
        });
        Ok(dense.into_pyarray(py).into_any())
    }
}

#[pyclass(frozen, module = "sklearn_rust._native")]
#[derive(serde::Serialize, serde::Deserialize)]
pub struct MultiLabelBin(#[serde(deserialize_with = "restore_vocabulary")] Vocabulary);

fn restore_vocabulary<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Vocabulary, D::Error> {
    // The earlier wrapper used None only for a zero-width axis.
    match <Option<Vocabulary> as serde::Deserialize>::deserialize(d)? {
        Some(model) => Ok(model),
        None => Vocabulary::from_classes(vec![]).map_err(serde::de::Error::custom),
    }
}

#[pymethods]
impl MultiLabelBin {
    fn __deepcopy__(&self, py: Python<'_>, _memo: &Bound<'_, PyAny>) -> Self {
        py.detach(|| Self(self.0.clone()))
    }

    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<state::Reduction<'py>> {
        state::reduce(py, self)
    }

    /// No target argument: declaring the columns must not start a generator.
    #[staticmethod]
    fn from_classes(py: Python<'_>, classes: &Bound<'_, PyAny>) -> PyResult<Self> {
        let mut values = Vec::new();
        read_row(classes, &mut values)?;
        py.detach(|| Vocabulary::from_classes(values))
            .map(Self)
            .map_err(|_| invalid("The classes argument contains duplicate classes. Remove these duplicates before passing them to MultiLabelBinarizer."))
    }

    /// Retain one-shot rows only while discovering and applying a vocabulary.
    #[staticmethod]
    fn fit<'py>(
        py: Python<'py>,
        rows: &Bound<'_, PyAny>,
        sparse: Option<bool>,
    ) -> PyResult<(Self, Option<Bound<'py, PyAny>>)> {
        let mut data = Vec::new();
        for row in rows.try_iter()? {
            let mut values = Vec::new();
            read_row(&row?, &mut values)?;
            data.push(values);
        }
        let model = py
            .detach(|| {
                if data.iter().all(Vec::is_empty) {
                    Vocabulary::from_classes(Vec::new())
                } else {
                    Vocabulary::fit(&data)
                }
            })
            .map_err(invalid)?;
        let output = if let Some(sparse) = sparse {
            let mut z = Indicators::new();
            py.detach(|| data.iter().try_for_each(|row| z.push(&model, row, |_| {})))?;
            Some(z.output(py, model.classes().len(), sparse)?)
        } else {
            None
        };
        Ok((Self(model), output))
    }

    fn classes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        labels(py, self.0.classes())
    }

    fn transform<'py>(
        &self,
        py: Python<'py>,
        rows: &Bound<'_, PyAny>,
        sparse: bool,
    ) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PySet>)> {
        let mut z = Indicators::new();
        let mut values = Vec::new();
        let unknown = PySet::empty(py)?;
        for row in rows.try_iter()? {
            // Finish this row before asking for the next one: the iterator
            // may reuse a mutable list or return another one-shot iterator.
            read_row(&row?, &mut values)?;
            let mut missed = Vec::new();
            z.push(&self.0, &values, |v| missed.push(v))?;
            for v in missed {
                unknown.add(v.to_py(py)?)?;
            }
        }
        Ok((z.output(py, self.0.classes().len(), sparse)?, unknown))
    }

    fn inverse<'py>(&self, py: Python<'py>, x: &Input) -> PyResult<Bound<'py, PyList>> {
        let rows = py
            .detach(|| self.0.inverse_transform(x.view()))
            .map_err(invalid)?;
        let outer = PyList::empty(py);
        for row in rows {
            outer.append(labels(py, &row)?)?;
        }
        Ok(outer)
    }
}
