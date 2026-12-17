//! Plain numeric records can stay in Python. Borrow keys for lookup and
//! write only known readings, preserving their signed or unsigned type.
use super::{invalid, sparse_output, state};
use bytemuck::{Zeroable, allocation::try_zeroed_vec};
use numpy::{Element, IntoPyArray, ndarray::Array2};
use pyo3::{
    exceptions::PyTypeError,
    prelude::*,
    types::{PyBool, PyDict, PyFloat, PyInt, PySet, PyString},
};
use sklearn_rust::feature_extraction::DictVectorizer;
use std::collections::HashMap;

#[pyclass(frozen, module = "sklearn_rust._native")]
#[derive(serde::Serialize, serde::Deserialize)]
pub struct DictVec(DictVectorizer);

// A TypeError asks the wrapper to expand categories, custom numbers and
// mixed keys. Never call a conversion hook or consume a tag iterator here:
// a later row may still require that fallback.
fn plain<'a, 'py>(
    key: &'a Bound<'py, PyAny>,
    value: &Bound<'py, PyAny>,
) -> PyResult<&'a Bound<'py, PyString>> {
    if value.is_exact_instance_of::<PyFloat>()
        || value.is_exact_instance_of::<PyInt>()
        || value.is_exact_instance_of::<PyBool>()
        || value.is_none()
    {
        Ok(key.cast_exact::<PyString>()?)
    } else {
        Err(PyTypeError::new_err("expected a plain numeric reading"))
    }
}

#[pymethods]
impl DictVec {
    fn __deepcopy__(&self, py: Python<'_>, _memo: &Bound<'_, PyAny>) -> Self {
        py.detach(|| Self(self.0.clone()))
    }

    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<state::Reduction<'py>> {
        state::reduce(py, self)
    }

    #[new]
    fn new(py: Python<'_>, rows: &Bound<'_, PyAny>) -> PyResult<Self> {
        // Python strings already cache their hashes. Copy each unique
        // name once and never convert a training value just to learn keys.
        let names = PySet::empty(py)?;
        for row in rows.try_iter()? {
            for (key, value) in row?.cast_exact::<PyDict>()? {
                names.add(plain(&key, &value)?)?;
            }
        }
        let names = names
            .iter()
            .map(|key| key.extract())
            .collect::<PyResult<_>>()?;
        Ok(Self::from_names(py, names))
    }

    #[staticmethod]
    fn from_names(py: Python<'_>, mut vocabulary: Vec<String>) -> Self {
        py.detach(move || {
            vocabulary.sort_unstable();
            vocabulary.dedup();
            Self(DictVectorizer { vocabulary })
        })
    }

    #[staticmethod]
    #[pyo3(signature = (rows, sparse, kind="f"))]
    fn fit_transform<'py>(
        py: Python<'py>,
        rows: &Bound<'py, PyAny>,
        sparse: bool,
        kind: &str,
    ) -> PyResult<(Self, Bound<'py, PyAny>)> {
        let model = Self::new(py, rows)?;
        let encoded = model.transform(py, rows, sparse, kind)?;
        Ok((model, encoded))
    }

    fn vocabulary(&self) -> Vec<String> {
        self.0.vocabulary.clone()
    }

    fn restrict(&self, py: Python<'_>, columns: Vec<usize>) -> PyResult<(Self, Vec<usize>)> {
        let (model, order) = py.detach(|| self.0.restrict(&columns)).map_err(invalid)?;
        Ok((Self(model), order))
    }

    #[pyo3(signature = (rows, sparse=false, kind="f"))]
    fn transform<'py>(
        &self,
        py: Python<'py>,
        rows: &Bound<'py, PyAny>,
        sparse: bool,
        kind: &str,
    ) -> PyResult<Bound<'py, PyAny>> {
        match kind {
            "i" => self.encode(py, rows, sparse, |v| v.extract::<i64>()),
            "u" => self.encode(py, rows, sparse, |v| v.extract::<u64>()),
            "f" => self.encode(py, rows, sparse, |v| {
                if v.is_none() {
                    Ok(f64::NAN)
                } else {
                    v.extract::<f64>()
                }
            }),
            _ => Err(invalid("unknown dictionary reading type")),
        }
    }
}

impl DictVec {
    fn encode<'py, T: Element + Zeroable + Copy>(
        &self,
        py: Python<'py>,
        rows: &Bound<'py, PyAny>,
        sparse: bool,
        read: impl Fn(&Bound<'py, PyAny>) -> PyResult<T>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let vocabulary = &self.0.vocabulary;
        let (n, width) = (rows.len()?, vocabulary.len());
        if n == 0 {
            return Err(invalid("Sample sequence X is empty."));
        }
        // A small query on a wide dictionary should not construct another
        // full index. Amortize a borrowed index only across a large batch.
        let index = (n >= width).then(|| {
            vocabulary
                .iter()
                .enumerate()
                .map(|(j, key)| (key.as_str(), j))
                .collect::<HashMap<_, _>>()
        });
        let too_large = "dense dictionary matrix too large";
        let mut values = if sparse {
            Vec::new()
        } else {
            let len = n.checked_mul(width).ok_or_else(|| invalid(too_large))?;
            try_zeroed_vec::<T>(len).map_err(|_| invalid(too_large))?
        };
        let mut offsets = vec![0];
        let mut indices = Vec::new();
        let mut entries = Vec::new();
        let mut count = 0;
        for row in rows.try_iter()? {
            if count == n {
                return Err(invalid("dictionary batch changed size"));
            }
            for (key, value) in row?.cast_exact::<PyDict>()? {
                // An unknown raw key can still expand to a known category.
                let name = plain(&key, &value)?.to_str()?;
                let column = match &index {
                    Some(index) => index.get(name).copied(),
                    None => vocabulary.binary_search_by(|s| s.as_str().cmp(name)).ok(),
                };
                if let Some(j) = column {
                    let value = read(&value)?;
                    if sparse {
                        entries.push((j, value));
                    } else {
                        values[count * width + j] = value;
                    }
                }
            }
            if sparse {
                entries.sort_unstable_by_key(|e| e.0);
                for (j, value) in entries.drain(..) {
                    indices.push(j);
                    values.push(value);
                }
                offsets.push(indices.len());
            }
            count += 1;
        }
        if count != n {
            return Err(invalid("dictionary batch changed size"));
        }
        if sparse {
            sparse_output(py, (n, width), (offsets, indices, values))
        } else {
            let result =
                Array2::from_shape_vec((n, width), values).map_err(|_| invalid(too_large))?;
            Ok(result.into_pyarray(py).into_any())
        }
    }
}
