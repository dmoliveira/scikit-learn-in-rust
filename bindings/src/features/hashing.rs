//! Hash while the current Python row is still valid. A generator can reuse
//! the same dictionary, pair or byte key on its next iteration.
use super::{invalid, sparse_output};
use pyo3::{
    exceptions::PyTypeError,
    prelude::*,
    types::{PyBytes, PyDict, PyString, PyTuple},
};
use sklearn_rust::feature_extraction::FeatureHasher;

struct Contributions {
    hasher: FeatureHasher,
    alternate_sign: bool,
    indices: Vec<usize>,
    values: Vec<f64>,
}

impl Contributions {
    fn push(&mut self, bytes: &[u8], value: f64) -> PyResult<()> {
        let (column, sign) = self
            .hasher
            .hash_bytes(bytes, self.alternate_sign)
            .map_err(invalid)?;
        self.indices.push(column);
        self.values.push(value * sign);
        Ok(())
    }

    fn numeric(&mut self, key: &Bound<'_, PyAny>, value: f64) -> PyResult<()> {
        if value == 0. {
            return Ok(());
        }
        if !value.is_finite() {
            return Err(invalid("feature values must be finite"));
        }
        if let Ok(text) = key.cast::<PyString>() {
            self.push(text.to_str()?.as_bytes(), value)
        } else if let Ok(bytes) = key.cast::<PyBytes>() {
            self.push(bytes.as_bytes(), value)
        } else {
            Err(PyTypeError::new_err("feature names must be strings"))
        }
    }

    fn pair(&mut self, key: &Bound<'_, PyAny>, value: &Bound<'_, PyAny>) -> PyResult<()> {
        if let Ok(text) = value.cast::<PyString>() {
            let name = format!("{}={}", key.str()?.to_str()?, text.to_str()?);
            self.push(name.as_bytes(), 1.)
        } else {
            self.numeric(key, value.extract()?)
        }
    }

    fn pairs(&mut self, row: &Bound<'_, PyAny>) -> PyResult<()> {
        for pair in row.try_iter()? {
            let pair = pair?;
            if let Ok(tuple) = pair.cast_exact::<PyTuple>() {
                if tuple.len() != 2 {
                    return Err(invalid("expected a (name, value) pair"));
                }
                self.pair(&tuple.get_item(0)?, &tuple.get_item(1)?)?;
            } else {
                let mut items = pair.try_iter()?;
                let Some(key) = items.next().transpose()? else {
                    return Err(invalid("empty feature pair"));
                };
                let Some(value) = items.next().transpose()? else {
                    return Err(invalid("missing feature value"));
                };
                if items.next().transpose()?.is_some() {
                    return Err(invalid("expected a (name, value) pair"));
                }
                self.pair(&key, &value)?;
            }
        }
        Ok(())
    }
}

/// Return the signed contributions in input order. A cast to the requested
/// NumPy dtype has to happen *before* reducing duplicate coordinates.
#[pyfunction]
pub fn hash_features<'py>(
    py: Python<'py>,
    rows: &Bound<'py, PyAny>,
    n_features: usize,
    input_type: &str,
    alternate_sign: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let mut out = Contributions {
        hasher: FeatureHasher(n_features),
        alternate_sign,
        indices: Vec::new(),
        values: Vec::new(),
    };
    let mut offsets = vec![0];
    for row in rows.try_iter()? {
        let row = row?;
        match input_type {
            "dict" => {
                // Use Python's iterator: a custom __float__ can even mutate
                // the mapping. Let the iterator report that as a Python error.
                let items = if !row.is_exact_instance_of::<PyDict>() && row.hasattr("iteritems")? {
                    row.call_method0("iteritems")?
                } else {
                    row.call_method0("items")?
                };
                out.pairs(&items)?;
            }
            "pair" => out.pairs(&row)?,
            "string" => {
                if row.is_instance_of::<PyString>() || row.is_instance_of::<PyBytes>() {
                    return Err(invalid(
                        "Samples can not be a single string. Pass an iterable of iterables of strings.",
                    ));
                }
                for key in row.try_iter()? {
                    out.numeric(&key?, 1.)?;
                }
            }
            _ => return Err(invalid("unknown input_type")),
        }
        offsets.push(out.indices.len());
    }
    if offsets.len() == 1 {
        return Err(invalid("Cannot vectorize empty sequence."));
    }
    sparse_output(
        py,
        (offsets.len() - 1, n_features),
        (offsets, out.indices, out.values),
    )
}
