//! Own split indices before releasing the interpreter. A splitter may reuse
//! its output buffers, so snapshot each pair before requesting the next one.
use super::{Classes, invalid};
use numpy::{IntoPyArray, PyArray1};
use pyo3::{exceptions::PyIndexError, prelude::*};
use sklearn_rust::model_selection::{Split, k_fold};

#[pyfunction]
pub fn sample_parameter_indices(size: usize, n_iter: usize, seed: u32) -> PyResult<Vec<usize>> {
    sklearn_rust::model_selection::sample_parameter_indices(size, n_iter, seed).map_err(invalid)
}

type Indices<'py> = Bound<'py, PyArray1<isize>>;

/// A replayable sequence. Python owns each yielded array; the plan owns no indices.
#[pyclass(frozen)]
pub struct PlainFolds {
    rows: usize,
    count: usize,
}

#[pymethods]
impl PlainFolds {
    #[new]
    fn new(rows: usize, count: usize) -> PyResult<Self> {
        let _ = k_fold(rows, count).map_err(invalid)?;
        Ok(Self { rows, count })
    }

    fn __len__(&self) -> usize {
        self.count
    }

    #[getter]
    fn index_bytes(&self) -> usize {
        0
    }

    fn __getitem__<'py>(
        &self,
        py: Python<'py>,
        index: isize,
    ) -> PyResult<(Indices<'py>, Indices<'py>)> {
        let out_of_range = || PyIndexError::new_err("fold index out of range");
        let index = if index < 0 {
            self.count
                .checked_add_signed(index)
                .ok_or_else(out_of_range)?
        } else {
            index as usize
        };
        let fold = k_fold(self.rows, self.count)
            .map_err(invalid)?
            .nth(index)
            .ok_or_else(out_of_range)?;
        // k_fold checked the allocation bound, so every index fits np.intp.
        let array = |rows: Vec<usize>| {
            rows.into_iter()
                .map(|i| i as isize)
                .collect::<Vec<_>>()
                .into_pyarray(py)
        };
        Ok((array(fold.train), array(fold.test)))
    }
}

#[pyclass(frozen)]
pub struct Splits(Vec<Split>);

#[pymethods]
impl Splits {
    #[new]
    fn new(pairs: &Bound<'_, PyAny>) -> PyResult<Self> {
        let mut splits = Vec::new();
        for pair in pairs.try_iter()? {
            let pair = pair?;
            let (train, test): (Classes<'_>, Classes<'_>) = pair.extract()?;
            splits.push(Split {
                train: train.as_array().to_vec(),
                test: test.as_array().to_vec(),
            });
        }
        if splits.is_empty() {
            return Err(invalid("expected at least one validation split"));
        }
        Ok(Self(splits))
    }

    fn __len__(&self) -> usize {
        self.0.len()
    }
}

#[derive(FromPyObject)]
pub enum Cv<'py> {
    Count(usize),
    Explicit(PyRef<'py, Splits>),
}

impl Cv<'_> {
    pub fn parts(&self) -> (usize, Option<&[Split]>) {
        match self {
            Self::Count(count) => (*count, None),
            Self::Explicit(splits) => (splits.0.len(), Some(&splits.0)),
        }
    }
}
