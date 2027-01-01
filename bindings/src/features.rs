use super::{Classes, X, Y, invalid, state};
use numpy::{Element, IntoPyArray, PyArray2, PyReadonlyArray1, PyReadonlyArray3, PyReadonlyArray4};
use pyo3::prelude::*;
use sklearn_rust::{
    Matrix,
    csr::{CsrMatrix, Features},
    feature_extraction::{
        PatchExtractor, PatchSelection, TfidfIndex, TfidfOptions, TfidfTransformer,
    },
    preprocessing::Norm,
};

mod dictionary;
pub use dictionary::DictVec;
mod hashing;
pub use hashing::hash_features;
mod windows;
pub use windows::TextWindows;
mod vocabulary;
pub use vocabulary::Vocabulary;

pub(crate) enum Storage<const ALLOW_NAN: bool> {
    Dense(Matrix),
    Sparse(CsrMatrix<ALLOW_NAN>),
}

#[derive(FromPyObject)]
enum CsrIndices<'py> {
    Native(Classes<'py>),
    I32(PyReadonlyArray1<'py, i32>),
    I64(PyReadonlyArray1<'py, i64>),
}

impl CsrIndices<'_> {
    fn into_vec(self, upper_bound: usize) -> Vec<usize> {
        fn widen<T: Element>(
            values: PyReadonlyArray1<'_, T>,
            index: impl Fn(&T) -> usize,
        ) -> Vec<usize> {
            if let Ok(slice) = values.as_slice() {
                return slice.iter().map(index).collect();
            }
            values.as_array().iter().map(index).collect()
        }

        // When the bound fits in an isize, a negative cast lands above it.
        // Use an invalid sentinel when narrowing or checking a wider bound.
        let ordinary = upper_bound <= isize::MAX as usize;
        match self {
            Self::Native(values) => values.as_array().to_vec(),
            Self::I32(values) if ordinary => widen(values, |&value| value as usize),
            Self::I64(values) if ordinary && usize::BITS == 64 => {
                widen(values, |&value| value as usize)
            }
            Self::I32(values) => widen(values, |&value| {
                usize::try_from(value).unwrap_or(usize::MAX)
            }),
            Self::I64(values) => widen(values, |&value| {
                usize::try_from(value).unwrap_or(usize::MAX)
            }),
        }
    }
}

// PyO3 classes must be concrete. Keep the two constructors distinct:
// only estimators accepting MissingInput can ever see stored CSR NaNs.
macro_rules! input {
    ($name:ident, $allow_nan:literal, $constructor:ident) => {
        /// Own the input while Rust runs outside the interpreter.
        #[pyclass(frozen)]
        pub struct $name(pub(crate) Storage<$allow_nan>);

        #[pymethods]
        impl $name {
            #[new]
            fn new(x: X<'_>) -> Self {
                let x = x.as_array();
                // VarianceThreshold follows np.nanvar's memory-order copy.
                // ndarray otherwise packs a padded column-major view by rows.
                let strides = x.strides();
                let owned = if $allow_nan
                    && strides[0] != 0
                    && strides[0].unsigned_abs() < strides[1].unsigned_abs()
                {
                    x.t().to_owned().reversed_axes()
                } else {
                    x.to_owned()
                };
                Self(Storage::Dense(owned))
            }

            #[staticmethod]
            fn csr(
                py: Python<'_>,
                shape: (usize, usize),
                offsets: CsrIndices<'_>,
                indices: CsrIndices<'_>,
                values: Y<'_>,
            ) -> PyResult<Self> {
                let values = values.as_array();
                let offsets = offsets.into_vec(values.len());
                let indices = indices.into_vec(shape.1);
                let values = values.to_vec();
                py.detach(move || CsrMatrix::$constructor(shape, offsets, indices, values))
                    .map(|x| Self(Storage::Sparse(x)))
                    .map_err(invalid)
            }

            #[getter]
            fn shape(&self) -> (usize, usize) {
                match &self.0 {
                    Storage::Dense(x) => x.dim(),
                    Storage::Sparse(x) => x.shape(),
                }
            }
        }
    };
}
input!(Input, false, new);
input!(MissingInput, true, with_missing);

impl Input {
    pub fn view(&self) -> Features<'_> {
        match &self.0 {
            Storage::Dense(x) => x.into(),
            Storage::Sparse(x) => x.into(),
        }
    }
}

pub(crate) fn output<const ALLOW_NAN: bool>(
    py: Python<'_>,
    x: CsrMatrix<ALLOW_NAN>,
    sparse: bool,
) -> PyResult<Bound<'_, PyAny>> {
    if !sparse {
        return Ok(py.detach(move || x.to_dense()).into_pyarray(py).into_any());
    }
    sparse_output(py, x.shape(), x.into_parts())
}

pub(crate) fn sparse_output<T: numpy::Element>(
    py: Python<'_>,
    shape: (usize, usize),
    (offsets, indices, data): (Vec<usize>, Vec<usize>, Vec<T>),
) -> PyResult<Bound<'_, PyAny>> {
    let arrays = (
        data.into_pyarray(py),
        indices.into_pyarray(py),
        offsets.into_pyarray(py),
    );
    Ok((arrays, shape).into_pyobject(py)?.into_any())
}

type Weighting<'a> = (Option<&'a str>, bool, bool, bool);

fn text_norm(norm: Option<&str>) -> PyResult<Option<Norm>> {
    Ok(match norm {
        Some("l1") => Some(Norm::L1),
        Some("l2") => Some(Norm::L2),
        None => None,
        _ => return Err(invalid("expected norm='l1', 'l2' or None")),
    })
}

fn weighting((norm, use_idf, smooth_idf, sublinear_tf): Weighting<'_>) -> PyResult<TfidfOptions> {
    Ok(TfidfOptions {
        norm: text_norm(norm)?,
        use_idf,
        smooth_idf,
        sublinear_tf,
    })
}

#[pyclass(frozen, module = "sklearn_rust._native")]
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Tfidf(TfidfTransformer);
#[pymethods]
impl Tfidf {
    fn __deepcopy__(&self, py: Python<'_>, _memo: &Bound<'_, PyAny>) -> Self {
        py.detach(|| Self(self.0.clone()))
    }

    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<state::Reduction<'py>> {
        state::reduce(py, self)
    }

    #[new]
    #[pyo3(signature = (x, options, single=None))]
    fn new(
        py: Python<'_>,
        x: &Input,
        options: Weighting<'_>,
        single: Option<Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let options = weighting(options)?;
        if let Some(calc) = single.filter(|_| options.use_idf) {
            let (rows, width) = x.view().shape();
            let df = py
                .detach(|| TfidfTransformer::document_frequencies(x.view()))
                .map_err(invalid)?;
            let weights = calc
                .call1((rows, df.into_pyarray(py), options.smooth_idf))?
                .extract()?;
            return TfidfTransformer::from_idf(
                width,
                options,
                sklearn_rust::Vector::from_vec(weights),
            )
            .map(Self)
            .map_err(invalid);
        }
        py.detach(|| TfidfTransformer::fit_with_options(x.view(), options))
            .map(Self)
            .map_err(invalid)
    }
    fn idf(&self) -> Vec<f64> {
        self.0.idf().to_vec()
    }
    fn index(&self, py: Python<'_>, x: &Input) -> PyResult<TfidfPostings> {
        py.detach(|| self.0.index(x.view()))
            .map(TfidfPostings)
            .map_err(invalid)
    }
    fn transform<'py>(
        &self,
        py: Python<'py>,
        x: &Input,
        sparse: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        if sparse {
            let parts = py
                .detach(|| self.0.sparse_parts(x.view()))
                .map_err(invalid)?;
            sparse_output(py, x.view().shape(), parts)
        } else {
            let z = py.detach(|| self.0.transform(x.view())).map_err(invalid)?;
            Ok(z.into_pyarray(py).into_any())
        }
    }
}

type Matches<'py> = (Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<usize>>);

#[pyclass(frozen, module = "sklearn_rust._native")]
#[derive(serde::Serialize, serde::Deserialize)]
pub struct TfidfPostings(TfidfIndex);

#[pymethods]
impl TfidfPostings {
    #[staticmethod]
    fn bm25(py: Python<'_>, x: &Input) -> PyResult<Self> {
        py.detach(|| TfidfIndex::bm25(x.view()))
            .map(Self)
            .map_err(invalid)
    }

    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<state::Reduction<'py>> {
        state::reduce(py, self)
    }

    #[getter]
    fn n_documents(&self) -> usize {
        self.0.n_documents()
    }

    fn top_k<'py>(&self, py: Python<'py>, x: &Input, k: usize) -> PyResult<Matches<'py>> {
        let (scores, ids) = py.detach(|| self.0.top_k(x.view(), k)).map_err(invalid)?;
        Ok((scores.into_pyarray(py), ids.into_pyarray(py)))
    }
}

#[pyfunction]
pub fn extract_patches<'py>(
    py: Python<'py>,
    images: PyReadonlyArray4<'_, f64>,
    patch_size: (usize, usize),
    sample: Option<(usize, u32)>,
    positions: Option<PyReadonlyArray3<'_, usize>>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let images = images.as_array().as_standard_layout().into_owned();
    let positions = positions.map(|x| x.as_array().to_owned());
    let selection = match (sample, positions.as_ref()) {
        (None, None) => PatchSelection::All,
        (Some((max, seed)), None) => PatchSelection::Count { max, seed },
        (None, Some(indices)) => PatchSelection::Positions(indices.view()),
        _ => {
            return Err(invalid(
                "expected either a sample or explicit patch positions",
            ));
        }
    };
    Ok(py
        .detach(|| {
            PatchExtractor(patch_size.0, patch_size.1).transform_batch(images.view(), selection)
        })
        .map_err(invalid)?
        .into_pyarray(py))
}
