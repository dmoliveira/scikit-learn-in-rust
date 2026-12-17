use super::{Classes, X, Y, invalid, state};
use numpy::{IntoPyArray, PyArray2};
use pyo3::prelude::*;
use sklearn_rust::{
    Matrix,
    csr::{CsrMatrix, Features},
    feature_extraction::{
        CountVectorizer, DictVectorizer, FeatureHasher, HashingVectorizer, PatchExtractor, Record,
        TfidfOptions, TfidfTransformer, TfidfVectorizer,
    },
    preprocessing::Norm,
};

pub(crate) enum Storage<const ALLOW_NAN: bool> {
    Dense(Matrix),
    Sparse(CsrMatrix<ALLOW_NAN>),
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
                offsets: Classes<'_>,
                indices: Classes<'_>,
                values: Y<'_>,
            ) -> PyResult<Self> {
                let offsets = offsets.as_array().to_vec();
                let indices = indices.as_array().to_vec();
                let values = values.as_array().to_vec();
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

fn weighting((norm, use_idf, smooth_idf, sublinear_tf): Weighting<'_>) -> PyResult<TfidfOptions> {
    Ok(TfidfOptions {
        norm: match norm {
            Some("l1") => Some(Norm::L1),
            Some("l2") => Some(Norm::L2),
            None => None,
            _ => return Err(invalid("expected norm='l1', 'l2' or None")),
        },
        use_idf,
        smooth_idf,
        sublinear_tf,
    })
}

#[derive(Clone, serde::Serialize, serde::Deserialize)]
enum Words {
    Counts(CountVectorizer),
    Weighted(TfidfVectorizer),
}

#[pyclass(frozen, module = "sklearn_rust._native")]
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Vocabulary(Words);

#[pymethods]
impl Vocabulary {
    fn __deepcopy__(&self, py: Python<'_>, _memo: &Bound<'_, PyAny>) -> Self {
        py.detach(|| Self(self.0.clone()))
    }

    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<state::Reduction<'py>> {
        state::reduce(py, self)
    }

    #[new]
    fn new(py: Python<'_>, docs: Vec<String>, options: Option<Weighting<'_>>) -> PyResult<Self> {
        let options = options.map(weighting).transpose()?;
        py.detach(move || {
            if let Some(options) = options {
                TfidfVectorizer::fit_with_options(&docs, options).map(Words::Weighted)
            } else {
                CountVectorizer::fit(&docs).map(Words::Counts)
            }
        })
        .map(Self)
        .map_err(invalid)
    }
    fn terms(&self) -> Vec<String> {
        match &self.0 {
            Words::Counts(m) => m.dictionary.vocabulary.clone(),
            Words::Weighted(m) => m.dictionary.vocabulary.clone(),
        }
    }
    fn idf(&self) -> Option<Vec<f64>> {
        match &self.0 {
            Words::Counts(_) => None,
            Words::Weighted(m) => Some(m.idf().to_vec()),
        }
    }
    #[pyo3(signature = (docs, sparse, binary=false))]
    fn transform<'py>(
        &self,
        py: Python<'py>,
        docs: Vec<String>,
        sparse: bool,
        binary: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        // CountVectorizer accepts a zero-row query. Keep the native CSR
        // positive-dimension invariant and use the fitted vocabulary width.
        if docs.is_empty()
            && let Words::Counts(m) = &self.0
        {
            let shape = (0, m.dictionary.vocabulary.len());
            return if sparse {
                sparse_output::<f64>(py, shape, (vec![0], vec![], vec![]))
            } else {
                Ok(Matrix::zeros(shape).into_pyarray(py).into_any())
            };
        }
        let x = py
            .detach(move || match &self.0 {
                Words::Counts(m) => m.transform_sparse_with(&docs, binary),
                Words::Weighted(m) => m.transform_sparse_with(&docs, binary),
            })
            .map_err(invalid)?;
        output(py, x, sparse)
    }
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
    fn new(py: Python<'_>, x: &Input, options: Weighting<'_>) -> PyResult<Self> {
        let options = weighting(options)?;
        py.detach(|| TfidfTransformer::fit_with_options(x.view(), options))
            .map(Self)
            .map_err(invalid)
    }
    fn idf(&self) -> Vec<f64> {
        self.0.idf().to_vec()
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

#[pyclass(frozen, module = "sklearn_rust._native")]
#[derive(serde::Serialize, serde::Deserialize)]
pub struct DictVec(DictVectorizer);

#[pymethods]
impl DictVec {
    fn __deepcopy__(&self, py: Python<'_>, _memo: &Bound<'_, PyAny>) -> Self {
        py.detach(|| Self(self.0.clone()))
    }

    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<state::Reduction<'py>> {
        state::reduce(py, self)
    }

    #[new]
    fn new(py: Python<'_>, rows: Vec<Record>) -> Self {
        py.detach(move || Self(DictVectorizer::fit(&rows)))
    }

    #[staticmethod]
    fn fit_transform(
        py: Python<'_>,
        rows: Vec<Record>,
        sparse: bool,
    ) -> PyResult<(Self, Bound<'_, PyAny>)> {
        let model = py.detach(|| Self(DictVectorizer::fit(&rows)));
        let encoded = model.transform(py, rows, sparse)?;
        Ok((model, encoded))
    }

    fn vocabulary(&self) -> Vec<String> {
        self.0.vocabulary.clone()
    }

    #[pyo3(signature = (rows, sparse=false))]
    fn transform<'py>(
        &self,
        py: Python<'py>,
        rows: Vec<Record>,
        sparse: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        if rows.is_empty() {
            return Err(invalid("Sample sequence X is empty."));
        }
        if sparse {
            let shape = (rows.len(), self.0.vocabulary.len());
            let parts = py.detach(move || self.0.sparse_parts(&rows));
            sparse_output(py, shape, parts)
        } else {
            let x = py.detach(move || self.0.transform(&rows));
            Ok(x.into_pyarray(py).into_any())
        }
    }
}

#[pyfunction]
pub fn hash_features<'py>(
    py: Python<'py>,
    rows: Vec<Record>,
    n_features: usize,
    sparse: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let x = py
        .detach(|| FeatureHasher(n_features).transform_sparse(&rows))
        .map_err(invalid)?;
    output(py, x, sparse)
}

#[pyfunction]
pub fn hash_text<'py>(
    py: Python<'py>,
    docs: Vec<String>,
    n_features: usize,
    sparse: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let x = py
        .detach(|| HashingVectorizer(n_features).transform_sparse(&docs))
        .map_err(invalid)?;
    output(py, x, sparse)
}

#[pyfunction]
#[pyo3(signature = (image, patch_size, channels=1, positions=None))]
pub fn extract_patches<'py>(
    py: Python<'py>,
    image: X<'_>,
    patch_size: (usize, usize),
    channels: usize,
    positions: Option<Classes<'_>>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let image = image.as_array().to_owned();
    let positions = positions.map(|ids| ids.as_array().to_vec());
    Ok(py
        .detach(|| {
            PatchExtractor(patch_size.0, patch_size.1).transform_interleaved(
                &image,
                channels,
                positions.as_deref(),
            )
        })
        .map_err(invalid)?
        .into_pyarray(py))
}
