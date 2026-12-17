//! One document at a time, with a hash index rebuilt from checked column names.
use super::{
    Classes, TextWindows, Tfidf, Weighting, invalid, output, sparse_output, state, weighting,
};
use bytemuck::{Zeroable, allocation::try_zeroed_vec};
use numpy::{Element, IntoPyArray, PyReadwriteArray1, ndarray::Array2};
use pyo3::{prelude::*, types::PyString};
use serde::{Deserialize, Serialize};
use sklearn_rust::{
    Matrix, Vector,
    csr::CsrMatrix,
    feature_extraction::{
        CountVectorizer, DocumentFrequency, HashingOptions, TermIndex, TermQuery, TfidfTransformer,
        TfidfVectorizer, VocabularyBuilder, VocabularyFit,
    },
    preprocessing::Norm,
};

#[pyclass(frozen, skip_from_py_object, module = "sklearn_rust._native")]
#[derive(Clone)]
pub struct Vocabulary {
    index: TermIndex,
    weights: Option<TfidfTransformer>,
}

// Keep the original two schema-1 encodings strict. A declared order, an
// empty token from a callback, or an unobserved unsmoothed term needs a
// separate representation; none was possible for legacy learned words.
impl Serialize for Vocabulary {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        #[derive(Serialize)]
        enum Saved<'a> {
            Counts(Vec<&'a str>),
            Weighted {
                dictionary: Vec<&'a str>,
                weighting: &'a TfidfTransformer,
            },
            Declared {
                terms: Vec<&'a str>,
                weights: &'a Option<TfidfTransformer>,
            },
        }
        let terms = self.index.terms();
        let ordinary = !terms[0].is_empty() && terms.is_sorted();
        match &self.weights {
            None if ordinary => Saved::Counts(terms),
            Some(weighting) if ordinary && weighting.idf().iter().all(|v| v.is_finite()) => {
                Saved::Weighted {
                    dictionary: terms,
                    weighting,
                }
            }
            weights => Saved::Declared { terms, weights },
        }
        .serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for Vocabulary {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        use serde::de::Error;
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        enum Saved {
            Counts(CountVectorizer),
            Weighted(TfidfVectorizer),
            Declared {
                terms: Vec<String>,
                weights: Option<TfidfTransformer>,
            },
        }
        let (terms, weights) = match Saved::deserialize(d)? {
            Saved::Counts(counter) => (counter.dictionary.vocabulary, None),
            Saved::Weighted(words) => {
                let (terms, weights) = words.into_parts();
                (terms, Some(weights))
            }
            Saved::Declared { terms, weights } => (terms, weights),
        };
        if weights.as_ref().is_some_and(|w| w.width() != terms.len()) {
            return Err(D::Error::custom("term weights do not match the vocabulary"));
        }
        Ok(Self {
            index: TermIndex::new(terms).map_err(D::Error::custom)?,
            weights,
        })
    }
}

type Documents<'py> = (
    Bound<'py, PyAny>,
    Option<Bound<'py, TextWindows>>,
    Option<Bound<'py, PyAny>>,
);

// Built-in windows borrow a decoded string. For a callback, finish its
// token iterator before the outer iterator can refill the document.
fn documents<'py, T: Send>(
    docs: impl Iterator<Item = PyResult<Bound<'py, PyAny>>>,
    windows: Option<&TextWindows>,
    mut sink: T,
    push: impl Fn(&mut T, &str, &HashingOptions) -> sklearn_rust::Result<()> + Sync,
    tokens: impl Fn(&mut T, Vec<String>),
) -> PyResult<T> {
    if let Some(windows) = windows {
        for doc in docs {
            let doc = doc?;
            let text = doc.cast::<PyString>()?.to_str()?;
            doc.py()
                .detach(|| push(&mut sink, text, &windows.0))
                .map_err(invalid)?;
        }
    } else {
        for row in docs {
            let words = row?
                .try_iter()?
                .map(|word| word?.extract())
                .collect::<PyResult<_>>()?;
            tokens(&mut sink, words);
        }
    }
    Ok(sink)
}

fn scatter<T>(
    out: &mut [T],
    width: usize,
    (offsets, columns, values): (Vec<usize>, Vec<usize>, Vec<f64>),
    convert: impl Fn(f64) -> T,
) {
    for (row, pair) in out.chunks_exact_mut(width).zip(offsets.windows(2)) {
        for k in pair[0]..pair[1] {
            row[columns[k]] = convert(values[k]);
        }
    }
}

fn frequency(value: &Bound<'_, PyAny>) -> PyResult<DocumentFrequency> {
    if value.is_instance_of::<pyo3::types::PyInt>() {
        Ok(DocumentFrequency::Count(value.extract()?))
    } else {
        Ok(DocumentFrequency::Fraction(value.extract()?))
    }
}

type Ranking<'py> = (usize, bool, Bound<'py, PyAny>);
type WeightOptions<'py> = (Weighting<'py>, Option<Bound<'py, PyAny>>);

fn limit_columns(py: Python<'_>, fit: &mut VocabularyFit, ranking: Ranking<'_>) -> PyResult<()> {
    let (limit, narrow, rank) = ranking;
    if fit.terms().len() <= limit {
        return Ok(());
    }
    // NumPy's default argsort does not promise a stable order at a tie.
    // Ask the installed version only for the cutoff and validate its indices.
    let entries = if narrow {
        let (columns, values) = fit.entries().ok_or_else(|| invalid("missing row counts"))?;
        Some((
            columns.to_vec().into_pyarray(py),
            values.to_vec().into_pyarray(py),
        ))
    } else {
        None
    };
    let keep: Vec<usize> = rank
        .call1((fit.totals().to_vec().into_pyarray(py), entries, limit))?
        .extract()?;
    if keep.len() != limit {
        return Err(invalid("invalid vocabulary cutoff"));
    }
    py.detach(|| fit.select(&keep)).map_err(invalid)
}

impl Vocabulary {
    // An empty query has a known width for counts. No zero-row matrix
    // enters the native features API or a fitted weighting.
    fn empty_counts<'py>(&self, py: Python<'py>, sparse: bool) -> PyResult<Bound<'py, PyAny>> {
        if self.weights.is_some() {
            return Err(invalid("expected at least one document for TF-IDF"));
        }
        let shape = (0, self.index.width());
        if sparse {
            return sparse_output(py, shape, (vec![0], Vec::new(), Vec::<f64>::new()));
        }
        Ok(Matrix::zeros(shape).into_pyarray(py).into_any())
    }

    fn encode<'py>(
        &self,
        py: Python<'py>,
        x: CsrMatrix,
        sparse: bool,
        raw: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let Some(weights) = self.weights.as_ref().filter(|_| !raw) else {
            return output(py, x, sparse);
        };
        let shape = x.shape();
        let parts = py
            .detach(move || weights.weight_counts(x))
            .map_err(invalid)?;
        if sparse {
            return sparse_output(py, shape, parts);
        }
        let matrix = py.detach(move || {
            let mut out = Matrix::zeros(shape);
            scatter(out.as_slice_mut().unwrap(), shape.1, parts, |v| v);
            out
        });
        Ok(matrix.into_pyarray(py).into_any())
    }

    // Keep one block of sorted counts alongside the final typed array.
    // Weighting is row-local, so it uses exactly the sparse reduction order.
    fn dense_query<'py, 'a, T: Element + Zeroable + Copy + Send>(
        &self,
        py: Python<'py>,
        rows: usize,
        mut read: impl FnMut(usize) -> PyResult<TermQuery<'a>>,
        convert: impl Fn(f64) -> T + Sync,
    ) -> PyResult<Bound<'py, PyAny>> {
        const BLOCK: usize = 256;
        let width = self.index.width();
        let too_large = "dense document matrix too large";
        // Request zeroed storage once. Clearing every block explicitly
        // would touch even the pages containing only unknown or empty rows.
        let len = rows.checked_mul(width).ok_or_else(|| invalid(too_large))?;
        let mut out = try_zeroed_vec::<T>(len).map_err(|_| invalid(too_large))?;
        let mut written = 0usize;
        loop {
            let query = read(BLOCK)?;
            let n = query.rows();
            if n == 0 {
                break;
            }
            py.detach(|| {
                let counts = query.finish()?;
                let parts = match &self.weights {
                    Some(weights) => weights.weight_counts(counts)?,
                    None => counts.into_parts(),
                };
                // An analyzer may change the list. Derive the shape from
                // the documents actually read, not the allocation hint.
                let end = n
                    .checked_mul(width)
                    .and_then(|size| written.checked_add(size))
                    .ok_or(too_large)?;
                if end > out.len() {
                    out.try_reserve(end - out.len()).map_err(|_| too_large)?;
                    out.resize(end, T::zeroed());
                }
                scatter(&mut out[written..end], width, parts, &convert);
                written = end;
                Ok(())
            })
            .map_err(invalid)?;
            if n < BLOCK {
                break;
            }
        }
        out.truncate(written);
        if out.is_empty() && self.weights.is_some() {
            return Err(invalid("expected at least one document for TF-IDF"));
        }
        let result = Array2::from_shape_vec((out.len() / width, width), out)
            .map_err(|_| invalid(too_large))?;
        Ok(result.into_pyarray(py).into_any())
    }
}

#[pymethods]
impl Vocabulary {
    fn __deepcopy__(&self, py: Python<'_>, _memo: &Bound<'_, PyAny>) -> Self {
        py.detach(|| self.clone())
    }

    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<state::Reduction<'py>> {
        state::reduce(py, self)
    }

    #[staticmethod]
    fn declared(terms: Vec<String>, weights: Option<(Weighting<'_>, Vec<f64>)>) -> PyResult<Self> {
        let weights = if let Some((settings, values)) = weights {
            Some(
                TfidfTransformer::from_idf(
                    terms.len(),
                    weighting(settings)?,
                    Vector::from_vec(values),
                )
                .map_err(invalid)?,
            )
        } else {
            None
        };
        Ok(Self {
            index: TermIndex::new(terms).map_err(invalid)?,
            weights,
        })
    }

    #[staticmethod]
    fn fit<'py>(
        py: Python<'py>,
        input: Documents<'py>,
        terms: Option<Vec<String>>,
        settings: (bool, Bound<'py, PyAny>, Bound<'py, PyAny>),
        ranking: Option<Ranking<'py>>,
        options: Option<WeightOptions<'py>>,
        sparse: Option<bool>,
    ) -> PyResult<(Self, Option<Bound<'py, PyAny>>)> {
        let (binary, low, high) = settings;
        let (low, high) = (frequency(&low)?, frequency(&high)?);
        let (options, single) = match options {
            Some((values, single)) => (Some(weighting(values)?), single),
            None => (None, None),
        };
        let ranking = ranking.filter(|_| terms.is_none());
        let retain = sparse.is_some() || ranking.as_ref().is_some_and(|r| r.1);
        let counter = VocabularyBuilder::new(terms, binary, retain).map_err(invalid)?;
        let (docs, windows, _) = input;
        let counter = documents(
            docs.try_iter()?,
            windows.as_ref().map(Bound::get),
            counter,
            VocabularyBuilder::push,
            VocabularyBuilder::push_tokens,
        )?;
        let mut fit = py
            .detach(move || counter.finish(low, high, None))
            .map_err(invalid)?;
        if let Some(ranking) = ranking {
            limit_columns(py, &mut fit, ranking)?;
        }
        let weights = if let Some(settings) = options {
            if fit.rows() == 0 {
                return Err(invalid("expected at least one training document"));
            }
            let weights = if let Some(calc) = single.as_ref().filter(|_| settings.use_idf) {
                let df = fit.document_frequencies().to_vec().into_pyarray(py);
                let idf = calc
                    .call1((fit.rows(), df, settings.smooth_idf))?
                    .extract()?;
                TfidfTransformer::from_idf(fit.terms().len(), settings, Vector::from_vec(idf))
            } else {
                fit.weighting(settings)
            };
            Some(weights.map_err(invalid)?)
        } else {
            None
        };
        let (index, counts) = py
            .detach(move || {
                let (terms, counts) = fit.into_parts()?;
                TermIndex::new(terms).map(|index| (index, counts))
            })
            .map_err(invalid)?;
        let model = Self { index, weights };
        let result = match (sparse, counts) {
            (Some(sparse), Some(x)) => Some(model.encode(py, x, sparse, single.is_some())?),
            (Some(sparse), None) => Some(model.empty_counts(py, sparse)?),
            (None, _) => None,
        };
        Ok((model, result))
    }

    fn terms(&self) -> Vec<&str> {
        self.index.terms()
    }

    fn idf(&self) -> Option<Vec<f64>> {
        self.weights.as_ref().map(|w| w.idf().to_vec())
    }

    // Use the same fitted columns as the counter, without copying the
    // entire vocabulary's weights for a sparse query.
    fn apply_idf_float32(
        &self,
        mut values: PyReadwriteArray1<'_, f32>,
        columns: Classes<'_>,
    ) -> PyResult<()> {
        let idf = self
            .weights
            .as_ref()
            .filter(|w| w.options().use_idf)
            .ok_or_else(|| invalid("expected fitted IDF weights"))?
            .idf();
        let values = values.as_slice_mut()?;
        let columns = columns.as_slice()?;
        if values.len() != columns.len() || columns.iter().any(|&j| j >= idf.len()) {
            return Err(invalid("invalid term columns"));
        }
        for (value, &j) in values.iter_mut().zip(columns) {
            *value = (f64::from(*value) * idf[j]) as f32;
        }
        Ok(())
    }

    fn tfidf(&self) -> Option<Tfidf> {
        self.weights.clone().map(Tfidf)
    }

    fn weighting(&self) -> Option<Weighting<'static>> {
        let settings = self.weights.as_ref()?.options();
        let norm = settings.norm.map(|norm| match norm {
            Norm::L1 => "l1",
            Norm::L2 => "l2",
            Norm::Max => "max",
        });
        Some((
            norm,
            settings.use_idf,
            settings.smooth_idf,
            settings.sublinear_tf,
        ))
    }

    fn transform<'py>(
        &self,
        py: Python<'py>,
        input: Documents<'py>,
        binary: bool,
        sparse: bool,
        raw: bool,
        dense: Option<(usize, bool)>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let (docs, windows, decode) = input;
        // The default content decoder returns plain strings unchanged.
        // Once a row can run Python (e.g. a bytes subclass), honor any
        // changes it makes to the input mode, even across block boundaries.
        let mut plain = true;
        let mut iter = docs.try_iter()?.map(|doc| {
            let doc = doc?;
            if let Some(decode) = &decode {
                plain = plain && doc.is_exact_instance_of::<PyString>();
                if !plain {
                    return decode.call1((doc,));
                }
            }
            Ok(doc)
        });
        let mut read = |limit| {
            documents(
                iter.by_ref().take(limit),
                windows.as_ref().map(Bound::get),
                self.index.query(binary),
                |q, doc, windows| q.push(doc, windows),
                |q, terms| q.push_tokens(terms),
            )
        };
        // Normalizing an unseen unsmoothed term can fail. In that case
        // finish consuming the input before applying any weights, as before.
        if !sparse
            && !raw
            && let Some((rows, integer)) = dense
            && self
                .weights
                .as_ref()
                .is_none_or(|w| w.options().smooth_idf || w.options().norm.is_none())
        {
            return if integer && self.weights.is_none() {
                self.dense_query(py, rows, read, |count| count as i64)
            } else {
                self.dense_query(py, rows, read, |v| v)
            };
        }
        let query = read(usize::MAX)?;
        if query.rows() == 0 {
            return self.empty_counts(py, sparse);
        }
        let x = py.detach(move || query.finish()).map_err(invalid)?;
        self.encode(py, x, sparse, raw)
    }
}
