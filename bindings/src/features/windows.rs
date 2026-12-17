//! Keep the borrowed Python string alive until the native row is complete.
use super::{Classes, invalid, output, text_norm};
use numpy::PyReadwriteArray1;
use pyo3::{prelude::*, types::PyString};
use sklearn_rust::feature_extraction::{HashAnalyzer, HashingOptions, HashingVectorizer};
use std::collections::HashSet;

#[pyclass(frozen, module = "sklearn_rust._native")]
pub struct TextWindows(pub(super) HashingOptions);

#[pymethods]
impl TextWindows {
    #[new]
    fn new(
        analyzer: &str,
        lowercase: bool,
        ngram_range: (usize, usize),
        stop_words: HashSet<String>,
    ) -> PyResult<Self> {
        let analyzer = match analyzer {
            "word" => HashAnalyzer::Word,
            "char" => HashAnalyzer::Char,
            "char_wb" => HashAnalyzer::CharWb,
            _ => return Err(invalid("unknown text analyzer")),
        };
        Ok(Self(HashingOptions {
            analyzer,
            lowercase,
            ngram_range,
            stop_words,
            ..Default::default()
        }))
    }

    fn __call__(&self, py: Python<'_>, doc: &str) -> PyResult<Vec<String>> {
        py.detach(|| self.0.analyze(doc)).map_err(invalid)
    }

    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let analyzer = match self.0.analyzer {
            HashAnalyzer::Word => "word",
            HashAnalyzer::Char => "char",
            HashAnalyzer::CharWb => "char_wb",
        };
        let args = (
            analyzer,
            self.0.lowercase,
            self.0.ngram_range,
            &self.0.stop_words,
        );
        Ok((py.get_type::<Self>(), args).into_pyobject(py)?.into_any())
    }

    /// Match the sparse text kernel: square each reduced count in single
    /// precision, but accumulate and divide in double precision. The general
    /// Normalizer rescales first to protect unbounded real-valued features.
    #[staticmethod]
    #[pyo3(signature = (counts, offsets, l1=false))]
    fn normalize_float32(
        mut counts: PyReadwriteArray1<'_, f32>,
        offsets: Classes<'_>,
        l1: bool,
    ) -> PyResult<()> {
        let values = counts.as_slice_mut()?;
        let offsets = offsets.as_slice()?;
        if offsets.first() != Some(&0)
            || offsets.last() != Some(&values.len())
            || !offsets.is_sorted()
        {
            return Err(invalid("invalid row boundaries"));
        }
        for pair in offsets.windows(2) {
            let row = &mut values[pair[0]..pair[1]];
            let length = if l1 {
                row.iter().map(|v| f64::from(v.abs())).sum()
            } else {
                row.iter().map(|v| f64::from(v * v)).sum::<f64>().sqrt()
            };
            if length > 0. {
                for v in row {
                    *v = (f64::from(*v) / length) as f32;
                }
            }
        }
        Ok(())
    }

    fn hash<'py>(
        &self,
        py: Python<'py>,
        docs: &Bound<'py, PyAny>,
        width: usize,
        sparse: bool,
        settings: (bool, bool, Option<&str>),
    ) -> PyResult<Bound<'py, PyAny>> {
        let (alternate_sign, binary, norm) = settings;
        let mut stream = HashingVectorizer(width)
            .stream(HashingOptions {
                alternate_sign,
                binary,
                norm: text_norm(norm)?,
                ..self.0.clone()
            })
            .map_err(invalid)?;
        let mut docs = docs.try_iter()?.peekable();
        if docs.peek().is_none() {
            return Err(invalid("Cannot vectorize empty sequence."));
        }
        for doc in docs {
            let doc = doc?;
            let text = doc.cast::<PyString>()?.to_str()?;
            py.detach(|| stream.push(text));
        }
        let x = py.detach(move || stream.finish()).map_err(invalid)?;
        output(py, x, sparse)
    }
}
