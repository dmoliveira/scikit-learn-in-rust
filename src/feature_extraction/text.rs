use super::{DictVectorizer, tokenize};
use crate::{
    Matrix, Result, Vector,
    csr::{CsrMatrix, Features},
};
use std::collections::BTreeMap;

#[cfg(feature = "serde")]
mod checkpoint;

// Keep a single document's token map and the vocabulary, not every tokenized row.
fn vocabulary(docs: &[impl AsRef<str>]) -> Result<(DictVectorizer, Vector)> {
    let mut df = BTreeMap::<String, f64>::new();
    for doc in docs {
        for term in tokenize(doc.as_ref()).into_keys() {
            *df.entry(term).or_default() += 1.;
        }
    }
    if df.is_empty() {
        return Err("empty vocabulary");
    }
    let (vocabulary, counts): (Vec<_>, Vec<_>) = df.into_iter().unzip();
    Ok((DictVectorizer { vocabulary }, Vector::from_vec(counts)))
}

fn counts(dict: &DictVectorizer, docs: &[impl AsRef<str>]) -> Result<CsrMatrix> {
    let mut offsets = vec![0];
    let mut indices = Vec::new();
    let mut values = Vec::new();
    for doc in docs {
        for (term, count) in tokenize(doc.as_ref()) {
            if let Ok(j) = dict.vocabulary.binary_search(&term) {
                indices.push(j);
                values.push(count);
            }
        }
        offsets.push(indices.len());
    }
    CsrMatrix::new(
        (docs.len(), dict.vocabulary.len()),
        offsets,
        indices,
        values,
    )
}

/// Lowercase word unigrams with at least two alphanumeric or underscore characters.
#[derive(Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize), serde(transparent))]
pub struct CountVectorizer {
    pub dictionary: DictVectorizer,
}

impl CountVectorizer {
    pub fn fit(docs: &[impl AsRef<str>]) -> Result<Self> {
        let (dictionary, _) = vocabulary(docs)?;
        Ok(Self { dictionary })
    }

    pub fn transform_sparse(&self, docs: &[impl AsRef<str>]) -> Result<CsrMatrix> {
        counts(&self.dictionary, docs)
    }

    pub fn transform(&self, docs: &[impl AsRef<str>]) -> Result<Matrix> {
        self.transform_sparse(docs).map(|x| x.to_dense())
    }
}

/// Smoothed IDF: `1 + ln((1 + n_documents) / (1 + document_frequency))`.
/// Each nonempty result row has unit Euclidean norm.
#[derive(Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize), serde(transparent))]
pub struct TfidfTransformer {
    idf: Vector,
}

impl TfidfTransformer {
    fn from_df(rows: usize, df: Vector) -> Self {
        Self {
            idf: df.mapv_into(|d| ((rows as f64 + 1.) / (d + 1.)).ln() + 1.),
        }
    }

    pub fn fit<'a>(x: impl Into<Features<'a>>) -> Result<Self> {
        let x = x.into();
        x.validate(|v| *v >= 0.)?;
        let (n, p) = x.shape();
        let mut df = Vector::zeros(p);
        for i in 0..n {
            x.visit(i, |j, v| df[j] += f64::from(v != 0.));
        }
        Ok(Self::from_df(n, df))
    }

    pub fn idf(&self) -> &Vector {
        &self.idf
    }

    fn weight(&self, mut x: CsrMatrix) -> Result<CsrMatrix> {
        if x.shape().1 != self.idf.len() {
            return Err("feature count mismatch");
        }
        for i in 0..x.shape().0 {
            let (cols, row) = x.row_mut(i);
            // The common scale cancels during L2 normalization.
            let max = row.iter().copied().fold(0., f64::max);
            if max == 0. {
                continue;
            }
            let mut norm = 0.;
            for (&j, v) in cols.iter().zip(row.iter_mut()) {
                *v = (*v / max) * self.idf[j];
                norm += *v * *v;
            }
            let norm = norm.sqrt();
            for v in row {
                *v /= norm;
            }
        }
        Ok(x)
    }

    pub fn transform_sparse<'a>(&self, x: impl Into<Features<'a>>) -> Result<CsrMatrix> {
        let x = x.into();
        x.validate(|v| *v >= 0.)?;
        self.weight(x.to_csr()?)
    }

    pub fn transform<'a>(&self, x: impl Into<Features<'a>>) -> Result<Matrix> {
        self.transform_sparse(x).map(|x| x.to_dense())
    }
}

/// Learn a training vocabulary and smoothed inverse document frequencies.
#[derive(Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct TfidfVectorizer {
    pub dictionary: DictVectorizer,
    weighting: TfidfTransformer,
}

impl TfidfVectorizer {
    pub fn fit(docs: &[impl AsRef<str>]) -> Result<Self> {
        let (dictionary, df) = vocabulary(docs)?;
        Ok(Self {
            dictionary,
            weighting: TfidfTransformer::from_df(docs.len(), df),
        })
    }

    pub fn idf(&self) -> &Vector {
        self.weighting.idf()
    }

    pub fn transform_sparse(&self, docs: &[impl AsRef<str>]) -> Result<CsrMatrix> {
        self.weighting.weight(counts(&self.dictionary, docs)?)
    }

    pub fn transform(&self, docs: &[impl AsRef<str>]) -> Matrix {
        if docs.is_empty() {
            return Matrix::zeros((0, self.dictionary.vocabulary.len()));
        }
        self.transform_sparse(docs)
            .expect("fitted vocabulary must be intact")
            .to_dense()
    }
}
