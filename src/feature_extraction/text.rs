use super::{DictVectorizer, DocumentFrequency, HashingOptions, TermQuery, VocabularyBuilder};
use crate::{
    Matrix, Result, Vector,
    csr::{CsrMatrix, Features},
    preprocessing::Norm,
};
use std::sync::LazyLock;

// Term counts are often small integers. Cache the same f64 calculation
// used for fractional and large counts; stored zeros stay untouched.
static LOG_TF: LazyLock<[f64; 128]> =
    LazyLock::new(|| std::array::from_fn(|i| 1. + (i.max(1) as f64).ln()));

#[cfg(feature = "serde")]
mod checkpoint;

fn vocabulary(docs: &[impl AsRef<str>]) -> Result<super::VocabularyFit> {
    let mut builder = VocabularyBuilder::new(None, false, false)?;
    let windows = HashingOptions::default();
    for doc in docs {
        builder.push(doc.as_ref(), &windows)?;
    }
    builder.finish(
        DocumentFrequency::Count(1),
        DocumentFrequency::Fraction(1.),
        None,
    )
}

fn counts(dict: &DictVectorizer, docs: &[impl AsRef<str>], binary: bool) -> Result<CsrMatrix> {
    let mut query = TermQuery::sorted(&dict.vocabulary, binary);
    let windows = HashingOptions::default();
    for doc in docs {
        query.push(doc.as_ref(), &windows)?;
    }
    query.finish()
}

/// Lowercase word unigrams with at least two alphanumeric or underscore characters.
#[derive(Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize), serde(transparent))]
pub struct CountVectorizer {
    pub dictionary: DictVectorizer,
}

impl CountVectorizer {
    pub fn fit(docs: &[impl AsRef<str>]) -> Result<Self> {
        let (vocabulary, _) = vocabulary(docs)?.into_parts()?;
        Ok(Self {
            dictionary: DictVectorizer { vocabulary },
        })
    }

    pub fn transform_sparse(&self, docs: &[impl AsRef<str>]) -> Result<CsrMatrix> {
        self.transform_sparse_with(docs, false)
    }

    /// Use one per present word instead of its occurrence count when `binary` is true.
    pub fn transform_sparse_with(
        &self,
        docs: &[impl AsRef<str>],
        binary: bool,
    ) -> Result<CsrMatrix> {
        counts(&self.dictionary, docs, binary)
    }

    pub fn transform(&self, docs: &[impl AsRef<str>]) -> Result<Matrix> {
        self.transform_sparse(docs).map(|x| x.to_dense())
    }
}

/// Term weighting shared by count matrices and tokenized documents.
#[derive(Clone, Copy)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(deny_unknown_fields)
)]
pub struct TfidfOptions {
    /// Row norm after weighting, or `None` to keep the raw magnitudes.
    pub norm: Option<Norm>,
    /// With IDF disabled, even a very wide count matrix needs no weight vector.
    pub use_idf: bool,
    /// Add one document containing every term when computing IDF.
    pub smooth_idf: bool,
    /// Replace each positive count by `1 + ln(count)` before applying IDF.
    pub sublinear_tf: bool,
}

impl Default for TfidfOptions {
    fn default() -> Self {
        Self {
            norm: Some(Norm::L2),
            use_idf: true,
            smooth_idf: true,
            sublinear_tf: false,
        }
    }
}

/// By default use `1 + ln((1 + n_documents) / (1 + document_frequency))`
/// and scale each nonempty row to unit Euclidean norm.
#[derive(Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct TfidfTransformer {
    width: usize,
    options: TfidfOptions,
    #[cfg_attr(feature = "serde", serde(with = "crate::float_bits::vector"))]
    idf: Vector,
}

type SparseParts = (Vec<usize>, Vec<usize>, Vec<f64>);

// Independent maxima break the long dependency chain on wide rows.
// Only the maximum is regrouped, never the floating-point sum of squares.
fn count_max(row: &[f64]) -> Result<f64> {
    let (blocks, tail) = row.as_chunks::<4>();
    let mut high = [0_f64; 4];
    let mut low = [0_f64; 4];
    for block in blocks {
        for j in 0..4 {
            high[j] = high[j].max(block[j]);
            low[j] = low[j].min(block[j]);
        }
    }
    if low.iter().chain(tail).any(|&v| v < 0.) {
        return Err("negative term frequency");
    }
    Ok(high.iter().chain(tail).copied().fold(0., f64::max))
}

impl TfidfTransformer {
    pub(super) fn from_df(rows: usize, width: usize, df: Vector, options: TfidfOptions) -> Self {
        let smooth = f64::from(options.smooth_idf);
        let idf = if options.use_idf {
            df.mapv_into(|d| ((rows as f64 + smooth) / (d + smooth)).ln() + 1.)
        } else {
            Vector::zeros(0)
        };
        Self {
            width,
            options,
            idf,
        }
    }

    /// Transfer fitted weights in feature order. Only an unsmoothed model
    /// can assign positive infinity to a column missing from all documents.
    pub fn from_idf(width: usize, options: TfidfOptions, idf: Vector) -> Result<Self> {
        let range = 1.0..=1.0 + (usize::MAX as f64).ln_1p();
        let expected = if options.use_idf { width } else { 0 };
        if width == 0
            || idf.len() != expected
            || idf
                .iter()
                .any(|v| !range.contains(v) && (options.smooth_idf || *v != f64::INFINITY))
        {
            return Err("invalid inverse document frequencies");
        }
        Ok(Self {
            width,
            options,
            idf,
        })
    }

    pub fn width(&self) -> usize {
        self.width
    }

    pub fn options(&self) -> TfidfOptions {
        self.options
    }

    pub fn fit<'a>(x: impl Into<Features<'a>>) -> Result<Self> {
        Self::fit_with_options(x, TfidfOptions::default())
    }

    pub fn fit_with_options<'a>(x: impl Into<Features<'a>>, options: TfidfOptions) -> Result<Self> {
        let x = x.into();
        let (n, p) = x.shape();
        let df = if options.use_idf {
            Self::document_frequencies(x)?
        } else {
            x.validate(|v| *v >= 0.)?;
            Vector::zeros(0)
        };
        Ok(Self::from_df(n, p, df, options))
    }

    /// Count documents with a positive count for each term. Explicit CSR
    /// zeros and absent entries both contribute zero. Use these counts to
    /// compute custom weights for [`Self::from_idf`].
    pub fn document_frequencies<'a>(x: impl Into<Features<'a>>) -> Result<Vector> {
        let x = x.into();
        let (n, p) = x.shape();
        if p > isize::MAX as usize / size_of::<f64>() {
            return Err("document frequency vector is too large");
        }
        let mut df = Vector::zeros(p);
        match x {
            Features::Sparse(counts) => {
                // CSR already guarantees finite values and unique columns per
                // row. Walk stored entries once, including the sign check.
                for (j, v) in counts.entries() {
                    if v < 0. {
                        return Err("negative term frequency");
                    }
                    df[j] += f64::from(v != 0.);
                }
            }
            _ => {
                x.validate(|v| *v >= 0.)?;
                for i in 0..n {
                    x.visit(i, |j, v| df[j] += f64::from(v != 0.));
                }
            }
        }
        Ok(df)
    }

    /// Empty when IDF weighting is disabled. Unsmoothed unseen columns have
    /// infinite weight but do not affect documents in which they are absent.
    pub fn idf(&self) -> &Vector {
        &self.idf
    }

    // Keep the common case branch-free inside the weighting loop. CSR
    // guarantees finite inputs and smoothing guarantees finite IDF, so
    // the only remaining input check belongs in the row maximum pass.
    fn smoothed_l2(&self, mut x: CsrMatrix) -> Result<CsrMatrix> {
        for i in 0..x.shape().0 {
            let (columns, row) = x.row_mut(i);
            let max = count_max(row)?;
            if max == 0. {
                continue;
            }
            let mut sum = 0.;
            for (&j, v) in columns.iter().zip(row.iter_mut()) {
                *v = (*v / max) * self.idf[j];
                sum += *v * *v;
            }
            let norm = sum.sqrt();
            for v in row {
                *v /= norm;
            }
        }
        Ok(x)
    }

    // Normalized rows stay finite. With no normalization, defer IDF to
    // raw_parts so an infinite weight never enters a finite CSR matrix.
    fn prepare(&self, mut x: CsrMatrix) -> Result<CsrMatrix> {
        if x.shape().1 != self.width {
            return Err("feature count mismatch");
        }
        let opts = self.options;
        if matches!(opts.norm, Some(Norm::L2))
            && opts.use_idf
            && opts.smooth_idf
            && !opts.sublinear_tf
        {
            return self.smoothed_l2(x);
        }
        let log_tf = opts.sublinear_tf.then(|| LazyLock::force(&LOG_TF));
        for i in 0..x.shape().0 {
            let (columns, row) = x.row_mut(i);
            if row.iter().any(|&v| v < 0.) {
                return Err("negative term frequency");
            }
            if let Some(table) = log_tf {
                for v in row.iter_mut().filter(|v| **v != 0.) {
                    let i = *v as usize;
                    *v = if i < table.len() && i as f64 == *v {
                        table[i]
                    } else {
                        1. + v.ln()
                    };
                }
            }
            let Some(norm) = opts.norm else { continue };
            // A common scale cancels during normalization. Apply it before
            // multiplying by IDF so even very large finite counts are safe.
            let max = row.iter().fold(0_f64, |m, v| m.max(v.abs()));
            if max == 0. {
                continue;
            }
            self.apply_idf(columns, row, max);
            let divisor = match norm {
                Norm::L1 => row.iter().map(|v| v.abs()).sum(),
                Norm::L2 => row.iter().map(|v| v * v).sum::<f64>().sqrt(),
                Norm::Max => row.iter().fold(0_f64, |m, v| m.max(v.abs())),
            };
            if !divisor.is_finite() {
                return Err("cannot normalize infinite term weights");
            }
            for v in row {
                *v /= divisor;
            }
        }
        Ok(x)
    }

    fn apply_idf(&self, columns: &[usize], row: &mut [f64], scale: f64) {
        for (&j, v) in columns.iter().zip(row) {
            // Test before scaling: even a positive subnormal count can
            // activate an unseen term, whereas a stored zero cannot.
            if *v != 0. && self.options.use_idf {
                let idf = self.idf[j];
                *v = if idf.is_infinite() {
                    *v * idf
                } else {
                    (*v / scale) * idf
                };
            } else {
                *v /= scale;
            }
        }
    }

    fn raw_parts(&self, x: CsrMatrix) -> SparseParts {
        let (offsets, indices, mut values) = x.into_parts();
        if self.options.use_idf {
            self.apply_idf(&indices, &mut values, 1.);
        }
        (offsets, indices, values)
    }

    fn finite(&self, x: CsrMatrix) -> Result<CsrMatrix> {
        let x = self.prepare(x)?;
        if self.options.norm.is_some() || !self.options.use_idf {
            return Ok(x);
        }
        let shape = x.shape();
        let (offsets, indices, values) = self.raw_parts(x);
        CsrMatrix::new(shape, offsets, indices, values)
    }

    /// CSR interchange also represents infinite unnormalized weights, unlike
    /// the finite features accepted by [`CsrMatrix::new`].
    pub fn sparse_parts<'a>(&self, x: impl Into<Features<'a>>) -> Result<SparseParts> {
        self.weight_counts(x.into().to_csr()?)
    }

    /// Consume a freshly counted matrix without copying the CSR buffers.
    pub fn weight_counts(&self, x: CsrMatrix) -> Result<SparseParts> {
        let x = self.prepare(x)?;
        if self.options.norm.is_some() {
            return Ok(x.into_parts());
        }
        Ok(self.raw_parts(x))
    }

    pub fn transform_sparse<'a>(&self, x: impl Into<Features<'a>>) -> Result<CsrMatrix> {
        self.finite(x.into().to_csr()?)
    }

    pub fn transform<'a>(&self, x: impl Into<Features<'a>>) -> Result<Matrix> {
        let x = x.into();
        let (offsets, indices, values) = self.sparse_parts(x)?;
        let mut out = Matrix::zeros(x.shape());
        for (i, bounds) in offsets.windows(2).enumerate() {
            for pos in bounds[0]..bounds[1] {
                out[[i, indices[pos]]] = values[pos];
            }
        }
        Ok(out)
    }
}

/// Learn a training vocabulary and apply the fitted term weighting.
#[derive(Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct TfidfVectorizer {
    pub dictionary: DictVectorizer,
    weighting: TfidfTransformer,
}

impl TfidfVectorizer {
    pub fn fit(docs: &[impl AsRef<str>]) -> Result<Self> {
        Self::fit_with_options(docs, TfidfOptions::default())
    }

    pub fn fit_with_options(docs: &[impl AsRef<str>], options: TfidfOptions) -> Result<Self> {
        let fit = vocabulary(docs)?;
        let weighting = fit.weighting(options)?;
        let (vocabulary, _) = fit.into_parts()?;
        Ok(Self {
            dictionary: DictVectorizer { vocabulary },
            weighting,
        })
    }

    /// Recover the ordered training terms and the exact fitted weighting.
    pub fn into_parts(self) -> (Vec<String>, TfidfTransformer) {
        (self.dictionary.vocabulary, self.weighting)
    }

    pub fn idf(&self) -> &Vector {
        self.weighting.idf()
    }

    pub fn transform_sparse(&self, docs: &[impl AsRef<str>]) -> Result<CsrMatrix> {
        self.transform_sparse_with(docs, false)
    }

    /// With `binary`, replace positive counts by one *before* log TF, IDF and
    /// normalization. Fitted document frequencies already count each word once.
    pub fn transform_sparse_with(
        &self,
        docs: &[impl AsRef<str>],
        binary: bool,
    ) -> Result<CsrMatrix> {
        self.weighting
            .finite(counts(&self.dictionary, docs, binary)?)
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
