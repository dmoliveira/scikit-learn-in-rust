//! Numeric dictionaries, text and image features.
use crate::{Matrix, Result, check, csr::CsrMatrix};
use std::collections::{BTreeMap, HashSet};

#[cfg(feature = "full")]
pub use ferrolearn_preprocess as backend;

mod hashing;
pub use hashing::FeatureHasher;
mod hashed_text;
pub use hashed_text::{DocumentHasher, HashAnalyzer, HashingOptions, HashingVectorizer};
mod text;
pub use text::{CountVectorizer, TfidfOptions, TfidfTransformer, TfidfVectorizer};

pub type Record = BTreeMap<String, f64>;
#[derive(Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize), serde(transparent))]
pub struct DictVectorizer {
    pub vocabulary: Vec<String>,
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for DictVectorizer {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        let vocabulary = Vec::<String>::deserialize(d)?;
        // Queries use binary search. Sorting at load time would silently
        // change the mapping to downstream features and their weights.
        if !vocabulary.is_sorted_by(|a, b| a < b) {
            return Err(serde::de::Error::custom("expected distinct sorted keys"));
        }
        Ok(Self { vocabulary })
    }
}

impl DictVectorizer {
    pub fn fit(rows: &[Record]) -> Self {
        // Borrow repeated names and copy only the distinct training keys.
        let terms: HashSet<_> = rows.iter().flat_map(|row| row.keys()).collect();
        let mut vocabulary: Vec<_> = terms.into_iter().cloned().collect();
        vocabulary.sort_unstable();
        Self { vocabulary }
    }

    fn entries<'a>(&'a self, row: &'a Record) -> impl Iterator<Item = (usize, f64)> + 'a {
        row.iter()
            .filter_map(|(key, &value)| self.vocabulary.binary_search(key).ok().map(|j| (j, value)))
    }

    pub fn transform(&self, rows: &[Record]) -> Matrix {
        let mut x = Matrix::zeros((rows.len(), self.vocabulary.len()));
        for (i, row) in rows.iter().enumerate() {
            for (j, value) in self.entries(row) {
                x[[i, j]] = value;
            }
        }
        x
    }

    /// Row offsets, column indices and values for interchange. Both the
    /// vocabulary and the record keys are sorted. No per-row sort or dense
    /// scratch is needed. This also represents a zero-width vocabulary and
    /// non-finite observations, unlike a validated [`CsrMatrix`].
    pub fn sparse_parts(&self, rows: &[Record]) -> (Vec<usize>, Vec<usize>, Vec<f64>) {
        let mut offsets = Vec::with_capacity(rows.len() + 1);
        let mut indices = Vec::new();
        let mut values = Vec::new();
        offsets.push(0);
        for row in rows {
            for (j, value) in self.entries(row) {
                indices.push(j);
                values.push(value);
            }
            offsets.push(indices.len());
        }
        (offsets, indices, values)
    }

    /// Encode known keys without losing explicitly stored zeros. Unknown
    /// keys are skipped; an empty observation still contributes a row.
    pub fn transform_sparse(&self, rows: &[Record]) -> Result<CsrMatrix> {
        let (offsets, indices, values) = self.sparse_parts(rows);
        CsrMatrix::new(
            (rows.len(), self.vocabulary.len()),
            offsets,
            indices,
            values,
        )
    }
}

fn words(text: &str) -> impl Iterator<Item = &str> {
    text.split(|c: char| !c.is_alphanumeric() && c != '_')
        .filter(|word| word.chars().nth(1).is_some())
}

fn tokenize(doc: &str) -> Record {
    let mut row = Record::new();
    for word in words(&doc.to_lowercase()) {
        *row.entry(word.into()).or_default() += 1.;
    }
    row
}

/// Overlapping patches of the given height and width, flattened in row-major order.
pub struct PatchExtractor(pub usize, pub usize);
impl PatchExtractor {
    /// Extract every valid patch of a single-channel image.
    pub fn transform(&self, image: &Matrix) -> Result<Matrix> {
        self.transform_interleaved(image, 1, None)
    }

    /// Each pixel occupies `channels` consecutive columns. Positions index
    /// valid top-left pixels in row-major order, with repetitions allowed.
    /// `None` visits all positions; an empty selection returns zero rows.
    pub fn transform_interleaved(
        &self,
        image: &Matrix,
        channels: usize,
        positions: Option<&[usize]>,
    ) -> Result<Matrix> {
        check(image, image.ncols())?;
        if channels == 0 || !image.ncols().is_multiple_of(channels) {
            return Err("invalid image channels");
        }
        let width = image.ncols() / channels;
        let (h, w) = (self.0, self.1);
        if h == 0 || w == 0 || h > image.nrows() || w > width {
            return Err("invalid patch size");
        }
        // Both the number of origins and the size of one patch are
        // bounded by image.len(). Their product need not fit.
        let stride = width - w + 1;
        let available = (image.nrows() - h + 1) * stride;
        if positions.is_some_and(|ids| ids.iter().any(|&i| i >= available)) {
            return Err("patch position outside image");
        }
        let count = positions.map_or(available, <[usize]>::len);
        let span = w * channels;
        let size = h * span;
        let err = "patch output too large";
        let mut values = Vec::new();
        values
            .try_reserve_exact(count.checked_mul(size).ok_or(err)?)
            .map_err(|_| err)?;
        for i in 0..count {
            let id = positions.map_or(i, |ids| ids[i]);
            let top = id / stride;
            let left = id % stride * channels;
            for y in top..top + h {
                let line = image.slice(ndarray::s![y, left..left + span]);
                values.extend(line.iter().copied());
            }
        }
        Matrix::from_shape_vec((count, size), values).map_err(|_| err)
    }
}
