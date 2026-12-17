//! Numeric dictionaries, text and image features.
use crate::{Matrix, Result, check, csr::CsrMatrix};
use std::collections::{BTreeMap, HashSet};

#[cfg(feature = "full")]
pub use ferrolearn_preprocess as backend;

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

pub struct FeatureHasher(pub usize);

fn hashed(key: &str, width: usize) -> (usize, f64) {
    let h = murmur3::murmur3_32(&mut key.as_bytes(), 0).expect("in-memory byte slice") as i32;
    (
        h.unsigned_abs() as usize % width,
        if h < 0 { -1. } else { 1. },
    )
}

impl FeatureHasher {
    /// Return the column and sign for one unit-valued feature without a dense row.
    pub fn signed_hash(&self, key: &str) -> Result<(usize, f64)> {
        if self.0 == 0 {
            return Err("zero hash width");
        }
        Ok(hashed(key, self.0))
    }

    pub fn transform(&self, rows: &[Record]) -> Result<Matrix> {
        if self.0 == 0 {
            return Err("zero hash width");
        }
        let mut x = Matrix::zeros((rows.len(), self.0));
        for (i, row) in rows.iter().enumerate() {
            for (key, &v) in row {
                let (j, sign) = hashed(key, self.0);
                x[[i, j]] += v * sign;
            }
        }
        Ok(x)
    }

    pub fn transform_sparse(&self, rows: &[Record]) -> Result<CsrMatrix> {
        if self.0 == 0 {
            return Err("zero hash width");
        }
        let mut offsets = Vec::with_capacity(rows.len() + 1);
        let mut indices = Vec::new();
        let mut values = Vec::new();
        offsets.push(0);
        let mut acc = BTreeMap::new();
        for row in rows {
            acc.clear();
            for (key, &v) in row {
                let (j, sign) = hashed(key, self.0);
                *acc.entry(j).or_insert(0.0) += v * sign;
            }
            for (j, v) in acc.iter() {
                if *v != 0.0 {
                    indices.push(*j);
                    values.push(*v);
                }
            }
            offsets.push(indices.len());
        }
        CsrMatrix::new((rows.len(), self.0), offsets, indices, values)
    }
}

fn tokenize(doc: &str) -> Record {
    let mut row = Record::new();
    for word in doc
        .to_lowercase()
        .split(|c: char| !c.is_alphanumeric() && c != '_')
    {
        if word.chars().nth(1).is_some() {
            *row.entry(word.into()).or_default() += 1.;
        }
    }
    row
}

fn normalize(mut x: Matrix) -> Matrix {
    for mut row in x.rows_mut() {
        let norm = row.dot(&row).sqrt();
        if norm > 0. {
            row /= norm;
        }
    }
    x
}

pub struct HashingVectorizer(pub usize);
impl HashingVectorizer {
    pub fn transform(&self, docs: &[impl AsRef<str>]) -> Result<Matrix> {
        let rows: Vec<_> = docs.iter().map(|d| tokenize(d.as_ref())).collect();
        Ok(normalize(FeatureHasher(self.0).transform(&rows)?))
    }

    pub fn transform_sparse(&self, docs: &[impl AsRef<str>]) -> Result<CsrMatrix> {
        let rows: Vec<_> = docs.iter().map(|d| tokenize(d.as_ref())).collect();
        let csr = FeatureHasher(self.0).transform_sparse(&rows)?;
        let shape = csr.shape();
        let (offsets, indices, mut values) = csr.into_parts();
        for i in 0..shape.0 {
            let range = offsets[i]..offsets[i + 1];
            let norm = values[range.clone()]
                .iter()
                .map(|v| v * v)
                .sum::<f64>()
                .sqrt();
            if norm > 0. {
                for v in &mut values[range] {
                    *v /= norm;
                }
            }
        }
        CsrMatrix::new(shape, offsets, indices, values)
    }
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
