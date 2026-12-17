use super::Record;
use crate::{Matrix, Result, csr::CsrMatrix};

/// Project feature names into a fixed number of columns without a vocabulary.
pub struct FeatureHasher(pub usize);

impl FeatureHasher {
    /// Return the column and sign of a unit-valued UTF-8 feature.
    pub fn signed_hash(&self, key: &str) -> Result<(usize, f64)> {
        self.hash_bytes(key.as_bytes(), true)
    }

    /// Hash raw bytes as supplied. Switching off sign alternation keeps the
    /// same column and applies a multiplier of one, even to negative inputs.
    pub fn hash_bytes(&self, key: &[u8], alternate_sign: bool) -> Result<(usize, f64)> {
        if self.0 == 0 {
            return Err("zero hash width");
        }
        Ok(self.bucket(key, alternate_sign))
    }

    fn bucket(&self, mut key: &[u8], alternate_sign: bool) -> (usize, f64) {
        let hash = murmur3::murmur3_32(&mut key, 0).expect("in-memory byte slice") as i32;
        let sign = if alternate_sign && hash < 0 { -1. } else { 1. };
        (hash.unsigned_abs() as usize % self.0, sign)
    }

    pub fn transform(&self, rows: &[Record]) -> Result<Matrix> {
        if self.0 == 0 {
            return Err("zero hash width");
        }
        let mut x = Matrix::zeros((rows.len(), self.0));
        for (i, row) in rows.iter().enumerate() {
            for (key, &value) in row {
                let (j, sign) = self.signed_hash(key)?;
                x[[i, j]] += value * sign;
            }
        }
        Ok(x)
    }

    pub fn transform_sparse(&self, rows: &[Record]) -> Result<CsrMatrix> {
        self.transform_pairs(
            rows.iter().map(|row| row.iter().map(|(k, &v)| (k, v))),
            true,
        )
    }

    /// Consume a stream of rows, including repeated names. Zero inputs emit
    /// nothing; nonzero contributions that cancel leave a stored zero.
    ///
    /// ```
    /// use sklearn_rust::feature_extraction::FeatureHasher;
    /// let rows = [[("dog", 1.), ("cat", 1.)], [("dog", 0.), ("cat", 0.)]];
    /// let x = FeatureHasher(1).transform_pairs(rows, true).unwrap();
    /// assert_eq!(x.into_parts(), (vec![0, 1, 1], vec![0], vec![0.]));
    /// ```
    pub fn transform_pairs<K: AsRef<[u8]>, R: IntoIterator<Item = (K, f64)>>(
        &self,
        rows: impl IntoIterator<Item = R>,
        alternate_sign: bool,
    ) -> Result<CsrMatrix> {
        let mut out = Buckets::new(self.0, alternate_sign)?;
        for row in rows {
            for (key, value) in row {
                if value != 0. {
                    out.add(key.as_ref(), value);
                }
            }
            out.end_row();
        }
        out.finish()
    }
}

/// Scratch space is proportional to the longest row, never the hash width.
pub(super) struct Buckets {
    hasher: FeatureHasher,
    signed: bool,
    entries: Vec<(usize, f64)>,
    offsets: Vec<usize>,
    indices: Vec<usize>,
    values: Vec<f64>,
}

impl Buckets {
    pub fn new(width: usize, signed: bool) -> Result<Self> {
        if width == 0 {
            return Err("zero hash width");
        }
        Ok(Self {
            hasher: FeatureHasher(width),
            signed,
            entries: Vec::new(),
            offsets: vec![0],
            indices: Vec::new(),
            values: Vec::new(),
        })
    }

    pub fn add(&mut self, name: &[u8], value: f64) {
        let (column, sign) = self.hasher.bucket(name, self.signed);
        self.entries.push((column, value * sign));
    }

    pub fn end_row(&mut self) -> &mut [f64] {
        let start = self.values.len();
        // Keep equal-column contributions in input order: addition rounds.
        self.entries.sort_by_key(|&(col, _)| col);
        for bucket in self.entries.chunk_by(|a, b| a.0 == b.0) {
            self.indices.push(bucket[0].0);
            self.values.push(bucket.iter().map(|&(_, v)| v).sum());
        }
        self.entries.clear();
        self.offsets.push(self.indices.len());
        &mut self.values[start..]
    }

    pub fn finish(self) -> Result<CsrMatrix> {
        CsrMatrix::new(
            (self.offsets.len() - 1, self.hasher.0),
            self.offsets,
            self.indices,
            self.values,
        )
    }
}
