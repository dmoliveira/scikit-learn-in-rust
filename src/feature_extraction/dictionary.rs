//! Named numeric readings. A stored zero survives encoding, but like an
//! implicit zero, it does not appear in an inverse transform.
use crate::{
    Matrix, Result,
    csr::{CsrMatrix, Features},
};
use std::collections::{BTreeMap, HashSet};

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

    /// Copy only the selected keys. The compact dictionary stays sorted
    /// for binary search. Index its columns by the returned permutation to
    /// present them in the requested order.
    ///
    /// ```
    /// use sklearn_rust::feature_extraction::{DictVectorizer, Record};
    /// let rows = [Record::from([("a".into(), 2.), ("b".into(), 3.), ("c".into(), 5.)])];
    /// let (small, order) = DictVectorizer::fit(&rows).restrict(&[2, 0])?;
    /// assert_eq!(small.vocabulary, ["a", "c"]);
    /// let x = small.transform(&rows);
    /// assert_eq!(order.iter().map(|&j| x[[0, j]]).collect::<Vec<_>>(), [5., 2.]);
    /// # Ok::<(), &'static str>(())
    /// ```
    pub fn restrict(&self, columns: &[usize]) -> Result<(Self, Vec<usize>)> {
        let mut positions: Vec<_> = columns.iter().copied().enumerate().collect();
        positions.sort_unstable_by_key(|&(_, j)| j);
        let mut vocabulary = Vec::with_capacity(columns.len());
        let mut order = vec![0; columns.len()];
        for (i, j) in positions {
            let name = self.vocabulary.get(j).ok_or("column index out of range")?;
            if vocabulary.last() == Some(name) {
                return Err("duplicate column index");
            }
            order[i] = vocabulary.len();
            vocabulary.push(name.clone());
        }
        Ok((Self { vocabulary }, order))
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

    /// Recover the nonzero readings in each row, visiting only the stored
    /// entries of a sparse matrix. Columns must be in dictionary order.
    pub fn inverse_transform<'a>(&self, x: impl Into<Features<'a>>) -> Result<Vec<Record>> {
        let x = x.into();
        let (rows, width) = x.shape();
        if width != self.vocabulary.len() {
            return Err("expected one column per dictionary key");
        }
        x.validate(|_| true)?;
        let mut records = Vec::with_capacity(rows);
        for i in 0..rows {
            let mut record = Record::new();
            x.visit(i, |j, value| {
                if value != 0. {
                    record.insert(self.vocabulary[j].clone(), value);
                }
            });
            records.push(record);
        }
        Ok(records)
    }
}
