use crate::{
    Labels, Matrix, Result, argmax, check,
    csr::{CsrMatrix, Features},
};
use std::cmp::Ordering;

// Ordinal columns may have no ordinary keys when every entry is missing.
// Only clone the distinct keys, especially for repeated string categories.
pub(super) fn ordered_keys<T: PartialOrd + Clone>(mut keys: Vec<&T>) -> Result<Vec<T>> {
    if keys.iter().any(|v| v.partial_cmp(v).is_none()) {
        return Err("expected ordered categories");
    }
    keys.sort_unstable_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
    keys.dedup();
    if !keys.is_sorted() {
        return Err("categories must be comparable");
    }
    Ok(keys.into_iter().cloned().collect())
}

pub(super) fn lookup<T: PartialOrd>(keys: &[T], value: &T) -> Result<Option<usize>> {
    if value.partial_cmp(value).is_none() {
        return Err("unordered category");
    }
    Ok(keys
        .binary_search_by(|v| v.partial_cmp(value).unwrap_or(Ordering::Less))
        .ok())
}

/// Sorted, distinct classes. Codes run from zero to `classes().len() - 1`.
/// Accepts strings, integers and ordered floating-point values.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize), serde(transparent))]
pub struct LabelEncoder<T> {
    classes: Vec<T>,
}

#[cfg(feature = "serde")]
impl<'de, T: serde::Deserialize<'de> + PartialOrd> serde::Deserialize<'de> for LabelEncoder<T> {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        let classes = Vec::<T>::deserialize(d)?;
        if !classes.is_sorted_by(|a, b| a < b) || classes.iter().any(|v| v.partial_cmp(v).is_none())
        {
            return Err(serde::de::Error::custom("expected distinct sorted labels"));
        }
        Ok(Self { classes })
    }
}

// Unlike LabelEncoder, both binarizers require at least one output.
#[cfg(feature = "serde")]
fn nonempty_labels<'de, D, T>(d: D) -> std::result::Result<LabelEncoder<T>, D::Error>
where
    D: serde::Deserializer<'de>,
    T: serde::Deserialize<'de> + PartialOrd,
{
    use serde::Deserialize;
    let encoder = LabelEncoder::deserialize(d)?;
    if encoder.classes.is_empty() {
        return Err(serde::de::Error::custom("empty label vocabulary"));
    }
    Ok(encoder)
}

impl<T: PartialOrd + Clone> LabelEncoder<T> {
    /// A standalone encoder can have an empty vocabulary. In that case
    /// only empty sequences have a valid encoding or inverse.
    pub fn fit(y: &[T]) -> Result<Self> {
        if y.is_empty() {
            return Ok(Self { classes: vec![] });
        }
        Self::learn(y.iter())
    }

    pub(super) fn learn<'a>(values: impl Iterator<Item = &'a T>) -> Result<Self>
    where
        T: 'a,
    {
        let classes = ordered_keys(values.collect())?;
        if classes.is_empty() {
            return Err("expected nonempty, ordered categories");
        }
        Ok(Self { classes })
    }

    pub fn classes(&self) -> &[T] {
        &self.classes
    }

    pub(super) fn lookup(&self, value: &T) -> Result<Option<usize>> {
        lookup(&self.classes, value)
    }

    pub fn transform(&self, y: &[T]) -> Result<Labels> {
        y.iter()
            .map(|v| self.lookup(v)?.ok_or("unseen label"))
            .collect()
    }

    pub fn inverse_transform(&self, codes: &Labels) -> Result<Vec<T>> {
        codes
            .iter()
            .map(|&i| self.classes.get(i).cloned().ok_or("invalid class code"))
            .collect()
    }
}

/// Store one CSR entry per active column, in ascending order within rows.
pub(super) fn indicators(
    n: usize,
    width: usize,
    value: f64,
    mut append: impl FnMut(usize, &mut Vec<usize>) -> Result<()>,
) -> Result<CsrMatrix> {
    let mut columns = Vec::new();
    let mut offsets = Vec::with_capacity(n + 1);
    offsets.push(0);
    for i in 0..n {
        append(i, &mut columns)?;
        offsets.push(columns.len());
    }
    let data = vec![value; columns.len()];
    CsrMatrix::new((n, width), offsets, columns, data)
}

/// A single indicator for binary targets, or one per class for multiclass.
/// Unseen labels have no positive indicator.
#[derive(Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct LabelBinarizer<T> {
    encoder: LabelEncoder<T>,
    neg: f64,
    pos: f64,
}

#[cfg(feature = "serde")]
impl<'de, T: serde::Deserialize<'de> + PartialOrd + Clone> serde::Deserialize<'de>
    for LabelBinarizer<T>
{
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        #[derive(serde::Deserialize)]
        #[serde(rename = "LabelBinarizer", deny_unknown_fields)]
        struct State<T: PartialOrd> {
            #[serde(
                deserialize_with = "nonempty_labels",
                bound(deserialize = "T: serde::Deserialize<'de>")
            )]
            encoder: LabelEncoder<T>,
            neg: f64,
            pos: f64,
        }
        let State { encoder, neg, pos } = State::deserialize(d)?;
        Self { encoder, neg, pos }
            .with_labels(neg, pos)
            .map_err(serde::de::Error::custom)
    }
}

impl<T: PartialOrd + Clone> LabelBinarizer<T> {
    pub fn fit(y: &[T]) -> Result<Self> {
        Ok(Self {
            encoder: LabelEncoder::learn(y.iter())?,
            neg: 0.,
            pos: 1.,
        })
    }
    pub fn with_labels(mut self, negative: f64, positive: f64) -> Result<Self> {
        if !negative.is_finite() || !positive.is_finite() || negative >= positive {
            return Err("require finite negative label < positive label");
        }
        self.neg = negative;
        self.pos = positive;
        Ok(self)
    }
    pub fn classes(&self) -> &[T] {
        self.encoder.classes()
    }
    fn width(&self) -> usize {
        match self.classes().len() {
            1 | 2 => 1,
            n => n,
        }
    }
    fn positive(&self, v: &T) -> Result<Option<usize>> {
        let id = self.encoder.lookup(v)?;
        Ok(if self.width() == 1 {
            (id == Some(1)).then_some(0)
        } else {
            id
        })
    }
    pub fn transform(&self, y: &[T]) -> Result<Matrix> {
        let mut out = Matrix::from_elem((y.len(), self.width()), self.neg);
        for (i, v) in y.iter().enumerate() {
            if let Some(j) = self.positive(v)? {
                out[[i, j]] = self.pos;
            }
        }
        Ok(out)
    }
    pub fn transform_sparse(&self, y: &[T]) -> Result<CsrMatrix> {
        if self.neg != 0. {
            return Err("CSR requires zero negative label");
        }
        indicators(y.len(), self.width(), self.pos, |i, cols| {
            cols.extend(self.positive(&y[i])?);
            Ok(())
        })
    }
    /// Decode dense or compressed scores without expanding the indicator matrix.
    pub fn inverse_transform<'a>(&self, scores: impl Into<Features<'a>>) -> Result<Vec<T>> {
        self.inverse_at(scores, self.neg / 2. + self.pos / 2.)
    }
    /// Binary scores strictly above the threshold select the larger class.
    /// For multiclass scores choose the first maximum, including implicit zeros.
    pub fn inverse_at<'a>(
        &self,
        scores: impl Into<Features<'a>>,
        threshold: f64,
    ) -> Result<Vec<T>> {
        let scores = scores.into();
        match scores {
            Features::Dense(x) => check(x, self.width())?,
            Features::Sparse(x) if x.shape().1 != self.width() => {
                return Err("label score width mismatch");
            }
            Features::Sparse(_) => {}
        }
        if !threshold.is_finite() {
            return Err("invalid threshold");
        }
        let classes = self.classes();
        Ok((0..scores.shape().0)
            .map(|i| {
                let code = match (classes.len(), scores) {
                    (1, _) => 0,
                    (2, Features::Dense(x)) => usize::from(x[[i, 0]] > threshold),
                    (2, Features::Sparse(x)) => usize::from(x.value(i, 0) > threshold),
                    (_, Features::Dense(x)) => argmax(x.row(i)),
                    (_, Features::Sparse(x)) => sparse_argmax(x, i),
                };
                classes[code].clone()
            })
            .collect())
    }
}

// Sorted, distinct columns mean the first missing index is the length
// of the contiguous prefix. No later implicit zero can beat that one.
fn sparse_argmax(scores: &CsrMatrix, i: usize) -> usize {
    let mut gap = 0;
    let (mut best, mut maximum) = (0, f64::NEG_INFINITY);
    for (j, value) in scores.row(i) {
        if j == gap {
            gap += 1;
        }
        if value > maximum {
            (best, maximum) = (j, value);
        }
    }
    if gap < scores.shape().1 && (maximum < 0. || (maximum == 0. && gap < best)) {
        gap
    } else {
        best
    }
}

/// Each row is a set of labels. Duplicates count once and unknown labels
/// are ignored. Columns follow the sorted training vocabulary or the
/// exact order supplied to [`Self::from_classes`].
#[derive(Clone)]
pub struct MultiLabelBinarizer<T> {
    classes: Vec<T>,
    // Sorted positions in `classes`, omitted for an already sorted axis.
    search: Vec<usize>,
}

#[cfg(feature = "serde")]
impl<T: serde::Serialize> serde::Serialize for MultiLabelBinarizer<T> {
    fn serialize<S: serde::Serializer>(&self, s: S) -> std::result::Result<S::Ok, S::Error> {
        // Preserve the sorted-array record. Only a nonstandard order
        // needs a declaration, never a separately serialized search index.
        if self.search.is_empty() {
            self.classes.serialize(s)
        } else {
            s.serialize_newtype_variant("MultiLabelBinarizer", 0, "classes", &self.classes)
        }
    }
}

#[cfg(feature = "serde")]
impl<'de, T: serde::Deserialize<'de> + PartialOrd> serde::Deserialize<'de>
    for MultiLabelBinarizer<T>
{
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        #[derive(serde::Deserialize)]
        #[serde(bound(deserialize = "T: serde::Deserialize<'de> + PartialOrd"))]
        enum State<T> {
            #[serde(rename = "classes")]
            Declared(Vec<T>),
            #[serde(untagged)]
            Sorted(#[serde(deserialize_with = "nonempty_labels")] LabelEncoder<T>),
        }
        match State::deserialize(d)? {
            State::Sorted(encoder) => Ok(Self::sorted(encoder)),
            State::Declared(classes) => {
                Self::from_classes(classes).map_err(serde::de::Error::custom)
            }
        }
    }
}

impl<T: PartialOrd> MultiLabelBinarizer<T> {
    fn sorted(encoder: LabelEncoder<T>) -> Self {
        Self {
            classes: encoder.classes,
            search: vec![],
        }
    }

    /// Fix the column axis before seeing any rows, including classes
    /// absent from a particular training split.
    pub fn from_classes(classes: Vec<T>) -> Result<Self> {
        if classes.is_empty() || classes.iter().any(|v| v.partial_cmp(v).is_none()) {
            return Err("expected nonempty, ordered classes");
        }
        let mut search = Vec::new();
        if !classes.is_sorted_by(|a, b| a < b) {
            search.extend(0..classes.len());
            search.sort_unstable_by(|&i, &j| {
                classes[i]
                    .partial_cmp(&classes[j])
                    .unwrap_or(Ordering::Equal)
            });
            if !search.is_sorted_by(|&i, &j| classes[i] < classes[j]) {
                return Err("classes contain duplicate or incomparable labels");
            }
        }
        Ok(Self { classes, search })
    }

    pub fn classes(&self) -> &[T] {
        &self.classes
    }

    fn column(&self, value: &T) -> Result<Option<usize>> {
        if self.search.is_empty() {
            return lookup(&self.classes, value);
        }
        if value.partial_cmp(value).is_none() {
            return Err("unordered category");
        }
        Ok(self
            .search
            .binary_search_by(|&j| self.classes[j].partial_cmp(value).unwrap_or(Ordering::Less))
            .ok()
            .map(|rank| self.search[rank]))
    }
}

impl<T: PartialOrd + Clone> MultiLabelBinarizer<T> {
    pub fn fit(rows: &[impl AsRef<[T]>]) -> Result<Self> {
        LabelEncoder::learn(rows.iter().flat_map(|r| r.as_ref())).map(Self::sorted)
    }
    pub fn transform_sparse(&self, rows: &[impl AsRef<[T]>]) -> Result<CsrMatrix> {
        let mut ids = Vec::new();
        indicators(rows.len(), self.classes().len(), 1., |i, cols| {
            ids.clear();
            for v in rows[i].as_ref() {
                ids.extend(self.column(v)?);
            }
            ids.sort_unstable();
            ids.dedup();
            cols.extend_from_slice(&ids);
            Ok(())
        })
    }
    pub fn transform(&self, rows: &[impl AsRef<[T]>]) -> Result<Matrix> {
        Ok(self.transform_sparse(rows)?.to_dense())
    }
    pub fn inverse_transform<'a>(
        &self,
        values: impl Into<crate::csr::Features<'a>>,
    ) -> Result<Vec<Vec<T>>> {
        let x = values.into();
        x.validate(|&v| v == 0. || v == 1.)?;
        if x.shape().1 != self.classes().len() {
            return Err("expected one column per class");
        }
        let mut rows = vec![Vec::new(); x.shape().0];
        for (i, row) in rows.iter_mut().enumerate() {
            x.visit(i, |j, v| {
                if v == 1. {
                    row.push(self.classes()[j].clone());
                }
            });
        }
        Ok(rows)
    }
}
