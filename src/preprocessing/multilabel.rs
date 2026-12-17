use super::labels::{LabelEncoder, LabelOrder, indicators};
use crate::{
    Matrix, Result,
    csr::{CsrMatrix, Features},
};

/// One column per class. Repeated labels count once; unknown labels are ignored.
///
/// [`Self::fit`] learns sorted classes. Use [`Self::from_classes`] to fix the
/// column order before seeing any rows, including classes absent from a batch.
///
/// ```
/// use sklearn_rust::{array, preprocessing::MultiLabelBinarizer};
/// let weather = MultiLabelBinarizer::from_classes(vec!["wind", "snow", "rain"])?;
/// let x = weather.transform_sparse(&[["rain", "wind", "rain"]])?;
/// assert_eq!(x.to_dense(), array![[1., 0., 1.]]);
/// assert_eq!(weather.inverse_transform(&x)?, [vec!["wind", "rain"]]);
/// # Ok::<_, &'static str>(())
/// ```
#[derive(Clone)]
pub struct MultiLabelBinarizer<T> {
    classes: Vec<T>,
    by_label: LabelOrder,
}

impl<T: PartialOrd> MultiLabelBinarizer<T> {
    fn learned(encoder: LabelEncoder<T>) -> Self {
        Self {
            classes: encoder.into_classes(),
            by_label: LabelOrder::default(),
        }
    }

    /// Preserve the declared order without storing a second copy of any label.
    pub fn from_classes(classes: Vec<T>) -> Result<Self> {
        let by_label = LabelOrder::declared(&classes)?;
        Ok(Self { classes, by_label })
    }

    pub fn classes(&self) -> &[T] {
        &self.classes
    }

    /// Replace `columns` with the sorted, distinct positives for one row.
    /// Streaming callers can reuse their buffer and report unknown labels
    /// without scanning a one-shot input twice.
    pub fn active_columns<'a>(
        &self,
        row: &'a [T],
        columns: &mut Vec<usize>,
        mut unknown: impl FnMut(&'a T),
    ) -> Result<()> {
        columns.clear();
        for value in row {
            match self.by_label.lookup(&self.classes, value)? {
                Some(i) => columns.push(i),
                None => unknown(value),
            }
        }
        columns.sort_unstable();
        columns.dedup();
        Ok(())
    }

    /// Like other [`CsrMatrix`] constructors, requires nonzero dimensions.
    pub fn transform_sparse(&self, rows: &[impl AsRef<[T]>]) -> Result<CsrMatrix> {
        let mut ids = Vec::new();
        indicators(rows.len(), self.classes.len(), 1., |i, cols| {
            self.active_columns(rows[i].as_ref(), &mut ids, |_| {})?;
            cols.extend_from_slice(&ids);
            Ok(())
        })
    }

    pub fn transform(&self, rows: &[impl AsRef<[T]>]) -> Result<Matrix> {
        if rows.is_empty() || self.classes.is_empty() {
            return Ok(Matrix::zeros((rows.len(), self.classes.len())));
        }
        Ok(self.transform_sparse(rows)?.to_dense())
    }
}

impl<T: PartialOrd + Clone> MultiLabelBinarizer<T> {
    pub fn fit(rows: &[impl AsRef<[T]>]) -> Result<Self> {
        let encoder = LabelEncoder::learn(rows.iter().flat_map(|r| r.as_ref()))?;
        Ok(Self::learned(encoder))
    }

    pub fn inverse_transform<'a>(&self, values: impl Into<Features<'a>>) -> Result<Vec<Vec<T>>> {
        let x = values.into();
        let (n, width) = x.shape();
        if width != self.classes.len() {
            return Err("expected one column per class");
        }
        if n != 0 && width != 0 {
            x.validate(|&v| v == 0. || v == 1.)?;
        }
        let mut rows = vec![Vec::new(); n];
        for (i, row) in rows.iter_mut().enumerate() {
            x.visit(i, |j, v| {
                if v == 1. {
                    row.push(self.classes[j].clone());
                }
            });
        }
        Ok(rows)
    }
}

// A bare sequence remains the checked, nonempty sorted vocabulary from v0.10.
// Only a named record may change column order. Never trust a stored permutation.
#[cfg(feature = "serde")]
mod checkpoint {
    use super::{super::labels::nonempty_labels, MultiLabelBinarizer};
    use serde::{Deserialize, Deserializer, Serialize, Serializer, de};
    use std::{fmt, marker::PhantomData};

    #[derive(Serialize, Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Declared<C> {
        classes: C,
    }

    impl<T: Serialize> Serialize for MultiLabelBinarizer<T> {
        fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
            if self.by_label.is_identity() && !self.classes.is_empty() {
                self.classes.serialize(s)
            } else {
                Declared {
                    classes: &self.classes,
                }
                .serialize(s)
            }
        }
    }

    struct Vocabulary<T>(PhantomData<T>);

    impl<'de, T: Deserialize<'de> + PartialOrd> de::Visitor<'de> for Vocabulary<T> {
        type Value = MultiLabelBinarizer<T>;

        fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str("a sorted vocabulary or declared class order")
        }

        fn visit_seq<A: de::SeqAccess<'de>>(self, seq: A) -> Result<Self::Value, A::Error> {
            nonempty_labels(de::value::SeqAccessDeserializer::new(seq)).map(Self::Value::learned)
        }

        fn visit_map<A: de::MapAccess<'de>>(self, map: A) -> Result<Self::Value, A::Error> {
            let record = Declared::deserialize(de::value::MapAccessDeserializer::new(map))?;
            Self::Value::from_classes(record.classes).map_err(de::Error::custom)
        }
    }

    impl<'de, T: Deserialize<'de> + PartialOrd> Deserialize<'de> for MultiLabelBinarizer<T> {
        fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
            d.deserialize_any(Vocabulary(PhantomData))
        }
    }
}
