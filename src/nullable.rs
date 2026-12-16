//! Checkpoints for observed numbers and missing readings. Write missing
//! values explicitly as `None` so JSON and binary formats agree.
use crate::Vector;
use ndarray::{Array, Dimension};
use serde::{
    Deserializer, Serializer,
    de::{Error, SeqAccess, Visitor},
};
use std::fmt;

pub(crate) fn write<S: Serializer, D: Dimension>(
    values: &Array<f64, D>,
    s: S,
) -> Result<S::Ok, S::Error> {
    s.collect_seq(values.iter().map(|&v| (!v.is_nan()).then_some(v)))
}

pub(crate) fn vector<'de, D: Deserializer<'de>>(d: D) -> Result<Vector, D::Error> {
    read(d).map(Vector::from_vec)
}

// Decode directly into the fitted buffer. A donor matrix can contain
// millions of cells; avoid a matrix-sized temporary Vec<Option<f64>>.
pub(crate) fn read<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<f64>, D::Error> {
    struct Values;
    impl<'de> Visitor<'de> for Values {
        type Value = Vec<f64>;

        fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str("a sequence of finite numbers or missing values")
        }

        fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
            let mut values = Vec::with_capacity(seq.size_hint().unwrap_or(0).min(131_072));
            while let Some(cell) = seq.next_element::<Option<f64>>()? {
                if cell.is_some_and(|v| !v.is_finite()) {
                    return Err(A::Error::custom("expected a finite observation"));
                }
                values.push(cell.unwrap_or(f64::NAN));
            }
            Ok(values)
        }
    }
    d.deserialize_seq(Values)
}
