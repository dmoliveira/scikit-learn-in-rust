//! Decode a bounded checkpoint field independently of the other fields'
//! order. A format can supply an exact length or stream entries one by one.
use serde::{
    Deserialize, Deserializer,
    de::{DeserializeSeed, Error, Expected, SeqAccess, Visitor},
};
use std::{convert::Infallible, fmt, ops::RangeInclusive};

#[cfg(test)]
mod tests;

pub(super) struct Series<T> {
    pub(super) lengths: RangeInclusive<usize>,
    pub(super) name: &'static str,
    pub(super) check: fn(&T) -> crate::Result<()>,
}

// Once the buffer is full, ask only whether another entry exists.
// In particular, don't deserialize an oversized or malformed extra value
// just to report a length error.
struct Excess<'a> {
    length: usize,
    expected: &'a dyn Expected,
}

impl<'de> DeserializeSeed<'de> for Excess<'_> {
    type Value = Infallible;

    fn deserialize<D: Deserializer<'de>>(self, _: D) -> Result<Infallible, D::Error> {
        Err(D::Error::invalid_length(self.length, self.expected))
    }
}

impl<'de, T: Deserialize<'de>> Visitor<'de> for Series<T> {
    type Value = Vec<T>;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self.lengths.start() {
            0 => f.write_str("at most ")?,
            n => write!(f, "{n} to ")?,
        }
        write!(f, "{} {}", self.lengths.end(), self.name)
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Vec<T>, A::Error> {
        let limit = *self.lengths.end();
        let size = seq.size_hint().unwrap_or(0);
        if size > limit {
            return Err(A::Error::invalid_length(size, &self));
        }
        let mut values = Vec::with_capacity(size);
        while values.len() < limit {
            let Some(value) = seq.next_element()? else {
                if values.len() < *self.lengths.start() {
                    return Err(A::Error::invalid_length(values.len(), &self));
                }
                return Ok(values);
            };
            (self.check)(&value).map_err(A::Error::custom)?;
            values.push(value);
        }
        seq.next_element_seed(Excess {
            length: limit + 1,
            expected: &self,
        })?;
        Ok(values)
    }
}
