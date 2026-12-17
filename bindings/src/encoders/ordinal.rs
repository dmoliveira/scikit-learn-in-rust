//! Rebuild the missing predicate locally. Keep the old vocabulary/code
//! triple byte-for-byte for every encoder without an actual pool.
use super::{Array2, CatVal, CategoryOptions, OrdinalEncoder};
use crate::invalid;
use pyo3::{exceptions::PyValueError, prelude::*, types::PyList};
use serde::{Deserialize, Deserializer, Serialize, Serializer, de};
use std::{fmt, marker::PhantomData};

pub(super) trait Key: PartialOrd + Clone {
    fn missing(&self) -> bool;
    fn valid(&self) -> bool {
        true
    }
}

impl Key for f64 {
    fn missing(&self) -> bool {
        self.is_nan()
    }

    fn valid(&self) -> bool {
        !self.is_infinite()
    }
}

impl Key for CatVal {
    fn missing(&self) -> bool {
        matches!(self, CatVal::Nan)
    }
}

pub(super) fn fit<T: Key + Send + Sync>(
    py: Python<'_>,
    table: &Array2<T>,
    missing: f64,
    unknown: Option<f64>,
    options: CategoryOptions<T>,
    names: Option<&Bound<'_, PyList>>,
) -> PyResult<OrdinalEncoder<T>> {
    if let Some(columns) = &options.categories
        && columns.iter().flatten().any(|v| !v.valid())
    {
        return Err(invalid("expected finite categories or NaN"));
    }
    // A nonnegative code can collide with a compact code. Learn once,
    // then report just the fields in which that collision actually occurs.
    let initial = if missing >= 0. { f64::NAN } else { missing };
    let model = py
        .detach(|| options.fit_ordinal_with_missing(table, T::missing, initial, unknown))
        .map_err(invalid)?;
    if missing >= 0. {
        let mut conflicts = model
            .missing_features()
            .filter_map(|(j, width)| (missing < width as f64).then_some(j))
            .peekable();
        if conflicts.peek().is_some() {
            let fields = PyList::empty(py);
            for j in conflicts {
                match names {
                    Some(names) => fields.append(names.get_item(j)?)?,
                    None => fields.append(j)?,
                }
            }
            return Err(PyValueError::new_err(format!(
                "encoded_missing_value ({missing}) is already used to encode a known category in features: {fields}"
            )));
        }
    } else {
        return Ok(model);
    }
    model.with_missing_value(missing).map_err(invalid)
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Grouped<C> {
    categories: C,
    unknown: Option<f64>,
    missing: f64,
    infrequent: Vec<Vec<usize>>,
}

pub(super) fn serialize<T: Key + Serialize, S: Serializer>(
    model: &OrdinalEncoder<T>,
    s: S,
) -> Result<S::Ok, S::Error> {
    let (unknown, missing) = model.codes();
    let missing = missing.ok_or_else(|| serde::ser::Error::custom("missing ordinal policy"))?;
    let categories = model.categories().collect::<Vec<_>>();
    if model.has_infrequent() {
        Grouped {
            categories,
            unknown,
            missing,
            infrequent: model.infrequent_indices(),
        }
        .serialize(s)
    } else {
        (categories, unknown, missing).serialize(s)
    }
}

pub(super) fn deserialize<'de, T: Key + Deserialize<'de>, D: Deserializer<'de>>(
    d: D,
) -> Result<OrdinalEncoder<T>, D::Error> {
    d.deserialize_any(Schema::<T> {
        declared: false,
        key: PhantomData,
    })
}

pub(super) fn declared<'de, D: Deserializer<'de>>(
    d: D,
) -> Result<OrdinalEncoder<CatVal>, D::Error> {
    d.deserialize_any(Schema::<CatVal> {
        declared: true,
        key: PhantomData,
    })
}

struct Schema<T> {
    declared: bool,
    key: PhantomData<T>,
}

impl<T: Key> Schema<T> {
    fn restore<E: de::Error>(
        self,
        columns: Vec<Vec<T>>,
        unknown: Option<f64>,
        missing: f64,
        groups: Option<Vec<Vec<usize>>>,
    ) -> Result<OrdinalEncoder<T>, E> {
        if columns.iter().flatten().any(|v| !v.valid())
            || !(missing.is_nan() || missing.fract() == 0.)
        {
            return Err(E::custom("invalid ordinal categories or missing code"));
        }
        let model = if let Some(indices) = groups {
            OrdinalEncoder::from_grouped_categories_with_missing(
                columns,
                indices,
                T::missing,
                missing,
            )
        } else if self.declared {
            OrdinalEncoder::from_declared_categories_with_missing(columns, T::missing, missing)
        } else {
            OrdinalEncoder::from_categories_with_missing(columns, T::missing, missing)
        }
        .map_err(E::custom)?;
        if !self.declared && model.has_custom_order() {
            return Err(E::custom("expected sorted ordinal categories"));
        }
        match unknown {
            Some(v) => model.with_unknown_value(v).map_err(E::custom),
            None => Ok(model),
        }
    }
}

impl<'de, T: Key + Deserialize<'de>> de::Visitor<'de> for Schema<T> {
    type Value = OrdinalEncoder<T>;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("ordinal columns and reserved codes, with optional frequency groups")
    }

    fn visit_seq<A: de::SeqAccess<'de>>(self, seq: A) -> Result<Self::Value, A::Error> {
        let (columns, unknown, missing) =
            Deserialize::deserialize(de::value::SeqAccessDeserializer::new(seq))?;
        self.restore(columns, unknown, missing, None)
    }

    fn visit_map<A: de::MapAccess<'de>>(self, map: A) -> Result<Self::Value, A::Error> {
        let record = Grouped::deserialize(de::value::MapAccessDeserializer::new(map))?;
        if record.infrequent.iter().all(Vec::is_empty) {
            return Err(de::Error::custom("empty frequency grouping"));
        }
        self.restore(
            record.categories,
            record.unknown,
            record.missing,
            Some(record.infrequent),
        )
    }
}
