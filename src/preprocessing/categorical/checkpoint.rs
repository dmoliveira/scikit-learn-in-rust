//! Keep the original sorted triple strict. A named record opts into
//! declaration order, frequency groups or per-field baselines. Derived
//! lookup tables and offsets are rebuilt from checked positions.
use super::{DropCategory, OneHotEncoder, OrdinalEncoder, UnknownCategory};
use serde::{Deserialize, Deserializer, Serialize, Serializer, de};
use std::{fmt, marker::PhantomData};

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Declared<C, M> {
    categories: C,
    drop: DropCategory,
    ignore_unknown: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    infrequent: Option<Vec<Vec<usize>>>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    route_unknown: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    manual: Option<M>,
}

impl<T: Serialize + PartialOrd + Clone> Serialize for OneHotEncoder<T> {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        let categories = self.categories().collect::<Vec<_>>();
        let grouped = self.ordinal.has_infrequent();
        let ignore_unknown = self.unknown != UnknownCategory::Error;
        if self.ordinal.has_custom_order() || grouped || !self.manual.is_empty() {
            Declared {
                categories,
                drop: self.drop,
                ignore_unknown,
                infrequent: grouped.then(|| self.infrequent_indices()),
                route_unknown: grouped && self.unknown == UnknownCategory::InfrequentIfExist,
                manual: (!self.manual.is_empty()).then_some(&self.manual),
            }
            .serialize(s)
        } else {
            (categories, self.drop, ignore_unknown).serialize(s)
        }
    }
}

// Dispatch on the outer container so a large vocabulary is read only once.
struct Schema<T>(PhantomData<T>);

impl<'de, T: Deserialize<'de> + PartialOrd + Clone> de::Visitor<'de> for Schema<T> {
    type Value = OneHotEncoder<T>;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a sorted one-hot schema or a declared category order")
    }

    fn visit_seq<A: de::SeqAccess<'de>>(self, seq: A) -> Result<Self::Value, A::Error> {
        let (categories, drop, ignore) =
            Deserialize::deserialize(de::value::SeqAccessDeserializer::new(seq))?;
        Self::Value::from_categories(categories, drop, ignore).map_err(de::Error::custom)
    }

    fn visit_map<A: de::MapAccess<'de>>(self, map: A) -> Result<Self::Value, A::Error> {
        let saved: Declared<Vec<Vec<T>>, Vec<usize>> =
            Declared::deserialize(de::value::MapAccessDeserializer::new(map))?;
        let mut ordinal = OrdinalEncoder::from_declared_categories(saved.categories)
            .map_err(de::Error::custom)?;
        if let Some(positions) = saved.infrequent {
            if positions.iter().all(Vec::is_empty) {
                return Err(de::Error::custom("empty frequency grouping"));
            }
            ordinal
                .restore_groups(positions)
                .map_err(de::Error::custom)?;
        }
        let unknown = if saved.route_unknown {
            if !saved.ignore_unknown || !ordinal.has_infrequent() {
                return Err(de::Error::custom("invalid infrequent fallback"));
            }
            UnknownCategory::InfrequentIfExist
        } else {
            UnknownCategory::legacy(saved.ignore_unknown)
        };
        if saved.manual.as_ref().is_some_and(Vec::is_empty) {
            return Err(de::Error::custom("empty manual drop list"));
        }
        Self::Value::with_ordinal(
            ordinal,
            saved.drop,
            unknown,
            saved.manual.unwrap_or_default(),
        )
        .map_err(de::Error::custom)
    }
}

impl<'de, T: Deserialize<'de> + PartialOrd + Clone> Deserialize<'de> for OneHotEncoder<T> {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        d.deserialize_any(Schema(PhantomData))
    }
}
