//! Keep the original sorted triple strict. A named record opts into
//! declaration order. Neither representation stores indices or offsets.
use super::{DropCategory, OneHotEncoder};
use serde::{Deserialize, Deserializer, Serialize, Serializer, de};
use std::{fmt, marker::PhantomData};

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Declared<C> {
    categories: C,
    drop: DropCategory,
    ignore_unknown: bool,
}

impl<T: Serialize + PartialOrd + Clone> Serialize for OneHotEncoder<T> {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        let categories = self.categories().collect::<Vec<_>>();
        if self.ordinal.has_custom_order() {
            Declared {
                categories,
                drop: self.drop,
                ignore_unknown: self.ignore_unknown,
            }
            .serialize(s)
        } else {
            (categories, self.drop, self.ignore_unknown).serialize(s)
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
        let saved = Declared::deserialize(de::value::MapAccessDeserializer::new(map))?;
        Self::Value::from_declared_categories(saved.categories, saved.drop, saved.ignore_unknown)
            .map_err(de::Error::custom)
    }
}

impl<'de, T: Deserialize<'de> + PartialOrd + Clone> Deserialize<'de> for OneHotEncoder<T> {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        d.deserialize_any(Schema(PhantomData))
    }
}
