//! Read large fitted matrices in ndarray's existing version-1 format.
//! The caller validates the values and estimator-specific dimensions.
use crate::Matrix;
use serde::{
    Deserialize, Deserializer,
    de::{Error, SeqAccess, Visitor},
};
use std::fmt;

pub(crate) fn read<'de, D: Deserializer<'de>>(d: D) -> Result<Matrix, D::Error> {
    #[derive(Deserialize)]
    #[serde(rename = "Array", deny_unknown_fields)]
    struct Array {
        v: u8,
        dim: [usize; 2],
        #[serde(deserialize_with = "entries")]
        data: Vec<f64>,
    }
    let Array { v, dim, data } = Array::deserialize(d)?;
    if v != 1 {
        return Err(D::Error::custom("unknown matrix version"));
    }
    Matrix::from_shape_vec(dim, data).map_err(D::Error::custom)
}

/// Apply the same reservation bound to optional solver state.
pub(crate) fn optional<'de, D: Deserializer<'de>>(d: D) -> Result<Option<Matrix>, D::Error> {
    #[derive(Deserialize)]
    #[serde(transparent)]
    struct Stored(#[serde(deserialize_with = "read")] Matrix);
    Ok(Option::<Stored>::deserialize(d)?.map(|a| a.0))
}

/// Some solvers pack the features of each component together, others
/// pack all components of a feature. Preserve that choice: changing the
/// strides can change the reduction order of later dot products.
pub(crate) mod layout {
    use super::Matrix;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub fn serialize<S: Serializer>(a: &Matrix, s: S) -> Result<S::Ok, S::Error> {
        let transposed = !a.is_standard_layout();
        (transposed, if transposed { a.t() } else { a.view() }).serialize(s)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Matrix, D::Error> {
        #[derive(Deserialize)]
        struct Stored(bool, #[serde(deserialize_with = "super::read")] Matrix);
        let Stored(transposed, a) = Stored::deserialize(d)?;
        Ok(if transposed { a.reversed_axes() } else { a })
    }
}

fn entries<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<f64>, D::Error> {
    struct Entries;
    impl<'de> Visitor<'de> for Entries {
        type Value = Vec<f64>;

        fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str("the entries of a matrix")
        }

        fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
            // Repeatedly growing the buffer can leave hundreds of MiB
            // resident after a reload. Bound speculative allocation even
            // for corrupt hints; longer and unhinted sequences still work.
            const MAX_RESERVE: usize = (8 << 20) / size_of::<f64>();
            // For a matrix just over 8 MiB, starting at 8 MiB can make
            // Vec grow to 16 MiB for one more row. Halve the hint until
            // it fits so doubling will land close to the requested size.
            let mut capacity = seq.size_hint().unwrap_or(0);
            while capacity > MAX_RESERVE {
                capacity = capacity.div_ceil(2);
            }
            let mut data = Vec::with_capacity(capacity);
            while let Some(v) = seq.next_element()? {
                data.push(v);
            }
            Ok(data)
        }
    }
    d.deserialize_seq(Entries)
}
