//! A unit divisor can be a fallback for a constant column. Keep the
//! extrema themselves so the next batch can distinguish the two cases.
use super::{MaxAbsScaler, MinMaxScaler, RobustScaler, Vector, nonzero};
use serde::{Deserialize, Deserializer, Serialize, Serializer, de::Error};

// Keep the v1 ndarray envelope and its binary f64 cells. JSON has no NaN:
// mark undefined statistics with null, without changing finite records.
pub(super) fn write<S: Serializer>(v: &Vector, s: S) -> Result<S::Ok, S::Error> {
    if s.is_human_readable() && v.iter().any(|x| x.is_nan()) {
        v.mapv(|x| (!x.is_nan()).then_some(x)).serialize(s)
    } else {
        v.serialize(s)
    }
}

fn read<'de, D: Deserializer<'de>>(d: D) -> Result<Vector, D::Error> {
    if d.is_human_readable() {
        let cells = ndarray::Array1::<Option<f64>>::deserialize(d)?;
        Ok(cells.mapv_into_any(|x| x.unwrap_or(f64::NAN)))
    } else {
        Vector::deserialize(d)
    }
}

fn default_range() -> (f64, f64) {
    (0., 1.)
}

pub(super) fn unit_range(bounds: &(f64, f64)) -> bool {
    bounds.0.to_bits() == 0 && bounds.1 == 1.
}

impl<'de> Deserialize<'de> for MinMaxScaler {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(rename = "MinMaxScaler", deny_unknown_fields)]
        struct Snapshot {
            #[serde(deserialize_with = "read")]
            min: Vector,
            #[serde(deserialize_with = "read")]
            max: Vector,
            #[serde(default = "default_range")]
            feature_range: (f64, f64),
        }
        let Snapshot {
            min,
            max,
            feature_range,
        } = Snapshot::deserialize(d)?;
        if min.is_empty() || min.len() != max.len() {
            return Err(D::Error::custom("invalid extrema dimensions"));
        }
        Self::from_extrema(min, max, feature_range).map_err(D::Error::custom)
    }
}

impl<'de> Deserialize<'de> for MaxAbsScaler {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(rename = "MaxAbsScaler", deny_unknown_fields)]
        struct Snapshot {
            #[serde(deserialize_with = "read")]
            max_abs: Vector,
        }
        let Snapshot { max_abs } = Snapshot::deserialize(d)?;
        if max_abs.is_empty() || max_abs.iter().any(|&v| v.is_infinite() || v < 0.) {
            return Err(D::Error::custom("invalid absolute maxima"));
        }
        Ok(Self { max_abs })
    }
}

impl<'de> Deserialize<'de> for RobustScaler {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(rename = "RobustScaler", deny_unknown_fields)]
        struct Snapshot {
            #[serde(deserialize_with = "read")]
            center: Vector,
            #[serde(deserialize_with = "read")]
            scale: Vector,
        }
        let Snapshot { center, scale } = Snapshot::deserialize(d)?;
        if center.is_empty()
            || center.len() != scale.len()
            || center.iter().zip(&scale).any(|(&c, &s)| {
                !(c.is_nan() && s.is_nan() || c.is_finite() && s.is_finite() && nonzero(s) == s)
            })
        {
            return Err(D::Error::custom("invalid robust scaling statistics"));
        }
        Ok(Self { center, scale })
    }
}
