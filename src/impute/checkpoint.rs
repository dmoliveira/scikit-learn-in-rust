use super::{Imputation, Marker, MissingIndicator, Vector};
use serde::{Deserialize, Deserializer, de::Error};

impl<'de> Deserialize<'de> for Marker {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let marker = Option::<f64>::deserialize(d)?;
        if marker.is_some_and(|v| !v.is_finite()) {
            return Err(D::Error::custom("invalid missing-value marker"));
        }
        Ok(Self(marker))
    }
}

impl<'de> Deserialize<'de> for Imputation {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(rename = "Imputation", deny_unknown_fields)]
        struct Snapshot {
            #[serde(deserialize_with = "crate::nullable::vector")]
            statistics: Vector,
            #[serde(default)]
            indicator: Option<MissingIndicator>,
            #[serde(default)]
            marker: Marker,
        }
        let Snapshot {
            statistics,
            indicator,
            marker,
        } = Snapshot::deserialize(d)?;
        if statistics.is_empty() {
            return Err(D::Error::custom("empty imputation statistics"));
        }
        // Every dropped value column was entirely missing during training.
        if let Some(flags) = &indicator
            && (flags.width != statistics.len()
                || flags.error_on_new
                || flags.marker != marker
                || statistics
                    .iter()
                    .enumerate()
                    .any(|(j, v)| v.is_nan() && flags.columns.binary_search(&j).is_err()))
        {
            return Err(D::Error::custom("inconsistent imputation indicators"));
        }
        // Dropped columns have no statistic. A kept all-missing column
        // has an explicit zero and must still occupy an output column.
        let retained = statistics
            .iter()
            .enumerate()
            .filter_map(|(j, v)| v.is_finite().then_some(j))
            .collect();
        Ok(Self {
            statistics,
            retained,
            indicator,
            marker,
        })
    }
}

impl<'de> Deserialize<'de> for MissingIndicator {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(rename = "MissingIndicator", deny_unknown_fields)]
        struct Snapshot {
            width: usize,
            columns: Vec<usize>,
            error_on_new: bool,
            #[serde(default)]
            marker: Marker,
        }
        let Snapshot {
            width,
            columns,
            error_on_new,
            marker,
        } = Snapshot::deserialize(d)?;
        if width == 0
            || columns.last().is_some_and(|&j| j >= width)
            || columns.windows(2).any(|w| w[0] >= w[1])
        {
            return Err(D::Error::custom("invalid missing indicator columns"));
        }
        Ok(Self {
            width,
            columns,
            error_on_new,
            marker,
        })
    }
}
