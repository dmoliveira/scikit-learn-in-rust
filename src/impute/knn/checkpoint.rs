//! Preserve donor order (including ties) and rebuild the fallback means,
//! retained columns and indicators from those rows.
use super::{KNNImputer, Marker, Matrix, NeighborImputation, Weights};
use serde::{Deserialize, Deserializer, Serialize, Serializer, de::Error};

// The full build re-exports the backend's weights. Use one wire format.
#[derive(Serialize, Deserialize)]
#[serde(remote = "Weights")]
enum Weight {
    Uniform,
    Distance,
}

#[derive(Serialize, Deserialize)]
#[serde(remote = "KNNImputer", deny_unknown_fields)]
struct Settings {
    n_neighbors: usize,
    #[serde(with = "Weight")]
    weights: Weights,
    keep_empty_features: bool,
    add_indicator: bool,
}

impl Serialize for NeighborImputation {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        #[derive(Serialize)]
        struct Snapshot<'a> {
            #[serde(with = "Settings")]
            config: KNNImputer,
            shape: (usize, usize),
            #[serde(serialize_with = "crate::nullable::write")]
            train: &'a Matrix,
            #[serde(skip_serializing_if = "Marker::is_nan")]
            marker: Marker,
        }
        Snapshot {
            config: self.config,
            shape: self.train.dim(),
            train: &self.train,
            marker: self.marker,
        }
        .serialize(s)
    }
}

impl<'de> Deserialize<'de> for NeighborImputation {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Snapshot {
            #[serde(with = "Settings")]
            config: KNNImputer,
            shape: (usize, usize),
            #[serde(deserialize_with = "crate::nullable::read")]
            train: Vec<f64>,
            #[serde(default)]
            marker: Marker,
        }
        let Snapshot {
            config,
            shape,
            train,
            marker,
        } = Snapshot::deserialize(d)?;
        let donors = Matrix::from_shape_vec(shape, train).map_err(D::Error::custom)?;
        config
            .fit_owned_with_marker(donors, marker.value())
            .map_err(D::Error::custom)
    }
}
