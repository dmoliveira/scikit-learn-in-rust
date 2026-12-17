//! Check the complete continuation state before exposing a fitted network.
use super::{Layer, MlpClassifierFit, MlpRegressorFit, Network};
use serde::{Deserialize, Deserializer, de::Error};

impl Layer {
    pub(super) fn valid_shape_and_values(&self, shape: (usize, usize)) -> bool {
        self.weights.dim() == shape && self.biases.len() == shape.1 && self.is_finite()
    }
}

impl Network {
    fn validate_snapshot(&self, outputs: usize) -> crate::Result<()> {
        self.options.validate()?;
        self.training.validate()?;
        let hidden = &self.options.hidden_layer_sizes;
        if self.layers.len() != hidden.len() + 1 {
            return Err("invalid MLP layer count");
        }
        let mut width = self.layers[0].weights.nrows();
        for (layer, &next) in self.layers.iter().zip(hidden.iter().chain([&outputs])) {
            if width == 0 || !layer.valid_shape_and_values((width, next)) {
                return Err("invalid MLP layer");
            }
            width = next;
        }

        let held = self.training.validation_fraction.is_some();
        let epochs = self.loss_curve.len();
        if epochs == 0
            || self.samples < epochs
            || self.validation_scores.len() > epochs - usize::from(!held)
            || (held && self.validation_scores.is_empty())
            || self
                .loss_curve
                .iter()
                .chain(&self.validation_scores)
                .any(|v| !v.is_finite())
        {
            return Err("invalid MLP training history");
        }
        // Previous calls can have different batch sizes, validation modes
        // and tolerances. Check the active monitor against its own history.
        let history = if held {
            &self.validation_scores
        } else {
            // Switching from validation resets patience. At most the
            // non-validation epoch count can belong to this loss suffix.
            &self.loss_curve[self.validation_scores.len()..]
        };
        match (&self.patience, self.options.tol) {
            (None, None) => {}
            (Some(p), Some(tol)) if p.valid_snapshot(tol, history, held) => {}
            _ => return Err("invalid MLP stopping state"),
        }
        if self.options.shuffle && !held {
            let n = self.order.len();
            if n == 0 || n > self.samples - (epochs - 1) || (epochs == 1 && n != self.samples) {
                return Err("invalid MLP shuffle length");
            }
            let mut seen = vec![false; n];
            for &i in &self.order {
                if i >= n || seen[i] {
                    return Err("invalid MLP row permutation");
                }
                seen[i] = true;
            }
        } else if !self.order.is_empty() {
            return Err("unexpected MLP row permutation");
        }
        if !self.optimizer.valid_snapshot(self) {
            return Err("invalid MLP optimizer state");
        }
        Ok(())
    }
}

impl<'de> Deserialize<'de> for MlpRegressorFit {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(rename = "MlpRegressorFit", deny_unknown_fields)]
        struct Snapshot {
            network: Network,
        }
        let Snapshot { network } = Snapshot::deserialize(d)?;
        network.validate_snapshot(1).map_err(D::Error::custom)?;
        Ok(Self { network })
    }
}

impl<'de> Deserialize<'de> for MlpClassifierFit {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(rename = "MlpClassifierFit", deny_unknown_fields)]
        struct Snapshot {
            network: Network,
            classes: Vec<usize>,
        }
        let Snapshot { network, classes } = Snapshot::deserialize(d)?;
        if classes.windows(2).any(|pair| pair[0] >= pair[1]) {
            return Err(D::Error::custom("invalid MLP classes"));
        }
        let outputs =
            super::class_outputs(classes.len(), network.training).map_err(D::Error::custom)?;
        network
            .validate_snapshot(outputs)
            .map_err(D::Error::custom)?;
        Ok(Self { network, classes })
    }
}
