use super::{DMatrix, PCA, Projection};
use crate::{Matrix, Result, Vector, preprocessing::StandardScaler};
use std::ops::Deref;

/// Train on a first dense batch, then update with `StreamingPCA::partial_fit`.
/// Past rows are represented by the retained singular vectors and feature moments.
/// With fewer than `n_features` components, results depend on batch boundaries.
pub struct IncrementalPCA {
    pub n_components: usize,
    pub whiten: bool,
}

/// The persistent state occupies `O(n_features × n_components)` memory.
#[derive(Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct StreamingPCA {
    projection: Projection,
    moments: StandardScaler,
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for StreamingPCA {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        #[derive(serde::Deserialize)]
        #[serde(rename = "StreamingPCA", deny_unknown_fields)]
        struct State {
            projection: Projection,
            moments: StandardScaler,
        }
        let State {
            projection,
            moments,
        } = State::deserialize(d)?;
        if projection.centering.is_none()
            || moments.mean().len() != projection.mean.len()
            || moments.count() < projection.components.nrows().max(2)
        {
            return Err(serde::de::Error::custom(
                "inconsistent incremental PCA moments",
            ));
        }
        Ok(Self {
            projection,
            moments,
        })
    }
}

impl IncrementalPCA {
    pub fn new(n_components: usize) -> Self {
        Self {
            n_components,
            whiten: false,
        }
    }
    pub fn with_whiten(mut self, whiten: bool) -> Self {
        self.whiten = whiten;
        self
    }
    pub fn fit(&self, x: &Matrix, _: &()) -> Result<StreamingPCA> {
        self.fit_matrix(x)
    }

    pub fn fit_matrix(&self, x: &Matrix) -> Result<StreamingPCA> {
        let projection = PCA::new(self.n_components)
            .with_whiten(self.whiten)
            .fit_matrix(x)?;
        Ok(StreamingPCA {
            projection,
            moments: StandardScaler::fit(x)?,
        })
    }
}

impl Deref for StreamingPCA {
    type Target = Projection;
    fn deref(&self) -> &Self::Target {
        &self.projection
    }
}

impl StreamingPCA {
    pub fn n_samples_seen(&self) -> usize {
        self.moments.count()
    }
    pub fn var(&self) -> Vector {
        self.moments.variance()
    }

    /// Stack the old basis weighted by its singular values, the centered
    /// new batch, and one row for the change of mean between batches.
    pub fn partial_fit(&mut self, x: &Matrix) -> Result<()> {
        let (m, p) = x.dim();
        let k = self.components.nrows();
        if p != self.components.ncols() {
            return Err("feature count mismatch");
        }
        let batch = StandardScaler::fit(x)?;
        let mut moments = self.moments.clone();
        moments.merge(&batch)?;
        let n = moments.count();
        let correction = (self.n_samples_seen() as f64 / n as f64 * m as f64).sqrt();
        let stack = DMatrix::from_fn(k + m + 1, p, |i, j| {
            if i < k {
                self.singular_values[i] * self.components[[i, j]]
            } else if i < k + m {
                x[[i - k, j]] - batch.mean()[j]
            } else {
                correction * (self.moments.mean()[j] - batch.mean()[j])
            }
        });
        let total = moments.variance().sum() * (n as f64 / (n - 1) as f64);
        // The discarded axes belong to the full stack, even when the
        // incoming batch by itself has only k rows.
        let fit = PCA::new(k).with_whiten(self.whiten).fit_centered(
            stack,
            moments.mean().clone(),
            n,
            Some(total),
        )?;
        self.projection = fit;
        self.moments = moments;
        Ok(())
    }
}
