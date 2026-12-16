use super::{MissingIndicator, SimpleImputer, Strategy, validate};
use crate::{
    Axis, Matrix, Result, Vector,
    metrics::pairwise::nan_distance,
    neighbors::{Weights, finish_neighbors, push_neighbor, weighted},
};
use rayon::prelude::*;

#[cfg(feature = "serde")]
mod checkpoint;

/// Fill each missing feature from the nearest training rows that observed it.
/// Distances use only coordinates present in both original rows. Ties prefer
/// the earlier training row; no overlap falls back to the training mean.
#[derive(Clone, Copy, Debug)]
pub struct KNNImputer {
    pub n_neighbors: usize,
    pub weights: Weights,
    pub keep_empty_features: bool,
    pub add_indicator: bool,
}

impl Default for KNNImputer {
    fn default() -> Self {
        Self {
            n_neighbors: 5,
            weights: Weights::Uniform,
            keep_empty_features: false,
            add_indicator: false,
        }
    }
}

#[derive(Clone)]
pub struct NeighborImputation {
    config: KNNImputer,
    train: Matrix,
    means: Vector,
    columns: Vec<usize>,
    indicator: Option<MissingIndicator>,
}

impl KNNImputer {
    pub fn new(n_neighbors: usize) -> Self {
        Self {
            n_neighbors,
            ..Self::default()
        }
    }
    pub fn fit(&self, x: &Matrix) -> Result<NeighborImputation> {
        self.fit_owned(x.clone())
    }
    pub fn fit_owned(&self, train: Matrix) -> Result<NeighborImputation> {
        if self.n_neighbors == 0 {
            return Err("expected a positive number of neighbors");
        }
        let stats =
            SimpleImputer::new(Strategy::Mean).fit_with_options(&train, self.add_indicator)?;
        let columns = if self.keep_empty_features {
            (0..train.ncols()).collect()
        } else {
            stats.retained
        };
        Ok(NeighborImputation {
            config: *self,
            train,
            means: stats.statistics,
            columns,
            indicator: stats.indicator,
        })
    }
}

#[derive(Default)]
struct Scratch {
    missing: Vec<(usize, usize)>,
    candidates: Vec<Vec<(usize, f64)>>,
}

impl NeighborImputation {
    pub fn retained_features(&self) -> &[usize] {
        &self.columns
    }
    pub fn indicator(&self) -> Option<&MissingIndicator> {
        self.indicator.as_ref()
    }
    pub fn indicator_features(&self) -> &[usize] {
        self.indicator().map_or(&[], MissingIndicator::features)
    }

    /// One pass over the training rows per incomplete query. Each worker
    /// retains at most 2k candidates per missing column, not a distance matrix.
    pub fn transform(&self, x: &Matrix) -> Result<Matrix> {
        validate(x)?;
        let (n, p) = x.dim();
        if p != self.train.ncols() {
            return Err("feature count mismatch");
        }
        let k = self.config.n_neighbors;
        let width = self.columns.len();
        let flags = self.indicator_features();
        let mut out = Matrix::zeros((n, width + flags.len()));
        out.axis_iter_mut(Axis(0))
            .into_par_iter()
            .enumerate()
            .try_for_each_init(Scratch::default, |scratch, (i, mut row)| {
                let query = x.row(i);
                scratch.missing.clear();
                for (j, &col) in self.columns.iter().enumerate() {
                    // Empty training columns, if retained, are always zero.
                    if self.means[col].is_nan() {
                        continue;
                    }
                    if query[col].is_nan() {
                        row[j] = self.means[col];
                        scratch.missing.push((j, col));
                    } else {
                        row[j] = query[col];
                    }
                }
                for (j, &col) in flags.iter().enumerate() {
                    row[width + j] = f64::from(query[col].is_nan());
                }
                if scratch.missing.is_empty() || query.iter().all(|v| v.is_nan()) {
                    return Ok(());
                }
                let count = scratch.missing.len();
                if scratch.candidates.len() < count {
                    scratch.candidates.resize_with(count, Vec::new);
                }
                let lists = &mut scratch.candidates[..count];
                for list in &mut *lists {
                    list.clear();
                }
                for (r, donor) in self.train.rows().into_iter().enumerate() {
                    let Some(d) = nan_distance(query, donor)? else {
                        continue;
                    };
                    for (&(_, col), list) in scratch.missing.iter().zip(&mut *lists) {
                        if !donor[col].is_nan() {
                            push_neighbor(list, (r, d), k);
                        }
                    }
                }
                for (&(j, col), list) in scratch.missing.iter().zip(lists) {
                    if list.is_empty() {
                        continue;
                    }
                    finish_neighbors(list, k);
                    let votes = weighted(list, self.config.weights);
                    let sum: f64 = votes.clone().map(|(_, w)| w).sum();
                    row[j] = votes.map(|(r, w)| self.train[[r, col]] * (w / sum)).sum();
                    if !row[j].is_finite() {
                        return Err("imputed value overflow; rescale features");
                    }
                }
                Ok(())
            })?;
        Ok(out)
    }
}
