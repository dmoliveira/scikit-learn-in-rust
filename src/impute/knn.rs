use super::{Marker, MissingIndicator, SimpleImputer, Strategy};
use crate::{
    Axis, Matrix, Result, Vector,
    metrics::pairwise::observed_distance,
    neighbors::{Weights, finish_neighbors, neighbor_mean, push_neighbor},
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
    marker: Marker,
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
        self.fit_owned_with_marker(train, f64::NAN)
    }

    /// Ignore the marker when choosing donors, computing distances and
    /// averaging a column for a query with no overlap. A finite marker
    /// requires finite training and query rows.
    ///
    /// ```
    /// use sklearn_rust::{array, impute::KNNImputer};
    /// let x = array![[1., -9.], [2., 3.], [3., 7.]];
    /// let fit = KNNImputer::new(1).fit_with_marker(&x, -9.)?;
    /// let q = array![[3., -9.], [-9., -9.]];
    /// assert_eq!(fit.transform(&q)?, array![[3., 7.], [2., 5.]]);
    /// # Ok::<_, sklearn_rust::Error>(())
    /// ```
    pub fn fit_with_marker(&self, x: &Matrix, marker: f64) -> Result<NeighborImputation> {
        self.fit_owned_with_marker(x.clone(), marker)
    }

    /// Take ownership of the donor rows without copying them.
    pub fn fit_owned_with_marker(&self, train: Matrix, marker: f64) -> Result<NeighborImputation> {
        if self.n_neighbors == 0 {
            return Err("expected a positive number of neighbors");
        }
        let stats = SimpleImputer::new(Strategy::Mean).fit_with_marker(
            &train,
            marker,
            self.add_indicator,
        )?;
        let columns = if self.keep_empty_features {
            (0..train.ncols()).collect()
        } else {
            stats.retained
        };
        Ok(NeighborImputation {
            config: *self,
            marker: stats.marker,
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
    /// The fitted finite marker, or NaN for the default convention.
    pub fn missing_value(&self) -> f64 {
        self.marker.value()
    }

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
        let marker = self.marker;
        marker.check_dense(x, self.train.ncols())?;
        let n = x.nrows();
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
                    if marker.missing(query[col]) {
                        row[j] = self.means[col];
                        scratch.missing.push((j, col));
                    } else {
                        row[j] = query[col];
                    }
                }
                for (j, &col) in flags.iter().enumerate() {
                    row[width + j] = f64::from(marker.missing(query[col]));
                }
                if scratch.missing.is_empty() || query.iter().all(|&v| marker.missing(v)) {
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
                    let Some(d) = observed_distance(query, donor, |v| marker.missing(v))? else {
                        continue;
                    };
                    for (&(_, col), list) in scratch.missing.iter().zip(&mut *lists) {
                        if !marker.missing(donor[col]) {
                            push_neighbor(list, (r, d), k);
                        }
                    }
                }
                for (&(j, col), list) in scratch.missing.iter().zip(lists) {
                    if list.is_empty() {
                        continue;
                    }
                    finish_neighbors(list, k);
                    row[j] = neighbor_mean(list, self.config.weights, |r| self.train[[r, col]])?;
                }
                Ok(())
            })?;
        Ok(out)
    }
}
