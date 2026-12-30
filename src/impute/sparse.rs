//! An absent CSR coordinate is an observed zero. A stored NaN or
//! an explicitly selected nonzero marker reduces the count.
use super::{Imputation, Marker, Mean, MissingIndicator, SimpleImputer, Strategy, most_frequent};
use crate::{Result, csr::CsrMatrix};

fn columns<T: Clone>(width: usize, initial: T) -> Result<Vec<T>> {
    let mut columns = Vec::new();
    columns
        .try_reserve_exact(width)
        .map_err(|_| "too many columns for SimpleImputer")?;
    columns.resize(width, initial);
    Ok(columns)
}

/// Middle of `count` observations, including the zeros left out of `nonzero`.
pub(crate) fn median(nonzero: &mut [f64], count: usize) -> f64 {
    let zeros = count - nonzero.len();
    if zeros > count / 2 {
        return 0.;
    }
    let negative = nonzero.iter().filter(|&&v| v < 0.).count();
    // Locate each middle rank in the virtual sequence [negative, zeros, positive].
    let mut at = |i| {
        let index = if i < negative {
            i
        } else if i < negative + zeros {
            return 0.;
        } else {
            i - zeros
        };
        *nonzero.select_nth_unstable_by(index, f64::total_cmp).1
    };
    let upper = at(count / 2);
    if count.is_multiple_of(2) {
        upper.midpoint(at(count / 2 - 1))
    } else {
        upper
    }
}

impl SimpleImputer {
    /// Learn the dense-compatible schema from CSR, counting implicit zeros
    /// in all statistics without materializing them.
    pub fn fit_sparse<const MISSING: bool>(&self, x: &CsrMatrix<MISSING>) -> Result<Imputation> {
        self.fit_sparse_with_options(x, false)
    }

    /// Optionally append training-gap flags after the retained value columns.
    /// Means and constants need O(width) workspace. Medians and modes also
    /// store the observed nonzero values.
    pub fn fit_sparse_with_options<const MISSING: bool>(
        &self,
        x: &CsrMatrix<MISSING>,
        add_indicator: bool,
    ) -> Result<Imputation> {
        self.fit_sparse_with_marker(x, f64::NAN, add_indicator)
    }

    /// As [`Self::fit_with_marker`], counting implicit zeros as observations.
    /// A sparse input requires a nonzero finite marker or NaN.
    pub fn fit_sparse_with_marker<const MISSING: bool>(
        &self,
        x: &CsrMatrix<MISSING>,
        marker: f64,
        add_indicator: bool,
    ) -> Result<Imputation> {
        let marker = Marker::new(marker)?;
        marker.check_sparse(x)?;
        let (rows, width) = x.shape();
        match self.strategy {
            Strategy::Mean => {
                let mut means = columns(width, Mean::EMPTY)?;
                for (j, value) in x.entries() {
                    means[j].observe(marker.reading(value));
                }
                self.fit_columns(x.shape(), marker, add_indicator, |j| {
                    means[j].statistic(rows)
                })
            }
            Strategy::Constant(fill) => {
                let mut counts = columns(width, rows)?;
                for (j, value) in x.entries() {
                    if marker.missing(value) {
                        counts[j] -= 1;
                    }
                }
                self.fit_columns(x.shape(), marker, add_indicator, |j| {
                    (counts[j], (counts[j] > 0).then_some(fill))
                })
            }
            Strategy::Median | Strategy::MostFrequent => {
                let mut counts = columns(width, rows)?;
                let mut values = columns(width, Vec::new())?;
                for (j, value) in x.entries() {
                    if marker.missing(value) {
                        counts[j] -= 1;
                    } else if value != 0. {
                        values[j].push(value);
                    }
                }
                self.fit_columns(x.shape(), marker, add_indicator, |j| {
                    let n = counts[j];
                    let statistic = (n > 0).then(|| {
                        if matches!(self.strategy, Strategy::MostFrequent) {
                            most_frequent(&mut values[j], n)
                        } else {
                            median(&mut values[j], n)
                        }
                    });
                    (n, statistic)
                })
            }
        }
    }
}

impl MissingIndicator {
    /// Select only training-gap columns and reject new gaps at transform time.
    pub fn fit_sparse<const MISSING: bool>(x: &CsrMatrix<MISSING>) -> Result<Self> {
        Self::fit_sparse_with_options(x, false, true)
    }

    /// For a missing-only schema, memory depends on stored gaps, not input width.
    pub fn fit_sparse_with_options<const MISSING: bool>(
        x: &CsrMatrix<MISSING>,
        all_features: bool,
        error_on_new: bool,
    ) -> Result<Self> {
        Self::fit_sparse_with_marker(x, f64::NAN, all_features, error_on_new)
    }

    /// Like [`Self::fit_with_marker`], with implicit zeros treated as observed.
    /// A sparse marker must be NaN or a nonzero finite value.
    pub fn fit_sparse_with_marker<const MISSING: bool>(
        x: &CsrMatrix<MISSING>,
        marker: f64,
        all_features: bool,
        error_on_new: bool,
    ) -> Result<Self> {
        let width = x.shape().1;
        let mut model = Self::new(width, marker, error_on_new)?;
        model.marker.check_sparse(x)?;
        let mut columns = Vec::new();
        if all_features {
            columns
                .try_reserve_exact(width)
                .map_err(|_| "too many indicator columns")?;
            columns.extend(0..width);
        } else {
            columns.extend(
                x.entries()
                    .filter_map(|(j, v)| model.marker.missing(v).then_some(j)),
            );
            columns.sort_unstable();
            columns.dedup();
            columns.shrink_to_fit();
        }
        model.columns = columns;
        Ok(model)
    }

    /// CSR row offsets, column indices and unit values. This also represents
    /// the zero-width output when no training values were missing.
    pub fn sparse_parts<const MISSING: bool>(&self, x: &CsrMatrix<MISSING>) -> Result<SparseParts> {
        self.marker.check_sparse(x)?;
        project(x, self.width, None, Some(self))
    }

    /// Transform into finite CSR. For a zero-width result use [`Self::sparse_parts`].
    pub fn transform_sparse<const MISSING: bool>(
        &self,
        x: &CsrMatrix<MISSING>,
    ) -> Result<CsrMatrix> {
        let (offsets, indices, values) = self.sparse_parts(x)?;
        CsrMatrix::new((x.shape().0, self.columns.len()), offsets, indices, values)
    }
}

impl Marker {
    fn check_sparse<const MISSING: bool>(self, x: &CsrMatrix<MISSING>) -> Result<()> {
        if self.0 == Some(0.) {
            return Err("sparse input cannot use zero as the missing marker");
        }
        if MISSING && self.0.is_some() && x.entries().any(|(_, v)| v.is_nan()) {
            return Err("expected finite observations with a finite missing marker");
        }
        Ok(())
    }
}

impl Imputation {
    /// CSR row offsets, column indices and values, including explicitly
    /// stored zeros. An empty selection has one zero offset per row plus one.
    pub fn sparse_parts<const MISSING: bool>(&self, x: &CsrMatrix<MISSING>) -> Result<SparseParts> {
        self.marker.check_sparse(x)?;
        project(x, self.statistics.len(), Some(self), self.indicator())
    }

    /// Replace stored NaNs and append fitted flags. For a zero-width
    /// result use [`Self::sparse_parts`].
    pub fn transform_sparse<const MISSING: bool>(
        &self,
        x: &CsrMatrix<MISSING>,
    ) -> Result<CsrMatrix> {
        let width = self.retained.len() + self.indicator_features().len();
        let (offsets, indices, values) = self.sparse_parts(x)?;
        CsrMatrix::new((x.shape().0, width), offsets, indices, values)
    }
}

type SparseParts = (Vec<usize>, Vec<usize>, Vec<f64>);

fn project<const MISSING: bool>(
    x: &CsrMatrix<MISSING>,
    width: usize,
    fill: Option<&Imputation>,
    flags: Option<&MissingIndicator>,
) -> Result<SparseParts> {
    if x.shape().1 != width {
        return Err("feature count mismatch");
    }
    let retained = fill.map_or(&[][..], Imputation::retained_features);
    let remap = fill.filter(|_| retained.len() != width).map(|_| {
        let mut columns = vec![usize::MAX; width];
        for (to, &from) in retained.iter().enumerate() {
            columns[from] = to;
        }
        columns
    });
    let mut offsets = Vec::with_capacity(x.shape().0 + 1);
    let capacity = if retained.len() == width { x.nnz() } else { 0 };
    let mut indices = Vec::with_capacity(capacity);
    let mut values = Vec::with_capacity(capacity);
    offsets.push(0);
    for row in 0..x.shape().0 {
        if let Some(model) = fill {
            for (j, v) in x.row(row) {
                let index = remap.as_ref().map_or(j, |map| map[j]);
                if index != usize::MAX {
                    indices.push(index);
                    values.push(if model.marker.missing(v) {
                        model.statistics[j]
                    } else {
                        v
                    });
                }
            }
        }
        // Read the original gaps again, even in columns whose values
        // were dropped. Both blocks are sorted without a per-row sort.
        if let Some(flags) = flags
            && (flags.error_on_new || !flags.columns.is_empty())
        {
            for (j, v) in x.row(row) {
                if flags.marker.missing(v) {
                    if flags.columns.len() == width {
                        indices.push(retained.len() + j);
                        values.push(1.);
                    } else if let Ok(index) = flags.columns.binary_search(&j) {
                        indices.push(retained.len() + index);
                        values.push(1.);
                    } else if flags.error_on_new {
                        return Err("unexpected columns or new missing values");
                    }
                }
            }
        }
        offsets.push(indices.len());
    }
    Ok((offsets, indices, values))
}
