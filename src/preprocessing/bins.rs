//! Per-feature discretization. Bin lookup uses only the interior edges:
//! the first and last bins extend indefinitely in their respective directions.
use super::{labels::indicators, quantiles};
use crate::{
    Axis, Matrix, Result, Vector, check,
    cluster::{CentroidInit, KMeans},
    csr::{CsrMatrix, Features},
    mt19937::Mt19937,
};
use ndarray::ArrayView1;
use rayon::prelude::*;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BinStrategy {
    Uniform,
    #[default]
    Quantile,
    KMeans,
}

/// The nine Hyndman–Fan sample quantile definitions in order.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum QuantileMethod {
    InvertedCdf,
    #[default]
    AveragedInvertedCdf,
    ClosestObservation,
    InterpolatedInvertedCdf,
    Hazen,
    Weibull,
    Linear,
    MedianUnbiased,
    NormalUnbiased,
}

impl QuantileMethod {
    fn at(self, values: &[f64], q: f64) -> f64 {
        let n = values.len() as f64;
        let index = match self {
            Self::InvertedCdf => (n * q).ceil() - 1.,
            Self::AveragedInvertedCdf => return quantiles::landmark(values, 0, q),
            Self::ClosestObservation => (n * q).round_ties_even() - 1.,
            Self::InterpolatedInvertedCdf => n * q - 1.,
            // Match NumPy's virtual index arithmetic. Reassociating these
            // terms can put an observed value on the other side of an edge.
            Self::Hazen => n * q + 0.5 - 1.,
            Self::Weibull => n * q + q - 1.,
            Self::Linear => (n - 1.) * q,
            Self::MedianUnbiased => n * q + (1. / 3. + q / 3.) - 1.,
            Self::NormalUnbiased => n * q + (3. / 8. + q / 4.) - 1.,
        }
        .clamp(0., n - 1.);
        let a = values[index.floor() as usize];
        let b = values[index.ceil() as usize];
        let t = index.fract();
        if !(b - a).is_finite() {
            a * (1. - t) + b * t
        } else if t < 0.5 {
            a + (b - a) * t
        } else {
            b - (b - a) * (1. - t)
        }
    }
}

/// Learn bin edges per feature. Choose ordinal or one-hot output on the
/// fitted map, without retraining. Sampling draws entire rows with replacement.
///
/// ```
/// use sklearn_rust::{array, preprocessing::KBinsDiscretizer};
/// let fit = KBinsDiscretizer::new(2).fit(&array![[0.],[1.],[5.],[8.]])?;
/// let test = array![[-1.],[3.],[12.]];
/// assert_eq!(fit.transform(&test)?, array![[0.],[1.],[1.]]);
/// assert_eq!(fit.transform_sparse(&test)?.nnz(), 3);
/// # Ok::<_, sklearn_rust::Error>(())
/// ```
#[derive(Clone, Copy, Debug)]
pub struct KBinsDiscretizer {
    pub n_bins: usize,
    pub strategy: BinStrategy,
    pub quantile_method: QuantileMethod,
    pub subsample: Option<usize>,
    pub seed: u32,
}

impl Default for KBinsDiscretizer {
    fn default() -> Self {
        Self {
            n_bins: 5,
            strategy: BinStrategy::Quantile,
            quantile_method: QuantileMethod::default(),
            subsample: Some(200_000),
            seed: 0,
        }
    }
}

pub struct BinMap {
    edges: Vec<Vec<f64>>,
    offsets: Vec<usize>,
}

pub(super) fn grid(lo: f64, hi: f64, bins: usize) -> Vec<f64> {
    let step = (hi - lo) / bins as f64;
    (0..=bins)
        .map(|i| {
            if i == bins {
                hi
            } else if step.is_finite() {
                lo + i as f64 * step
            } else {
                let t = i as f64 / bins as f64;
                lo * (1. - t) + hi * t
            }
        })
        .collect()
}

impl KBinsDiscretizer {
    pub fn new(n_bins: usize) -> Self {
        Self {
            n_bins,
            ..Self::default()
        }
    }

    pub fn fit(&self, x: &Matrix) -> Result<BinMap> {
        self.fit_with_options(x, None, None)
    }

    pub fn fit_with_sample_weight(&self, x: &Matrix, w: &Vector) -> Result<BinMap> {
        self.fit_with_options(x, Some(w), None)
    }

    /// `bins` overrides `n_bins` with one requested count per feature.
    pub fn fit_with_options(
        &self,
        x: &Matrix,
        weights: Option<&Vector>,
        bins: Option<&[usize]>,
    ) -> Result<BinMap> {
        check(x, x.ncols())?;
        if bins.is_some_and(|b| b.len() != x.ncols()) {
            return Err("expected one bin count per feature");
        }
        let ids = quantiles::sample(
            x.nrows(),
            self.subsample,
            weights,
            &mut Mt19937::new(self.seed),
        )?;
        let weights = weights.filter(|_| ids.is_none());
        if self.strategy == BinStrategy::Quantile
            && weights.is_some()
            && !matches!(
                self.quantile_method,
                QuantileMethod::InvertedCdf | QuantileMethod::AveragedInvertedCdf
            )
        {
            return Err("weighted quantiles require an inverse CDF method");
        }
        let edges = x
            .axis_iter(Axis(1))
            .into_par_iter()
            .enumerate()
            .map(|(j, col)| {
                let k = bins.map_or(self.n_bins, |b| b[j]);
                if k < 2 || k >= isize::MAX as usize / size_of::<f64>() {
                    return Err("invalid bin count");
                }
                if let Some(ids) = &ids {
                    let sample = Vector::from_iter(ids.iter().map(|&i| col[i]));
                    self.column(sample.view(), None, k)
                } else {
                    self.column(col, weights, k)
                }
            })
            .collect::<Result<Vec<_>>>()?;
        let mut offsets = Vec::with_capacity(x.ncols() + 1);
        offsets.push(0usize);
        for e in &edges {
            offsets.push(
                offsets
                    .last()
                    .unwrap()
                    .checked_add(e.len() - 1)
                    .ok_or("too many bins")?,
            );
        }
        Ok(BinMap { edges, offsets })
    }

    fn column(
        &self,
        col: ArrayView1<'_, f64>,
        weights: Option<&Vector>,
        k: usize,
    ) -> Result<Vec<f64>> {
        let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
        for (i, &v) in col.iter().enumerate() {
            if self.strategy != BinStrategy::Quantile && weights.is_some_and(|w| w[i] == 0.) {
                continue;
            }
            lo = lo.min(v);
            hi = hi.max(v);
        }
        if lo == hi {
            return Ok(vec![f64::NEG_INFINITY, f64::INFINITY]);
        }
        let mut edges = match self.strategy {
            BinStrategy::Uniform => return Ok(grid(lo, hi, k)),
            BinStrategy::Quantile => {
                if let Some(w) = weights {
                    let average = self.quantile_method == QuantileMethod::AveragedInvertedCdf;
                    quantiles::weighted_grid(col, w, k + 1, average)
                        .ok_or("zero training weight")?
                } else {
                    let ranks = grid(0., 100., k).into_iter().map(|v| v / 100.);
                    let mut values = col.to_vec();
                    values.sort_unstable_by(f64::total_cmp);
                    ranks.map(|q| self.quantile_method.at(&values, q)).collect()
                }
            }
            BinStrategy::KMeans => {
                if k > col.len() {
                    return Err("k-means needs at least one sample per bin");
                }
                // Center before Lloyd's updates so the weighted sums do not
                // lose small distances when the feature has a large offset.
                let mean = col.mean().unwrap();
                let x = (&col - mean).insert_axis(Axis(1));
                let mut edges = grid(lo, hi, k);
                let init =
                    Matrix::from_shape_fn((k, 1), |(i, _)| edges[i].midpoint(edges[i + 1]) - mean);
                let fit = KMeans::new(k).fit_with_options(
                    &x,
                    weights,
                    &CentroidInit::Centers(init),
                    Some(1),
                    1e-4,
                )?;
                let mut centers = fit.centers.column(0).to_vec();
                centers.sort_unstable_by(f64::total_cmp);
                for (i, c) in centers.windows(2).enumerate() {
                    edges[i + 1] = mean + c[0].midpoint(c[1]);
                }
                edges
            }
        };
        // Compare consecutive original edges. Always keep the last one:
        // a repeated maximum makes a valid last bin for the maximum itself.
        let last = edges.pop().unwrap();
        let mut prev = f64::NEG_INFINITY;
        edges.retain(|&v| {
            let keep = v - prev > 1e-8;
            prev = v;
            keep
        });
        edges.push(last);
        Ok(edges)
    }
}

impl BinMap {
    pub fn bin_edges(&self) -> &[Vec<f64>] {
        &self.edges
    }
    pub fn n_bins(&self) -> impl Iterator<Item = usize> + '_ {
        self.edges.iter().map(|e| e.len() - 1)
    }
    pub fn n_features_out(&self) -> usize {
        *self.offsets.last().unwrap()
    }

    fn code(&self, j: usize, v: f64) -> usize {
        let e = &self.edges[j];
        e[1..e.len() - 1].partition_point(|&b| b <= v)
    }

    /// Zero-based ordinal codes. Exact ties at interior edges go right.
    pub fn transform(&self, x: &Matrix) -> Result<Matrix> {
        check(x, self.edges.len())?;
        Ok(Matrix::from_shape_fn(x.dim(), |(i, j)| {
            self.code(j, x[[i, j]]) as f64
        }))
    }

    /// One nonzero per input field, independent of the number of bins.
    pub fn transform_sparse(&self, x: &Matrix) -> Result<CsrMatrix> {
        check(x, self.edges.len())?;
        indicators(x.nrows(), self.n_features_out(), 1., |i, indices| {
            indices.extend(
                x.row(i)
                    .iter()
                    .enumerate()
                    .map(|(j, &v)| self.offsets[j] + self.code(j, v)),
            );
            Ok(())
        })
    }

    pub fn transform_one_hot(&self, x: &Matrix) -> Result<Matrix> {
        check(x, self.edges.len())?;
        let width = self.n_features_out();
        if width > isize::MAX as usize / size_of::<f64>() / x.nrows() {
            return Err("one-hot matrix too large");
        }
        let mut out = Matrix::zeros((x.nrows(), width));
        for ((i, j), &v) in x.indexed_iter() {
            out[[i, self.offsets[j] + self.code(j, v)]] = 1.;
        }
        Ok(out)
    }

    fn center(&self, j: usize, bin: usize) -> f64 {
        let e = &self.edges[j];
        e[bin].midpoint(e[bin + 1])
    }

    /// Return interval midpoints. A constant column has one unbounded
    /// interval and hence no finite midpoint (NaN).
    pub fn inverse_transform(&self, codes: &Matrix) -> Result<Matrix> {
        check(codes, self.edges.len())?;
        let mut out = codes.clone();
        for ((_, j), v) in out.indexed_iter_mut() {
            if v.fract() != 0. || *v < 0. || *v as usize >= self.edges[j].len() - 1 {
                return Err("invalid ordinal bin");
            }
            *v = self.center(j, *v as usize);
        }
        Ok(out)
    }

    pub fn inverse_one_hot<'a>(&self, z: impl Into<Features<'a>>) -> Result<Matrix> {
        let z = z.into();
        let (n, p) = z.shape();
        if n == 0 || p != self.n_features_out() {
            return Err("one-hot feature count mismatch");
        }
        let mut out = Matrix::zeros((n, self.edges.len()));
        for (i, mut row) in out.rows_mut().into_iter().enumerate() {
            let mut j = 0;
            let mut valid = true;
            z.visit(i, |index, v| {
                if v == 0. {
                    return;
                }
                if v != 1.
                    || j >= row.len()
                    || !(self.offsets[j]..self.offsets[j + 1]).contains(&index)
                {
                    valid = false;
                    return;
                }
                row[j] = self.center(j, index - self.offsets[j]);
                j += 1;
            });
            if !valid || j != row.len() {
                return Err("expected one active bin per feature");
            }
        }
        Ok(out)
    }
}
