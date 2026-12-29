use super::{DistanceMetric, distance::precomputed};
use crate::{
    Array1, Axis, Matrix, Result, Vector,
    binary_units::{common_unit, integer},
    csr::{CsrMatrix, Features},
    metrics::pairwise::{
        cosine_distance, euclidean_distance, minkowski_distance, squared_distance, sum,
    },
    reduction::roundoff,
    sample_weight::{self, Rules},
};
use num_bigint::BigInt;
use rayon::prelude::*;
use std::collections::HashMap;

/// Exact, inclusive-radius DBSCAN. The query itself counts toward
/// `min_samples`. Auxiliary storage is linear in the row count plus, for
/// CSR, the number of distinct stored columns. Distance work can be quadratic.
#[derive(Clone, Copy, Debug)]
pub struct DBSCAN {
    pub eps: f64,
    pub min_samples: usize,
}

pub struct DensityClusters {
    /// Contiguous zero-based cluster IDs, or -1 for noise.
    pub labels: Array1<isize>,
    pub core_sample_indices: Vec<usize>,
    pub components: Matrix,
    pub n_clusters: usize,
}

/// A partition without a copy of the core rows. Use the indices to select
/// components from the original representation, even when no row is core.
pub struct DensityPartition {
    /// Contiguous zero-based cluster IDs, or -1 for noise.
    pub labels: Array1<isize>,
    pub core_sample_indices: Vec<usize>,
    pub n_clusters: usize,
}

impl DensityPartition {
    fn with_components(self, x: &Matrix) -> DensityClusters {
        DensityClusters {
            components: x.select(Axis(0), &self.core_sample_indices),
            labels: self.labels,
            core_sample_indices: self.core_sample_indices,
            n_clusters: self.n_clusters,
        }
    }
}

impl DBSCAN {
    pub fn new(eps: f64) -> Self {
        Self {
            eps,
            min_samples: 5,
        }
    }
    pub fn with_min_samples(mut self, n: usize) -> Self {
        self.min_samples = n;
        self
    }
    pub fn fit(&self, x: &Matrix) -> Result<DensityClusters> {
        Ok(self.partition(x, None)?.with_components(x))
    }
    pub fn fit_predict<'a>(&self, x: impl Into<Features<'a>>) -> Result<Array1<isize>> {
        Ok(self.partition(x, None)?.labels)
    }

    /// Count neighborhood mass instead of rows. Negative weights may inhibit
    /// nearby points from becoming core samples.
    pub fn fit_with_sample_weight(&self, x: &Matrix, weights: &Vector) -> Result<DensityClusters> {
        Ok(self.partition(x, Some(weights))?.with_components(x))
    }

    /// Cluster dense or CSR rows without materializing a neighborhood graph
    /// or a matrix of core samples. Signed weights count inside the radius.
    pub fn partition<'a>(
        &self,
        x: impl Into<Features<'a>>,
        weights: Option<&Vector>,
    ) -> Result<DensityPartition> {
        self.partition_with_metric(x, DistanceMetric::Euclidean, weights)
    }

    /// Choose a distance for the inclusive `eps` cutoff. For squared
    /// Euclidean distances specify `eps` in squared units. Minkowski `p`
    /// must be finite and at least one. Under cosine distance a zero row
    /// is one unit from any other row. Precomputed distances must form
    /// a dense symmetric nonnegative matrix with a zero diagonal.
    ///
    /// ```
    /// use sklearn_rust::{array, cluster::{DBSCAN, DistanceMetric}};
    /// let x = array![[0., 0.], [3., 4.], [9., 9.]];
    /// let rule = DBSCAN::new(5.).with_min_samples(2);
    /// assert_eq!(rule.fit_predict(&x)?, array![0, 0, -1]);
    /// let fit = rule.partition_with_metric(&x, DistanceMetric::Manhattan, None)?;
    /// assert_eq!(fit.labels, array![-1, -1, -1]);
    /// # Ok::<_, &'static str>(())
    /// ```
    pub fn partition_with_metric<'a>(
        &self,
        x: impl Into<Features<'a>>,
        metric: DistanceMetric,
        weights: Option<&Vector>,
    ) -> Result<DensityPartition> {
        let x = x.into();
        let (n, width) = x.shape();
        sample_weight::check(weights, n, Rules::SIGNED)?;
        x.validate(|_| true)?;
        if !self.eps.is_finite() || self.eps <= 0. || self.min_samples == 0 {
            return Err("eps and min_samples must be positive");
        }
        // Cosine and precomputed distances have no coordinate bound.
        // In particular two very different magnitudes can be parallel.
        let eps = self.eps;
        let radius = match metric {
            DistanceMetric::Precomputed => {
                let d = precomputed(x)?;
                return self.expand(n, weights, |_| 0..n, |i, j| d[[i.min(j), i.max(j)]] <= eps);
            }
            DistanceMetric::Cosine => {
                let d = cosine_distance(x);
                return self.expand(n, weights, |_| 0..n, |i, j| d(i, j) <= eps);
            }
            DistanceMetric::Minkowski(p) if !p.is_finite() || p < 1. => {
                return Err("Minkowski p must be finite and at least one");
            }
            // Round the projection outwards; check the original cutoff below.
            DistanceMetric::SquaredEuclidean => eps.sqrt().next_up(),
            _ => eps,
        };
        // Project onto the widest coordinate. Any true neighbor lies within
        // this one-dimensional window, even for duplicate or boundary points.
        let projected;
        let (key, groups) = match x {
            Features::Dense(rows) => {
                let (axis, groups) = dense_projection(rows, radius);
                (rows.column(axis), groups)
            }
            Features::Sparse(rows) => {
                let (axis, groups) = sparse_projection(rows, radius);
                projected = Vector::from_shape_fn(n, |i| rows.value(i, axis));
                (projected.view(), groups)
            }
        };
        // Signed zeros tie with implicit zeros. All coordinates are finite.
        let mut order: Vec<_> = (0..n).collect();
        let compare = |&a: &usize, &b: &usize| key[a].partial_cmp(&key[b]).unwrap().then(a.cmp(&b));
        let buckets = if let Some(group) = groups {
            order.sort_unstable_by(|a, b| group[*a].cmp(&group[*b]).then_with(|| compare(a, b)));
            let mut buckets = vec![order.as_slice(); n];
            for bucket in order.chunk_by(|&a, &b| group[a] == group[b]) {
                for &i in bucket {
                    buckets[i] = bucket;
                }
            }
            Some(buckets)
        } else {
            order.sort_unstable_by(compare);
            None
        };
        let candidates = |i: usize| {
            let order = buckets.as_ref().map_or(order.as_slice(), |b| b[i]);
            let lo = order.partition_point(|&j| key[j] - key[i] < -radius);
            let hi = order.partition_point(|&j| key[j] - key[i] <= radius);
            order[lo..hi].iter().copied()
        };
        let within = |i, j| {
            if i == j || (width == 1 && metric != DistanceMetric::SquaredEuclidean) {
                return true;
            }
            match metric {
                DistanceMetric::Euclidean | DistanceMetric::Minkowski(2.) => {
                    euclidean_distance(x, i, x, j) <= eps
                }
                DistanceMetric::Manhattan | DistanceMetric::Minkowski(1.) => {
                    minkowski_distance(x, i, x, j, 1.) <= eps
                }
                DistanceMetric::Minkowski(p) => {
                    // Scale first: eps^p can overflow or round to zero.
                    sum(x, i, x, j, |a, b| ((a - b).abs() / eps).powf(p)) <= 1.
                }
                DistanceMetric::SquaredEuclidean if eps.is_subnormal() => {
                    euclidean_distance(x, i, x, j) <= eps.sqrt()
                }
                DistanceMetric::SquaredEuclidean => squared_distance(x, i, x, j) <= eps,
                DistanceMetric::Cosine | DistanceMetric::Precomputed => unreachable!(),
            }
        };
        self.expand(n, weights, candidates, within)
    }

    // All metrics share the signed core decision and the same border tie rule.
    fn expand<I: Iterator<Item = usize> + Clone>(
        &self,
        n: usize,
        weights: Option<&Vector>,
        candidates: impl Fn(usize) -> I + Sync,
        within: impl Fn(usize, usize) -> bool + Sync,
    ) -> Result<DensityPartition> {
        let core: Vec<bool> = (0..n)
            .into_par_iter()
            .map(|i| {
                let mut neighbors = candidates(i).filter(|&j| within(i, j));
                if let Some(w) = weights {
                    core_mass(neighbors.map(|j| w[j]), self.min_samples)
                } else {
                    Ok(neighbors.nth(self.min_samples - 1).is_some())
                }
            })
            .collect::<Result<_>>()?;
        let core_sample_indices: Vec<_> = (0..n).filter(|&i| core[i]).collect();
        let mut labels = Array1::from_elem(n, -1_isize);
        let mut stack = Vec::new();
        let mut n_clusters = 0;
        let mut remaining = n;
        // Assign on discovery so each core row enters the stack at most once.
        // A shared border belongs to the first component in training-row order.
        for &root in &core_sample_indices {
            if labels[root] >= 0 {
                continue;
            }
            let label = n_clusters as isize;
            n_clusters += 1;
            labels[root] = label;
            remaining -= 1;
            stack.push(root);
            while let Some(i) = stack.pop() {
                if remaining == 0 {
                    break;
                }
                for j in candidates(i) {
                    if labels[j] != -1 || !within(i, j) {
                        continue;
                    }
                    labels[j] = label;
                    remaining -= 1;
                    if core[j] {
                        stack.push(j);
                    }
                }
            }
        }
        Ok(DensityPartition {
            labels,
            core_sample_indices,
            n_clusters,
        })
    }
}

/// Compare signed mass with an integer threshold. Track the error of each
/// addition so the common case (including exact integer sums) needs only
/// one scan. An ambiguous comparison must not round a small deficit away.
fn core_mass(weights: impl Iterator<Item = f64> + Clone, minimum: usize) -> Result<bool> {
    let (mut sum, mut error) = (0., 0.);
    for w in weights.clone() {
        let next = sum + w;
        if !next.is_finite() {
            sum = next;
            break;
        }
        let loss = roundoff(sum, w, next);
        if loss != 0. {
            error = (error + loss.abs()).next_up();
        }
        sum = next;
    }
    let cut = minimum as f64;
    if sum.is_finite() && minimum as u64 <= 1 << 53 {
        if error == 0. {
            return Ok(sum >= cut);
        }
        if sum - error > cut && sum + error < f64::MAX {
            return Ok(true);
        }
        if sum + error < cut && sum - error > -f64::MAX {
            return Ok(false);
        }
    }
    // Replay in binary units only when cancellation or overflow could
    // change the decision. Row weights have already been validated.
    let unit = common_unit(weights.clone()).unwrap().min(0);
    let exact: BigInt = weights.map(|w| integer(w, unit)).sum();
    if exact.magnitude() > integer(f64::MAX, unit).magnitude() {
        return Err("neighborhood weight overflow");
    }
    Ok(exact >= BigInt::from(minimum) << (-unit) as usize)
}

struct Column {
    nonzero: usize,
    lo: f64,
    hi: f64,
    inner: f64,
    outer: f64,
}

impl Default for Column {
    fn default() -> Self {
        Self {
            nonzero: 0,
            lo: f64::INFINITY,
            hi: f64::NEG_INFINITY,
            inner: 0.,
            outer: f64::INFINITY,
        }
    }
}

impl Column {
    fn observe_nonzero(&mut self, value: f64, eps: f64) {
        self.nonzero += 1;
        self.lo = self.lo.min(value);
        self.hi = self.hi.max(value);
        if value.abs() <= eps {
            self.inner = self.inner.max(value.abs());
        } else {
            self.outer = self.outer.min(value.abs());
        }
    }

    fn spread(&self, n: usize) -> f64 {
        if self.nonzero < n {
            self.hi.max(0.) - self.lo.min(0.)
        } else {
            self.hi - self.lo
        }
    }

    // For |a| <= eps < |b|, |b-a| >= |b|-|a| >= outer-inner.
    // A strict gap forbids an edge; equality must keep the two sides together.
    fn separates(&self, n: usize, eps: f64) -> bool {
        let both_sides = self.outer.is_finite() && (self.nonzero < n || self.inner > 0.);
        both_sides && self.outer - self.inner > eps
    }
}

fn dense_projection(rows: &Matrix, eps: f64) -> (usize, Option<Vec<usize>>) {
    let (n, p) = rows.dim();
    let mut groups = None;
    let mut widest = (0, 0.);
    for (j, col) in rows.columns().into_iter().enumerate() {
        let mut range = Column::default();
        for &value in col {
            if value != 0. {
                range.observe_nonzero(value, eps);
            }
        }
        let spread = range.spread(n);
        if spread >= widest.1 {
            widest = (j, spread);
        }
        if range.separates(n, eps) {
            // Neighbors must share the first separated column where their
            // magnitude exceeds eps, or both have none. Keep only that ID.
            let ids = groups.get_or_insert_with(|| vec![p; n]);
            for (id, &value) in ids.iter_mut().zip(col) {
                if *id == p && value.abs() > eps {
                    *id = j;
                }
            }
        }
    }
    (widest.0, groups)
}

fn sparse_projection(rows: &CsrMatrix, eps: f64) -> (usize, Option<Vec<usize>>) {
    let (n, p) = rows.shape();
    let mut ranges = HashMap::<_, Column>::new();
    for (j, v) in rows.entries() {
        if v != 0. {
            ranges.entry(j).or_default().observe_nonzero(v, eps);
        }
    }
    // Resolve equal spreads like the dense scan, independent of hash order.
    let axis = ranges
        .iter()
        .map(|(&j, range)| (j, range.spread(n)))
        .max_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)))
        .map_or(p - 1, |(j, _)| j);

    ranges.retain(|_, range| range.separates(n, eps));
    let groups = (!ranges.is_empty()).then(|| {
        (0..n)
            .map(|i| {
                rows.row(i)
                    .find(|(j, v)| v.abs() > eps && ranges.contains_key(j))
                    .map_or(p, |(j, _)| j)
            })
            .collect()
    });
    (axis, groups)
}
