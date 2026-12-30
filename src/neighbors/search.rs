use super::{DistanceMetric, Graph};
use crate::{Matrix, Result, check_shape, distance2, euclidean};
use ndarray::ArrayView1;
use rayon::prelude::*;

mod bytes;
mod sparse;
pub(super) use sparse::ResponseIndex;
pub use sparse::SparseIndex;

type Edge = (usize, f64);
const AUTO_TREE_THRESHOLD: usize = 64;
const LANES: usize = 8;

// Old indexes omitted the setting and used the same cutoff at build and query time.
fn default_leaf_size() -> usize {
    32
}

#[cfg(feature = "serde")]
fn is_default_leaf_size(size: &usize) -> bool {
    *size == default_leaf_size()
}

/// Dense exact search. Compressed operands always use a scan.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum SearchAlgorithm {
    /// Partition large, narrow inputs with a compatible distance.
    #[default]
    Auto,
    /// Consider every training row, even in low dimensions.
    Brute,
    /// Median splits with an axis bound for Euclidean or Manhattan distances.
    KdTree,
}

impl SearchAlgorithm {
    #[cfg(feature = "serde")]
    fn is_auto(&self) -> bool {
        *self == Self::Auto
    }
}

fn check_points(x: &Matrix, width: usize) -> Result<()> {
    check_shape(x, width)?;
    if !crate::finite_matrix(x.view()) {
        return Err("X must be finite; found NaN or infinity");
    }
    Ok(())
}

/// Exact queries, Euclidean by default. A median-split KD-tree prunes low-dimensional
/// data; small or wide matrices use a scan with the same tie breaking.
#[derive(Clone, Copy, Debug)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(deny_unknown_fields)
)]
pub struct NearestNeighbors {
    pub n_neighbors: usize,
    pub radius: f64,
}

impl Default for NearestNeighbors {
    fn default() -> Self {
        Self {
            n_neighbors: 5,
            radius: 1.,
        }
    }
}

impl NearestNeighbors {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn with_n_neighbors(mut self, k: usize) -> Self {
        self.n_neighbors = k;
        self
    }
    pub fn with_radius(mut self, r: f64) -> Self {
        self.radius = r;
        self
    }
    pub fn fit(&self, x: &Matrix) -> Result<Index> {
        self.fit_owned(x.clone())
    }
    pub fn fit_owned(&self, train: Matrix) -> Result<Index> {
        self.fit_owned_with_metric(train, DistanceMetric::Euclidean)
    }
    /// Choose Euclidean, squared Euclidean or Manhattan for k and radius queries.
    /// Equivalent Minkowski powers (2 and 1 respectively) are canonicalized.
    pub fn fit_with_metric(&self, x: &Matrix, metric: DistanceMetric) -> Result<Index> {
        self.fit_owned_with_metric(x.clone(), metric)
    }
    /// Take ownership of the training rows. See [`Self::fit_with_metric`].
    pub fn fit_owned_with_metric(&self, train: Matrix, metric: DistanceMetric) -> Result<Index> {
        self.fit_owned_with_algorithm(train, metric, SearchAlgorithm::Auto)
    }
    /// Select the dense search strategy. Squared distances require a scan:
    /// selection and radius checks use the direct sum, before any square root.
    pub fn fit_owned_with_algorithm(
        &self,
        train: Matrix,
        metric: DistanceMetric,
        algorithm: SearchAlgorithm,
    ) -> Result<Index> {
        self.fit_owned_with_leaf_size(train, metric, algorithm, default_leaf_size())
    }

    /// Stop median splits when a KD-tree leaf has at most `leaf_size` rows.
    /// Smaller leaves allow more pruning; larger leaves scan more rows at once.
    /// The limit must be positive. It does not affect scans, the choice of
    /// algorithm in `Auto`, or how distance ties are ordered. Other fitting
    /// methods keep the original limit of 32.
    ///
    /// ```
    /// use sklearn_rust::{array, neighbors::{DistanceMetric, NearestNeighbors, SearchAlgorithm}};
    /// let x = array![[2.], [0.], [1.], [1.]];
    /// let index = NearestNeighbors::new().fit_owned_with_leaf_size(
    ///     x, DistanceMetric::Manhattan, SearchAlgorithm::KdTree, 1,
    /// )?;
    /// assert_eq!(index.leaf_size(), 1);
    /// assert_eq!(index.kneighbors(Some(&array![[1.]]), Some(2))?[0], [(2, 0.), (3, 0.)]);
    /// # Ok::<(), sklearn_rust::Error>(())
    /// ```
    pub fn fit_owned_with_leaf_size(
        &self,
        train: Matrix,
        metric: DistanceMetric,
        algorithm: SearchAlgorithm,
        leaf_size: usize,
    ) -> Result<Index> {
        let metric = Metric::resolve(metric)?;
        check_points(&train, train.ncols())?;
        Index::build(train, *self, false, metric, algorithm, leaf_size)
    }

    fn validate(&self) -> Result<()> {
        if self.n_neighbors == 0 || self.radius < 0. || !self.radius.is_finite() {
            return Err("require positive k and finite nonnegative radius");
        }
        Ok(())
    }

    fn count(&self, k: Option<usize>, available: usize) -> Result<usize> {
        let k = k.unwrap_or(self.n_neighbors);
        if k == 0 || k > available {
            return Err("n_neighbors must be positive and cannot exceed available neighbors");
        }
        Ok(k)
    }

    fn cutoff(&self, radius: Option<f64>) -> Result<f64> {
        let r = radius.unwrap_or(self.radius);
        if r < 0. || !r.is_finite() {
            return Err("radius must be finite and nonnegative");
        }
        Ok(r)
    }
}

// Persist only supported, canonical distances. An absent field means
// Euclidean in v1; keep writing that exact record for existing fits.
#[derive(Clone, Copy, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Metric {
    #[default]
    Euclidean,
    Manhattan,
    SquaredEuclidean,
}

impl Metric {
    fn resolve(metric: DistanceMetric) -> Result<Self> {
        match metric {
            DistanceMetric::Euclidean | DistanceMetric::Minkowski(2.) => Ok(Self::Euclidean),
            DistanceMetric::SquaredEuclidean => Ok(Self::SquaredEuclidean),
            DistanceMetric::Manhattan | DistanceMetric::Minkowski(1.) => Ok(Self::Manhattan),
            _ => Err("expected euclidean, sqeuclidean, manhattan or minkowski with p=1 or p=2"),
        }
    }
    fn distance(self) -> DistanceMetric {
        match self {
            Self::Euclidean => DistanceMetric::Euclidean,
            Self::SquaredEuclidean => DistanceMetric::SquaredEuclidean,
            Self::Manhattan => DistanceMetric::Manhattan,
        }
    }
    pub(super) fn is_euclidean(&self) -> bool {
        *self == Self::Euclidean
    }
}

#[derive(Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct Index {
    pub(crate) train: Matrix,
    #[cfg_attr(feature = "serde", serde(skip))]
    order: Vec<usize>,
    defaults: NearestNeighbors,
    by_radius: bool,
    #[cfg_attr(feature = "serde", serde(skip_serializing_if = "Metric::is_euclidean"))]
    metric: Metric,
    #[cfg(feature = "serde")]
    #[serde(skip_serializing_if = "SearchAlgorithm::is_auto")]
    algorithm: SearchAlgorithm,
    #[cfg_attr(feature = "serde", serde(skip_serializing_if = "is_default_leaf_size"))]
    leaf_size: usize,
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for Index {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        use serde::de::Error;
        #[derive(serde::Deserialize)]
        #[serde(rename = "Index", deny_unknown_fields)]
        struct State {
            #[serde(deserialize_with = "crate::matrix_state::read")]
            train: Matrix,
            defaults: NearestNeighbors,
            by_radius: bool,
            #[serde(default)]
            metric: Metric,
            #[serde(default)]
            algorithm: SearchAlgorithm,
            #[serde(default = "default_leaf_size")]
            leaf_size: usize,
        }
        let State {
            train,
            defaults,
            by_radius,
            metric,
            algorithm,
            leaf_size,
        } = State::deserialize(d)?;
        check_points(&train, train.ncols()).map_err(D::Error::custom)?;
        // Rebuild the permutation from the rows. A stale pivot or row ID
        // could otherwise prune a true neighbor or index outside the matrix.
        Self::build(train, defaults, by_radius, metric, algorithm, leaf_size)
            .map_err(D::Error::custom)
    }
}

// Store only a permutation of row IDs. The midpoint of each slice is
// the pivot, and its two subslices are the children, with logarithmic depth.
fn partition(x: &Matrix, ids: &mut [usize], axis: usize, leaf_size: usize) {
    if ids.len() <= leaf_size {
        return;
    }
    let (left, _, right) = ids.select_nth_unstable_by(ids.len() / 2, |&i, &j| {
        x[[i, axis]].total_cmp(&x[[j, axis]]).then(i.cmp(&j))
    });
    let next = (axis + 1) % x.ncols();
    if left.len() > 4096 {
        rayon::join(
            || partition(x, left, next, leaf_size),
            || partition(x, right, next, leaf_size),
        );
    } else {
        partition(x, left, next, leaf_size);
        partition(x, right, next, leaf_size);
    }
}

fn order(a: &Edge, b: &Edge) -> std::cmp::Ordering {
    a.1.total_cmp(&b.1).then(a.0.cmp(&b.0))
}

// Partition every k additional candidates instead of maintaining a sorted
// list. The new upper bound is also useful to prune KD-tree branches.
pub(crate) fn push_neighbor(edges: &mut Vec<Edge>, edge: Edge, k: usize) -> Option<f64> {
    edges.push(edge);
    if edges.len() != k.saturating_mul(2) {
        return None;
    }
    let cutoff = edges.select_nth_unstable_by(k - 1, order).1.1;
    edges.truncate(k);
    Some(cutoff)
}

pub(crate) fn finish_neighbors(edges: &mut Vec<Edge>, k: usize) {
    if edges.len() > k {
        edges.select_nth_unstable_by(k, order);
        edges.truncate(k);
    }
    edges.sort_unstable_by(order);
}

struct Search<'a, 'b> {
    train: &'a Matrix,
    metric: Metric,
    leaf_size: usize,
    row: ArrayView1<'a, f64>,
    exclude: Option<usize>,
    k: usize,
    cutoff: f64,
    edges: &'b mut Vec<Edge>,
}

impl Search<'_, '_> {
    fn visit(&mut self, i: usize) -> Result<()> {
        if self.exclude == Some(i) {
            return Ok(());
        }
        let other = self.train.row(i);
        let d = match self.metric {
            Metric::Euclidean => euclidean(self.row, other),
            Metric::SquaredEuclidean => distance2(self.row, other),
            Metric::Manhattan => self.row.iter().zip(other).map(|(a, b)| (a - b).abs()).sum(),
        };
        if !d.is_finite() {
            return Err("distance overflow; rescale input features");
        }
        if d <= self.cutoff
            && let Some(bound) = push_neighbor(self.edges, (i, d), self.k)
        {
            self.cutoff = bound;
        }
        Ok(())
    }
    fn descend(&mut self, ids: &[usize], axis: usize) -> Result<()> {
        if ids.len() <= self.leaf_size {
            for &i in ids {
                self.visit(i)?;
            }
            return Ok(());
        }
        let (left, rest) = ids.split_at(ids.len() / 2);
        let (pivot, right) = rest.split_first().unwrap();
        let delta = self.row[axis] - self.train[[*pivot, axis]];
        let (near, far) = if delta <= 0. {
            (left, right)
        } else {
            (right, left)
        };
        let next = (axis + 1) % self.train.ncols();
        self.descend(near, next)?;
        // The axis gap bounds both L1 and L2 from below. Keep equality:
        // a row in the far child might win a tie by ID.
        if delta.abs() <= self.cutoff {
            self.visit(*pivot)?;
            self.descend(far, next)?;
        }
        Ok(())
    }
}

// A wide scan can reuse each training value across several queries. Lay out
// the queries by feature so the compiler can vectorize *across* queries,
// preserving the scalar summation order within every squared distance.
struct Panel {
    columns: Vec<[f64; LANES]>,
    edges: [Vec<Edge>; LANES],
}

impl Panel {
    fn new(width: usize) -> Self {
        Self {
            columns: vec![[0.; LANES]; width],
            edges: Default::default(),
        }
    }

    fn scan(
        &mut self,
        train: &[f64],
        queries: &Matrix,
        start: usize,
        exclude_self: bool,
        k: usize,
    ) -> Result<()> {
        // The last panel can be short. Keep the inner distance loop full
        // width, but only pack and select neighbors for live lanes.
        let count = (queries.nrows() - start).min(LANES);
        for lane in 0..count {
            self.edges[lane].clear();
            for (column, &x) in self.columns.iter_mut().zip(queries.row(start + lane)) {
                column[lane] = x;
            }
        }
        let mut upper = [f64::INFINITY; LANES];
        for (i, row) in train.chunks_exact(self.columns.len()).enumerate() {
            let mut squares = [0.; LANES];
            for (&v, column) in row.iter().zip(&self.columns) {
                for lane in 0..LANES {
                    let delta = column[lane] - v;
                    squares[lane] += delta * delta;
                }
            }
            for lane in 0..count {
                let sq = squares[lane];
                if sq.is_normal() && sq > upper[lane] {
                    continue;
                }
                if exclude_self && i == start + lane {
                    continue;
                }
                let d = if sq.is_normal() {
                    sq.sqrt()
                } else {
                    // The scalar path recovers underflowed or overflowed norms.
                    euclidean(queries.row(start + lane), ArrayView1::from(row))
                };
                if !d.is_finite() {
                    return Err("distance overflow; rescale input features");
                }
                if let Some(bound) = push_neighbor(&mut self.edges[lane], (i, d), k) {
                    // A rounded square root can tie even if sq > bound².
                    // Reject only beyond the next representable distance.
                    upper[lane] = bound.next_up().powi(2);
                }
            }
        }
        Ok(())
    }
}

impl Index {
    // A class centroid still requires a Euclidean index.
    #[cfg(feature = "serde")]
    pub(super) fn read_euclidean<'de, D: serde::Deserializer<'de>>(
        d: D,
    ) -> std::result::Result<Self, D::Error> {
        let index = <Self as serde::Deserialize>::deserialize(d)?;
        if !index.metric.is_euclidean() {
            return Err(serde::de::Error::custom("expected Euclidean index"));
        }
        Ok(index)
    }

    fn build(
        train: Matrix,
        defaults: NearestNeighbors,
        by_radius: bool,
        metric: Metric,
        algorithm: SearchAlgorithm,
        leaf_size: usize,
    ) -> Result<Self> {
        if train.is_empty() {
            return Err("expected nonempty training matrix");
        }
        defaults.validate()?;
        if leaf_size == 0 {
            return Err("leaf_size must be positive");
        }
        // A raw axis gap is not a lower bound in squared units: 0.5 > 0.25.
        let tree = match algorithm {
            SearchAlgorithm::Auto => {
                metric != Metric::SquaredEuclidean
                    && train.nrows() > AUTO_TREE_THRESHOLD
                    && train.ncols() <= 12
            }
            SearchAlgorithm::Brute => false,
            SearchAlgorithm::KdTree if metric == Metric::SquaredEuclidean => {
                return Err("kd_tree does not support sqeuclidean");
            }
            SearchAlgorithm::KdTree => true,
        };
        let mut order = Vec::new();
        if tree {
            order.extend(0..train.nrows());
            partition(&train, &mut order, 0, leaf_size);
        }
        Ok(Self {
            train,
            order,
            defaults,
            by_radius,
            metric,
            #[cfg(feature = "serde")]
            algorithm,
            leaf_size,
        })
    }
    pub(super) fn knn(train: Matrix, k: usize) -> Result<Self> {
        if k > train.nrows() {
            return Err("n_neighbors exceeds number of samples");
        }
        Self::build(
            train,
            NearestNeighbors::new().with_n_neighbors(k),
            false,
            Metric::Euclidean,
            SearchAlgorithm::Auto,
            default_leaf_size(),
        )
    }
    pub(super) fn radius(train: Matrix, r: f64) -> Result<Self> {
        Self::build(
            train,
            NearestNeighbors::new().with_radius(r),
            true,
            Metric::Euclidean,
            SearchAlgorithm::Auto,
            default_leaf_size(),
        )
    }
    /// Maximum rows scanned in a KD-tree leaf. Scan-only queries ignore this setting.
    pub fn leaf_size(&self) -> usize {
        self.leaf_size
    }
    /// The selected route for dense queries, including the resolution of `Auto`.
    pub fn effective_algorithm(&self) -> SearchAlgorithm {
        if self.order.is_empty() {
            SearchAlgorithm::Brute
        } else {
            SearchAlgorithm::KdTree
        }
    }
    /// The distance actually used, after resolving equivalent Minkowski powers.
    pub fn effective_metric(&self) -> DistanceMetric {
        self.metric.distance()
    }
    pub fn n_samples_fit(&self) -> usize {
        self.train.nrows()
    }
    /// Reuse the spatial ordering after the last neighbor query, releasing
    /// the owned training matrix. A scan-only index has no permutation.
    pub(crate) fn into_partition(self) -> Option<Vec<usize>> {
        (!self.order.is_empty()).then_some(self.order)
    }
    pub(super) fn limits(&self) -> (usize, f64) {
        if self.by_radius {
            (self.train.nrows(), self.defaults.radius)
        } else {
            (self.defaults.n_neighbors, f64::INFINITY)
        }
    }
    fn gather(
        &self,
        row: ArrayView1<f64>,
        exclude: Option<usize>,
        (k, cutoff): (usize, f64),
        edges: &mut Vec<Edge>,
    ) -> Result<()> {
        edges.clear();
        let mut search = Search {
            train: &self.train,
            metric: self.metric,
            leaf_size: self.leaf_size,
            row,
            exclude,
            k,
            cutoff,
            edges,
        };
        if self.order.is_empty() {
            for i in 0..self.train.nrows() {
                search.visit(i)?;
            }
        } else {
            search.descend(&self.order, 0)?;
        }
        Ok(())
    }
    fn collect(
        &self,
        row: ArrayView1<f64>,
        exclude: Option<usize>,
        limits: (usize, f64),
        edges: &mut Vec<Edge>,
    ) -> Result<()> {
        self.gather(row, exclude, limits, edges)?;
        finish_neighbors(edges, limits.0);
        Ok(())
    }
    /// Internal radius queries can reuse a worker's buffer without sorting
    /// by distance or allocating an entire graph.
    pub(crate) fn within(
        &self,
        row: ArrayView1<f64>,
        radius: f64,
        edges: &mut Vec<Edge>,
    ) -> Result<()> {
        self.gather(row, None, (self.n_samples_fit(), radius), edges)
    }
    pub(crate) fn search(&self, row: ArrayView1<f64>, edges: &mut Vec<Edge>) -> Result<()> {
        self.collect(row, None, self.limits(), edges)
    }
    pub(crate) fn map<T: Send + Default>(
        &self,
        x: Option<&Matrix>,
        limits: (usize, f64),
        f: impl Fn(&[Edge]) -> Result<T> + Sync,
    ) -> Result<Vec<T>> {
        if let Some(x) = x {
            check_points(x, self.train.ncols())?;
        }
        let mut out = Vec::new();
        out.resize_with(x.unwrap_or(&self.train).nrows(), T::default);
        self.fill(x, limits, &mut out, |edges, row| {
            row[0] = f(edges)?;
            Ok(())
        })?;
        Ok(out)
    }

    // A checked query matrix maps to one output row per query: a label,
    // a list of edges or a full row of class probabilities. Write directly
    // into disjoint slices so even wide probability outputs need no copy.
    pub(super) fn fill<T: Send>(
        &self,
        x: Option<&Matrix>,
        limits: (usize, f64),
        out: &mut [T],
        write: impl Fn(&[Edge], &mut [T]) -> Result<()> + Sync,
    ) -> Result<()> {
        let queries = x.unwrap_or(&self.train);
        let width = out.len() / queries.nrows();
        debug_assert_eq!(width * queries.nrows(), out.len());
        let (k, cutoff) = limits;
        // Limit each worker to 64 KiB of query values and small top-k buffers.
        // Both panel and byte kernels compute squared Euclidean distances.
        if self.metric.is_euclidean()
            && self.order.is_empty()
            && (13..=1024).contains(&queries.ncols())
            && queries.nrows() >= LANES
            && k <= 128
            && cutoff == f64::INFINITY
            && let Some(train) = self.train.as_slice()
        {
            if let Some(scan) = bytes::Scan::pack(&self.train, queries, k) {
                return out
                    .par_chunks_exact_mut(width)
                    .enumerate()
                    .try_for_each_init(
                        || (Vec::new(), Vec::new()),
                        |(query, edges), (i, dst)| {
                            scan.nearest(queries.row(i), query, x.is_none().then_some(i), k, edges);
                            write(edges, dst)
                        },
                    );
            }
            return out
                .par_chunks_mut(LANES * width)
                .enumerate()
                .try_for_each_init(
                    || Panel::new(queries.ncols()),
                    |panel, (block, dst)| {
                        panel.scan(train, queries, block * LANES, x.is_none(), k)?;
                        for (edges, row) in panel.edges.iter_mut().zip(dst.chunks_exact_mut(width))
                        {
                            finish_neighbors(edges, k);
                            write(edges, row)?;
                        }
                        Ok(())
                    },
                );
        }
        out.par_chunks_exact_mut(width)
            .enumerate()
            .try_for_each_init(Vec::new, |edges, (i, row)| {
                self.collect(queries.row(i), x.is_none().then_some(i), limits, edges)?;
                write(edges, row)
            })
    }
    pub(super) fn map_neighbors<T: Send + Default>(
        &self,
        x: &Matrix,
        f: impl Fn(&[Edge]) -> T + Sync,
    ) -> Result<Vec<T>> {
        self.map(Some(x), self.limits(), |edges| Ok(f(edges)))
    }
    /// Pass `None` to query all training rows with their own IDs excluded.
    pub fn kneighbors(&self, x: Option<&Matrix>, k: Option<usize>) -> Result<Graph> {
        let k = self
            .defaults
            .count(k, self.n_samples_fit() - usize::from(x.is_none()))?;
        self.map(x, (k, f64::INFINITY), |edges| Ok(edges.to_vec()))
    }
    /// Sorted neighbors at distance ≤ radius. As for `kneighbors`, implicit
    /// training queries exclude the row itself but keep all its duplicates.
    pub fn radius_neighbors(&self, x: Option<&Matrix>, radius: Option<f64>) -> Result<Graph> {
        let r = self.defaults.cutoff(radius)?;
        self.map(x, (self.n_samples_fit(), r), |edges| Ok(edges.to_vec()))
    }
    pub fn transform(&self, x: &Matrix) -> Result<Graph> {
        if self.by_radius {
            self.radius_neighbors(Some(x), None)
        } else {
            self.kneighbors(Some(x), None)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn leaf_size_controls_where_partitioning_stops() -> Result<()> {
        let x = Matrix::from_shape_fn((17, 1), |(i, _)| (16 - i) as f64);
        let order = |limit| {
            NearestNeighbors::new()
                .fit_owned_with_leaf_size(
                    x.clone(),
                    DistanceMetric::Euclidean,
                    SearchAlgorithm::KdTree,
                    limit,
                )
                .map(|tree| tree.order)
        };
        // The unsplit root keeps input order. Splitting to one row per
        // leaf orders this one-dimensional fixture by its single axis.
        assert_eq!(order(17)?, (0..17).collect::<Vec<_>>());
        assert_eq!(order(1)?, (0..17).rev().collect::<Vec<_>>());
        Ok(())
    }
}
