//! Unconstrained hierarchical clustering. Single linkage uses a streaming
//! Prim scan. The other reducible linkages use a nearest-neighbor chain on
//! the lower triangle, avoiding repeated global searches for the next merge.
use super::{DistanceMetric, distance::Distances};
use crate::{Array2, Axis, Labels, Matrix, Result, Vector, check, csr::Features};
use rayon::prelude::*;
use std::collections::BinaryHeap;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Linkage {
    /// Minimize the increase in within-group sum of squares (Euclidean only).
    #[default]
    Ward,
    Complete,
    Average,
    Single,
}

#[derive(Clone, Copy, Debug)]
pub enum TreeCut {
    Count(usize),
    /// Only merges strictly below this distance belong to a group.
    Distance(f64),
}

impl TreeCut {
    fn validate(self, n: usize) -> Result<()> {
        match self {
            Self::Count(k) if (1..=n).contains(&k) => Ok(()),
            Self::Distance(d) if d.is_finite() && d >= 0. => Ok(()),
            _ => Err("expected 1..=n_leaves clusters or a finite nonnegative threshold"),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct AgglomerativeClustering {
    pub cut: TreeCut,
    pub linkage: Linkage,
    pub metric: DistanceMetric,
}

impl Default for AgglomerativeClustering {
    fn default() -> Self {
        Self {
            cut: TreeCut::Count(2),
            linkage: Linkage::Ward,
            metric: DistanceMetric::Euclidean,
        }
    }
}

/// The original rows are leaves `0..n`. Merge `i` creates node `n+i`.
#[derive(Debug)]
pub struct Dendrogram {
    children: Array2<usize>,
    distances: Vector,
}

#[derive(Debug)]
pub struct AgglomerativeClusters {
    pub tree: Dendrogram,
    pub labels: Labels,
    pub n_clusters: usize,
}

impl AgglomerativeClustering {
    pub fn new(k: usize) -> Self {
        Self {
            cut: TreeCut::Count(k),
            ..Self::default()
        }
    }
    pub fn fit<'a>(&self, x: impl Into<Features<'a>>) -> Result<AgglomerativeClusters> {
        let x = x.into();
        let n = x.shape().0;
        if n < 2 {
            return Err("agglomeration requires at least two rows");
        }
        self.cut.validate(n)?;
        if self.linkage == Linkage::Ward && self.metric != DistanceMetric::Euclidean {
            return Err("Ward linkage requires Euclidean features");
        }
        let distances = Distances::new(x, self.metric)?;
        let edges = if self.linkage == Linkage::Single {
            spanning_tree(n, |i, j| distances.get(i, j))?
        } else {
            chain(&distances, self.linkage)?
        };
        // The direct single-linkage path reports the existing component
        // first. Other linkages sort each pair by node ID. This also fixes
        // the numerical label order when cutting the binary heap.
        let directed = self.linkage == Linkage::Single
            && matches!(
                self.metric,
                DistanceMetric::Euclidean
                    | DistanceMetric::Manhattan
                    | DistanceMetric::Minkowski(_)
            );
        let tree = Dendrogram::from_edges(edges, directed);
        let n_clusters = tree.count(self.cut);
        let labels = tree.cut(self.cut)?;
        Ok(AgglomerativeClusters {
            tree,
            labels,
            n_clusters,
        })
    }
    pub fn fit_predict<'a>(&self, x: impl Into<Features<'a>>) -> Result<Labels> {
        Ok(self.fit(x)?.labels)
    }
}

pub(super) type Edge = (usize, usize, f64);

/// Prim's algorithm retains one incident edge for each unvisited row.
/// Distances are evaluated at most once per unordered pair.
pub(super) fn spanning_tree(
    n: usize,
    d: impl Fn(usize, usize) -> Result<f64>,
) -> Result<Vec<Edge>> {
    let mut best = vec![(0, f64::INFINITY); n];
    let mut current = 0;
    let mut result = Vec::with_capacity(n - 1);
    for _ in 1..n {
        best[current].1 = -1.;
        let mut next = (0, f64::INFINITY);
        for (j, edge) in best.iter_mut().enumerate() {
            if edge.1 < 0. {
                continue;
            }
            let value = d(current, j)?;
            if value < edge.1 {
                *edge = (current, value);
            }
            if edge.1 < next.1 {
                next = (j, edge.1);
            }
        }
        if !next.1.is_finite() {
            return Err("no finite spanning tree");
        }
        current = next.0;
        result.push((best[current].0, current, next.1));
    }
    Ok(result)
}

fn chain(distances: &Distances<'_>, linkage: Linkage) -> Result<Vec<Edge>> {
    let n = distances.len();
    let mut table: Vec<Vec<f64>> = (0..n)
        .into_par_iter()
        .map(|i| (0..i).map(|j| distances.get(i, j)).collect())
        .collect::<Result<_>>()?;
    let mut size = vec![1usize; n];
    let mut path = vec![];
    let mut result = Vec::with_capacity(n - 1);
    for _ in 1..n {
        if path.is_empty() {
            path.push(size.iter().position(|&s| s > 0).unwrap());
        }
        let get = |i: usize, j: usize| table[i.max(j)][i.min(j)];
        let (x, y, ab) = loop {
            let a = *path.last().unwrap();
            // Prefer returning along the chain on ties to avoid cycles.
            let prev = path.iter().rev().nth(1).copied();
            let mut near = prev.map_or((a, f64::INFINITY), |b| (b, get(a, b)));
            for (b, &count) in size.iter().enumerate() {
                if b != a && count > 0 {
                    let value = get(a, b);
                    if value < near.1 {
                        near = (b, value);
                    }
                }
            }
            let (b, d) = near;
            if Some(b) == prev {
                path.truncate(path.len() - 2);
                break (a.min(b), a.max(b), d);
            }
            path.push(b);
        };
        result.push((x, y, ab));
        let (a, b) = (size[x] as f64, size[y] as f64);
        size[y] += size[x];
        size[x] = 0;
        for (i, &count) in size.iter().enumerate() {
            if count == 0 || i == y {
                continue;
            }
            let (u, v) = (table[i.max(x)][i.min(x)], table[i.max(y)][i.min(y)]);
            let updated = match linkage {
                Linkage::Complete => u.max(v),
                // Weighting equal heights by two rounded fractions can
                // move the result across a strict distance cut.
                Linkage::Average if u == v => u,
                Linkage::Average => u * (a / (a + b)) + v * (b / (a + b)),
                Linkage::Ward => {
                    // Lance–Williams recurrence. Normalize before squaring
                    // to avoid overflow and underflow at extreme scales.
                    let c = count as f64;
                    let scale = u.max(v);
                    if scale == 0. {
                        0.
                    } else {
                        let sum = (a + c) * (u / scale).powi(2) + (b + c) * (v / scale).powi(2)
                            - c * (ab / scale).powi(2);
                        scale * (sum / (a + b + c)).max(0.).sqrt()
                    }
                }
                Linkage::Single => unreachable!(),
            };
            if !updated.is_finite() {
                return Err("linkage distance overflow; rescale X");
            }
            // These linkages are reducible: one ulp of roundoff must not
            // place a dependent merge before either of its children.
            table[i.max(y)][i.min(y)] = updated.max(ab);
        }
    }
    Ok(result)
}

fn root(parent: &mut [usize], mut i: usize) -> usize {
    while parent[i] != i {
        parent[i] = parent[parent[i]];
        i = parent[i];
    }
    i
}

impl Dendrogram {
    pub(super) fn from_edges(mut edges: Vec<Edge>, directed: bool) -> Self {
        // A chain can finish disjoint branches out of order. Stable sorting
        // preserves the dependency between equal-height child and parent.
        edges.sort_by(|a, b| a.2.total_cmp(&b.2));
        let n = edges.len() + 1;
        let mut parent: Vec<_> = (0..2 * n - 1).collect();
        let mut children = Array2::zeros((n - 1, 2));
        let mut distances = Vector::zeros(n - 1);
        for (i, (a, b, d)) in edges.into_iter().enumerate() {
            let u = root(&mut parent, a);
            let v = root(&mut parent, b);
            children[[i, 0]] = if directed { u } else { u.min(v) };
            children[[i, 1]] = if directed { v } else { u.max(v) };
            parent[u] = n + i;
            parent[v] = n + i;
            distances[i] = d;
        }
        Self {
            children,
            distances,
        }
    }
    pub fn children(&self) -> &Array2<usize> {
        &self.children
    }
    pub fn distances(&self) -> &Vector {
        &self.distances
    }
    pub fn n_leaves(&self) -> usize {
        self.children.nrows() + 1
    }
    fn count(&self, cut: TreeCut) -> usize {
        match cut {
            TreeCut::Count(k) => k,
            TreeCut::Distance(t) => {
                self.n_leaves()
                    - self
                        .distances
                        .as_slice()
                        .unwrap()
                        .partition_point(|&d| d < t)
            }
        }
    }
    /// Reuse the tree for other cluster counts or distance thresholds.
    pub fn cut(&self, cut: TreeCut) -> Result<Labels> {
        let n = self.n_leaves();
        cut.validate(n)?;
        let mut nodes = BinaryHeap::from([2 * n - 2]);
        for _ in 1..self.count(cut) {
            let row = self.children.row(*nodes.peek().unwrap() - n);
            nodes.push(row[0]);
            *nodes.peek_mut().unwrap() = row[1];
        }
        // Match the heap order used by scikit-learn's tree cut. Traverse
        // iteratively so even a long chain of singletons is stack-safe.
        let mut labels = Labels::zeros(n);
        let mut stack = Vec::new();
        for (label, id) in nodes.into_vec().into_iter().enumerate() {
            stack.push(id);
            while let Some(i) = stack.pop() {
                if i < n {
                    labels[i] = label;
                } else {
                    stack.extend(self.children.row(i - n).iter().copied());
                }
            }
        }
        Ok(labels)
    }
}

/// Cluster columns, then average each learned group for every new row.
#[derive(Clone, Copy, Debug, Default)]
pub struct FeatureAgglomeration(pub AgglomerativeClustering);

#[derive(Debug)]
pub struct FeatureGroups {
    clustering: AgglomerativeClusters,
    sizes: Vector,
}

impl FeatureAgglomeration {
    pub fn new(k: usize) -> Self {
        Self(AgglomerativeClustering::new(k))
    }
    pub fn fit<'a>(&self, x: impl Into<Features<'a>>) -> Result<FeatureGroups> {
        let clustering = match x.into() {
            Features::Dense(a) => self.0.fit(&a.t().to_owned())?,
            Features::Sparse(a) => self.0.fit(&a.transpose())?,
        };
        let mut sizes = Vector::zeros(clustering.n_clusters);
        for &j in &clustering.labels {
            sizes[j] += 1.;
        }
        Ok(FeatureGroups { clustering, sizes })
    }
}

impl FeatureGroups {
    pub fn clustering(&self) -> &AgglomerativeClusters {
        &self.clustering
    }
    pub fn transform<'a>(&self, x: impl Into<Features<'a>>) -> Result<Matrix> {
        let x = x.into();
        x.validate(|_| true)?;
        let labels = &self.clustering.labels;
        if x.shape().1 != labels.len() {
            return Err("feature count mismatch");
        }
        let mut out = Matrix::zeros((x.shape().0, self.sizes.len()));
        out.axis_iter_mut(Axis(0))
            .into_par_iter()
            .with_min_len(128)
            .enumerate()
            .for_each(|(i, mut row)| {
                x.visit(i, |j, v| row[labels[j]] += v);
                row /= &self.sizes;
            });
        check(&out, self.sizes.len())?;
        Ok(out)
    }
    pub fn inverse_transform(&self, reduced: &Matrix) -> Result<Matrix> {
        check(reduced, self.sizes.len())?;
        Ok(reduced.select(Axis(1), self.clustering.labels.as_slice().unwrap()))
    }
}
