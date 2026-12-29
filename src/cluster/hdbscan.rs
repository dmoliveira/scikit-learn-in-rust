//! HDBSCAN builds the single-linkage tree of mutual reachability distances.
//! The tree, condensed branches, and point exit levels all use linear space.
use super::{Dendrogram, DistanceMetric, agglomerative::spanning_tree, distance::Distances};
use crate::{Array1, Axis, Matrix, Result, Vector, csr::Features};
use std::collections::VecDeque;

mod frontier;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ClusterSelection {
    /// Select the most stable disjoint branches (excess of mass).
    #[default]
    Eom,
    /// Select terminal branches of the condensed hierarchy.
    Leaf,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClusterCenters {
    Centroid,
    Medoid,
    Both,
}

#[derive(Clone, Copy, Debug)]
pub struct HDBSCAN {
    pub min_cluster_size: usize,
    /// Include the query point. Defaults to `min_cluster_size`.
    pub min_samples: Option<usize>,
    /// Suppress splits below this distance.
    pub cluster_selection_epsilon: f64,
    /// Upper bound on branch size for excess-of-mass selection.
    pub max_cluster_size: Option<usize>,
    pub metric: DistanceMetric,
    /// Divide pair distances by this value before applying core radii.
    pub alpha: f64,
    pub cluster_selection_method: ClusterSelection,
    pub allow_single_cluster: bool,
    pub store_centers: Option<ClusterCenters>,
}

impl Default for HDBSCAN {
    fn default() -> Self {
        Self {
            min_cluster_size: 5,
            min_samples: None,
            cluster_selection_epsilon: 0.,
            max_cluster_size: None,
            metric: DistanceMetric::Euclidean,
            alpha: 1.,
            cluster_selection_method: ClusterSelection::Eom,
            allow_single_cluster: false,
            store_centers: None,
        }
    }
}

#[derive(Debug)]
pub struct HdbscanClusters {
    /// Group IDs, -1 for noise, -2 for infinite features and -3 for NaNs.
    pub labels: Array1<isize>,
    /// Relative density at which each point leaves its selected cluster.
    pub probabilities: Vector,
    pub centroids: Option<Matrix>,
    pub medoids: Option<Matrix>,
    /// Mutual reachability on the finite rows, in original order.
    pub tree: Dendrogram,
    excluded: Vec<(usize, isize)>,
}

impl HDBSCAN {
    pub fn new(min_cluster_size: usize) -> Self {
        Self {
            min_cluster_size,
            ..Self::default()
        }
    }

    pub fn fit<'a>(&self, x: impl Into<Features<'a>>) -> Result<HdbscanClusters> {
        if self.min_cluster_size < 2
            || self.max_cluster_size == Some(0)
            || self.cluster_selection_epsilon < 0.
            || !self.cluster_selection_epsilon.is_finite()
            || self.alpha <= 0.
            || !self.alpha.is_finite()
        {
            return Err(
                "expected min_cluster_size >= 2, positive maximum and alpha, nonnegative epsilon",
            );
        }
        let x = x.into();
        if self.metric == DistanceMetric::Precomputed {
            if self.store_centers.is_some() {
                return Err("centers require feature rows");
            }
        } else if let Features::Dense(a) = x
            && a.iter().any(|v| !v.is_finite())
        {
            // Missing features take precedence over infinite ones. Neither
            // participates in neighbor counts, stability or center weights.
            let mut keep = vec![];
            let mut excluded = vec![];
            for (i, row) in a.outer_iter().enumerate() {
                if row.iter().any(|v| v.is_nan()) {
                    excluded.push((i, -3));
                } else if row.iter().any(|v| v.is_infinite()) {
                    excluded.push((i, -2));
                } else {
                    keep.push(i);
                }
            }
            let mut fit = self.finite((&a.select(Axis(0), &keep)).into())?;
            let mut probabilities = Vector::zeros(a.nrows());
            for (j, &i) in keep.iter().enumerate() {
                probabilities[i] = fit.probabilities[j];
            }
            for &(i, kind) in &excluded {
                if kind == -3 {
                    probabilities[i] = f64::NAN;
                }
            }
            fit.probabilities = probabilities;
            fit.labels = restore(fit.labels, &excluded);
            fit.excluded = excluded;
            return Ok(fit);
        }
        self.finite(x)
    }

    fn finite(&self, x: Features<'_>) -> Result<HdbscanClusters> {
        let d = Distances::new(x, self.metric)?;
        if d.len() < 2 {
            return Err("HDBSCAN requires two or more finite samples");
        }
        let k = self.min_samples.unwrap_or(self.min_cluster_size);
        let (core, index) = d.core(k, f64::INFINITY)?;
        // Only narrow dense Euclidean inputs build a neighbor index.
        let edges = if self.alpha == 1.
            && let Features::Dense(rows) = x
            && let Some(order) = index.and_then(|tree| tree.into_partition())
            && frontier::can_prune(rows)
        {
            frontier::tree(rows, &core, order)
        } else {
            spanning_tree(d.len(), |i, j| {
                Ok(core[i].max(core[j]).max(d.get(i, j)? / self.alpha))
            })?
        };
        let tree = Dendrogram::from_edges(edges, true);
        let (branches, exits) = condense(&tree, self.min_cluster_size);
        let (labels, probabilities) = self.select(branches, exits);
        let mut fit = HdbscanClusters {
            tree,
            labels,
            probabilities,
            centroids: None,
            medoids: None,
            excluded: vec![],
        };
        if let Some(choice) = self.store_centers {
            fit.centers(choice, x, &d)?;
        }
        Ok(fit)
    }

    pub fn fit_predict<'a>(&self, x: impl Into<Features<'a>>) -> Result<Array1<isize>> {
        Ok(self.fit(x)?.labels)
    }

    fn select(&self, mut branches: Vec<Branch>, exits: Vec<Exit>) -> (Array1<isize>, Vector) {
        let n = branches.len();
        // Bottom up: the best selection below a branch is either the
        // branch itself, or the union of its children's best selections.
        let mut take = vec![false; n];
        for i in (usize::from(!self.allow_single_cluster)..n).rev() {
            let b = &branches[i];
            let below = b
                .children
                .map_or(0., |[l, r]| branches[l].score + branches[r].score);
            take[i] = match self.cluster_selection_method {
                ClusterSelection::Leaf => i != 0 && b.children.is_none(),
                ClusterSelection::Eom => {
                    b.score >= below && self.max_cluster_size.is_none_or(|max| b.size <= max)
                }
            };
            if !take[i] {
                branches[i].score = below;
            }
        }
        let eps = self.cluster_selection_epsilon;
        // Compute each node's eligible coarser ancestor in a single pass.
        // Only a winning branch can request a merge up to that ancestor.
        let mut ancestor = vec![0; n];
        let mut selected = vec![false; n];
        let mut covered = vec![false; n];
        for (i, b) in branches.iter().enumerate() {
            let climb = i != 0 && (b.parent != 0 || self.allow_single_cluster);
            // Selection uses the recorded distance. Reciprocating a density
            // level can move a split by one ulp across the strict cutoff.
            ancestor[i] = if climb && b.distance < eps {
                ancestor[b.parent]
            } else {
                i
            };
            if covered[b.parent] {
                covered[i] = true;
                continue;
            }
            if take[i] {
                covered[i] = true;
                selected[ancestor[i]] = true;
            }
        }
        // Labels follow breadth-first branch IDs. Propagate the selected
        // ancestor down to every point, including points in pruned twigs.
        let mut owner = vec![None; n];
        let mut next = 0_isize;
        for (i, b) in branches.iter().enumerate() {
            owner[i] = owner[b.parent];
            if owner[i].is_none() && selected[i] {
                owner[i] = Some((next, i));
                next += 1;
            }
        }
        let mut labels = Array1::from_elem(exits.len(), -1);
        let mut probabilities = Vector::zeros(exits.len());
        for (i, exit) in exits.into_iter().enumerate() {
            if let Some((label, branch)) = owner[exit.branch] {
                let level = exit.distance.recip();
                let outside = if eps > 0. {
                    exit.distance > eps
                } else {
                    level < branches[0].peak
                };
                if branch == 0 && outside {
                    continue;
                }
                labels[i] = label;
                let peak = branches[branch].peak;
                probabilities[i] = if level >= peak { 1. } else { level / peak };
            }
        }
        (labels, probabilities)
    }
}

#[derive(Default)]
struct Branch {
    parent: usize,
    children: Option<[usize; 2]>,
    size: usize,
    distance: f64,
    peak: f64,
    score: f64,
}

#[derive(Clone, Copy, Default)]
struct Exit {
    branch: usize,
    distance: f64,
}

fn condense(tree: &Dendrogram, minimum: usize) -> (Vec<Branch>, Vec<Exit>) {
    let n = tree.n_leaves();
    let mut sizes = vec![1; 2 * n - 1];
    for (i, pair) in tree.children().outer_iter().enumerate() {
        sizes[n + i] = sizes[pair[0]] + sizes[pair[1]];
    }
    let mut branches = vec![Branch {
        size: n,
        distance: f64::INFINITY,
        ..Default::default()
    }];
    let mut exits = vec![Exit::default(); n];
    let mut queue = VecDeque::from([(2 * n - 2, 0)]);
    let mut stack = vec![];
    while let Some((node, id)) = queue.pop_front() {
        let pair = tree.children().row(node - n);
        let distance = tree.distances()[node - n];
        let level = distance.recip();
        let birth = branches[id].distance.recip();
        let split = pair.iter().all(|&child| sizes[child] >= minimum);
        if split {
            branches[id].children = Some([branches.len(), branches.len() + 1]);
        }
        for &child in pair {
            let size = sizes[child];
            // A single surviving child continues the same branch, so only
            // the small side contributes to stability at this level.
            if !split && size >= minimum {
                queue.push_back((child, id));
                continue;
            }
            let branch = &mut branches[id];
            branch.peak = branch.peak.max(level);
            if level > birth {
                branch.score += (level - birth) * size as f64;
            }
            if split {
                queue.push_back((child, branches.len()));
                branches.push(Branch {
                    parent: id,
                    distance,
                    size,
                    ..Default::default()
                });
            } else {
                stack.push(child);
                while let Some(v) = stack.pop() {
                    if v < n {
                        exits[v] = Exit {
                            branch: id,
                            distance,
                        };
                    } else {
                        stack.extend(tree.children().row(v - n).iter().copied());
                    }
                }
            }
        }
    }
    (branches, exits)
}

fn restore(finite: Array1<isize>, excluded: &[(usize, isize)]) -> Array1<isize> {
    if excluded.is_empty() {
        return finite;
    }
    let mut labels = Array1::zeros(finite.len() + excluded.len());
    let mut skip = 0;
    for (i, label) in labels.iter_mut().enumerate() {
        if let Some(&(row, kind)) = excluded.get(skip)
            && row == i
        {
            *label = kind;
            skip += 1;
        } else {
            *label = finite[i - skip];
        }
    }
    labels
}

impl HdbscanClusters {
    /// Cut at a strict mutual-reachability distance, excluding border
    /// points (DBSCAN*). No distance queries or refitting are needed.
    pub fn dbscan_clustering(
        &self,
        cut_distance: f64,
        min_cluster_size: usize,
    ) -> Result<Array1<isize>> {
        if cut_distance.is_nan() || cut_distance < 0. || min_cluster_size == 0 {
            return Err("expected nonnegative cut distance and positive cluster size");
        }
        let n = self.tree.n_leaves();
        // Each merge joins disjoint components. Track its representative
        // by union rank, then pass the winning IDs down in reverse order.
        let mut reps: Vec<_> = (0..n).collect();
        let mut rank = vec![0_usize; n];
        for (i, &d) in self.tree.distances().iter().enumerate() {
            if d >= cut_distance {
                break;
            }
            let pair = self.tree.children().row(i);
            let (u, v) = (reps[pair[0]], reps[pair[1]]);
            rank[u] = rank[u].max(1);
            reps.push(if rank[u] > rank[v] {
                u
            } else {
                rank[v] += usize::from(rank[u] == rank[v]);
                v
            });
        }
        for i in (n..reps.len()).rev() {
            for &c in self.tree.children().row(i - n) {
                reps[c] = reps[i];
            }
        }
        let mut size = vec![0; n];
        for &i in &reps[..n] {
            size[i] += 1;
        }
        let mut groups = vec![-1; n];
        let mut next = 0;
        for (i, count) in size.into_iter().enumerate() {
            if count >= min_cluster_size {
                groups[i] = next;
                next += 1;
            }
        }
        let labels = Array1::from_iter(reps[..n].iter().map(|&i| groups[i]));
        Ok(restore(labels, &self.excluded))
    }

    fn centers(
        &mut self,
        choice: ClusterCenters,
        x: Features<'_>,
        d: &Distances<'_>,
    ) -> Result<()> {
        let count = (self.labels.iter().copied().max().unwrap() + 1) as usize;
        let shape = (count, x.shape().1);
        let mut groups = vec![vec![]; count];
        for (i, &label) in self.labels.iter().enumerate() {
            if label >= 0 {
                groups[label as usize].push(i);
            }
        }
        if choice != ClusterCenters::Medoid {
            self.centroids = Some(Matrix::zeros(shape));
        }
        if choice != ClusterCenters::Centroid {
            self.medoids = Some(Matrix::zeros(shape));
        }
        for (label, rows) in groups.into_iter().enumerate() {
            let total = rows.iter().map(|&i| self.probabilities[i]).sum::<f64>();
            if total == 0. {
                return Err("cluster has no positive membership weight");
            }
            if let Some(centers) = &mut self.centroids {
                for &i in &rows {
                    let w = self.probabilities[i] / total;
                    x.visit(i, |j, v| centers[[label, j]] += w * v);
                }
            }
            if let Some(medoids) = &mut self.medoids {
                // Accumulate both endpoints' costs without a square matrix.
                let mut cost = vec![0.; rows.len()];
                for (a, &i) in rows.iter().enumerate() {
                    for (b, &j) in rows[..a].iter().enumerate() {
                        let delta = d.get(i, j)?;
                        cost[a] += delta * (self.probabilities[j] / total);
                        cost[b] += delta * (self.probabilities[i] / total);
                    }
                }
                let best = (0..rows.len())
                    .min_by(|&i, &j| cost[i].total_cmp(&cost[j]))
                    .unwrap();
                x.visit(rows[best], |j, v| medoids[[label, j]] = v);
            }
        }
        Ok(())
    }
}
