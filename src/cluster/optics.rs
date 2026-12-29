//! OPTICS orders observations by reachability. A priority queue stores one
//! key per remaining row; neighborhoods are queried only as they are needed.
use super::{DistanceMetric, distance::Distances};
use crate::{Array1, Labels, Result, Vector, csr::Features};
use std::collections::BTreeSet;

#[derive(Clone, Copy, Debug)]
pub enum OpticsMethod {
    Xi {
        xi: f64,
        min_cluster_size: Option<usize>,
        predecessor_correction: bool,
    },
    /// Extract a flat partition at this radius, or at `max_eps` if omitted.
    Dbscan(Option<f64>),
}

impl Default for OpticsMethod {
    fn default() -> Self {
        Self::Xi {
            xi: 0.05,
            min_cluster_size: None,
            predecessor_correction: true,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct OPTICS {
    /// A neighborhood includes its own query row.
    pub min_samples: usize,
    pub max_eps: f64,
    pub metric: DistanceMetric,
    pub method: OpticsMethod,
}

impl Default for OPTICS {
    fn default() -> Self {
        Self {
            min_samples: 5,
            max_eps: f64::INFINITY,
            metric: DistanceMetric::Euclidean,
            method: OpticsMethod::default(),
        }
    }
}

/// Compact result of the expensive ordering step. Reuse it to compare
/// multiple DBSCAN radii or Xi extractions without recomputing distances.
#[derive(Debug)]
pub struct OpticsGraph {
    ordering: Labels,
    core: Vector,
    reach: Vector,
    predecessor: Array1<isize>,
    min_samples: usize,
    max_eps: f64,
}

#[derive(Debug)]
pub struct OpticsClusters {
    pub graph: OpticsGraph,
    pub labels: Array1<isize>,
    /// Inclusive spans in ordering coordinates, children before parents.
    pub hierarchy: Option<Vec<[usize; 2]>>,
}

#[derive(Debug)]
pub struct XiClusters {
    pub labels: Array1<isize>,
    pub hierarchy: Vec<[usize; 2]>,
}

// Match the rounding used in scikit-learn's float64 OPTICS implementation
// to keep near-tied distances from changing the entire traversal.
fn rounded(d: f64) -> f64 {
    if d >= 10. {
        d
    } else {
        (d * 1e15).round_ties_even() / 1e15
    }
}

impl OPTICS {
    pub fn new(min_samples: usize) -> Self {
        Self {
            min_samples,
            ..Self::default()
        }
    }
    pub fn graph<'a>(&self, x: impl Into<Features<'a>>) -> Result<OpticsGraph> {
        let d = Distances::new(x.into(), self.metric)?;
        let n = d.len();
        if self.min_samples < 2 {
            return Err("OPTICS requires at least two neighbors");
        }
        let (mut core, index) = d.core(self.min_samples, self.max_eps)?;
        core.mapv_inplace(rounded);
        let mut ordering = Labels::zeros(n);
        let mut reach = Vector::from_elem(n, f64::INFINITY);
        let mut predecessor = Array1::from_elem(n, -1_isize);
        let mut done = vec![false; n];
        // Nonnegative IEEE-754 values have the same order as their bits.
        // Break ties by row ID, including the initial infinities.
        let mut queue: BTreeSet<_> = (0..n).map(|i| (f64::INFINITY.to_bits(), i)).collect();
        let mut neighbors = vec![];
        for row in &mut ordering {
            let (_, i) = queue.pop_first().unwrap();
            *row = i;
            done[i] = true;
            if !core[i].is_finite() {
                continue;
            }
            let mut relax = |j: usize, distance: f64, reach: &mut Vector| {
                let candidate = rounded(core[i].max(distance));
                if candidate < reach[j] {
                    queue.remove(&(reach[j].to_bits(), j));
                    reach[j] = candidate;
                    predecessor[j] = i as isize;
                    queue.insert((candidate.to_bits(), j));
                }
            };
            if let Some(tree) = &index
                && self.max_eps.is_finite()
            {
                tree.within(tree.train.row(i), self.max_eps, &mut neighbors)?;
                for &(j, v) in &neighbors {
                    if !done[j] {
                        relax(j, v, &mut reach);
                    }
                }
            } else {
                for (j, &visited) in done.iter().enumerate() {
                    if !visited && core[i] < reach[j] {
                        let distance = d.get(i, j)?;
                        if distance <= self.max_eps {
                            relax(j, distance, &mut reach);
                        }
                    }
                }
            }
        }
        Ok(OpticsGraph {
            ordering,
            core,
            reach,
            predecessor,
            min_samples: self.min_samples,
            max_eps: self.max_eps,
        })
    }
    pub fn fit<'a>(&self, x: impl Into<Features<'a>>) -> Result<OpticsClusters> {
        let graph = self.graph(x)?;
        let (labels, hierarchy) = match self.method {
            OpticsMethod::Dbscan(eps) => (graph.dbscan(eps.unwrap_or(self.max_eps))?, None),
            OpticsMethod::Xi {
                xi,
                min_cluster_size,
                predecessor_correction,
            } => {
                let result = graph.xi(xi, min_cluster_size, predecessor_correction)?;
                (result.labels, Some(result.hierarchy))
            }
        };
        Ok(OpticsClusters {
            graph,
            labels,
            hierarchy,
        })
    }
    pub fn fit_predict<'a>(&self, x: impl Into<Features<'a>>) -> Result<Array1<isize>> {
        Ok(self.fit(x)?.labels)
    }
}

struct Down {
    start: usize,
    end: usize,
    peak: f64,
}

impl OpticsGraph {
    pub fn ordering(&self) -> &Labels {
        &self.ordering
    }
    pub fn core_distances(&self) -> &Vector {
        &self.core
    }
    pub fn reachability(&self) -> &Vector {
        &self.reach
    }
    pub fn predecessor(&self) -> &Array1<isize> {
        &self.predecessor
    }

    pub fn dbscan(&self, eps: f64) -> Result<Array1<isize>> {
        if eps.is_nan() || eps < 0. || eps > self.max_eps {
            return Err("expected 0 <= eps <= max_eps");
        }
        let mut labels = Array1::from_elem(self.ordering.len(), -1);
        let mut id = -1;
        for &i in &self.ordering {
            // Unreached roots have no incoming edge, even when the
            // extraction radius itself is unlimited.
            if self.predecessor[i] < 0 || self.reach[i] > eps {
                if !self.core[i].is_finite() || self.core[i] > eps {
                    continue;
                }
                id += 1;
            }
            labels[i] = id;
        }
        Ok(labels)
    }
    /// Extract nested valleys from a reachability plot. Xi specifies the
    /// relative drop needed for a steep edge in the plot.
    pub fn xi(
        &self,
        xi: f64,
        min_cluster_size: Option<usize>,
        correct: bool,
    ) -> Result<XiClusters> {
        let n = self.ordering.len();
        let minimum = min_cluster_size.unwrap_or(self.min_samples);
        if !(0. ..=1.).contains(&xi) || !(2..=n).contains(&minimum) {
            return Err("expected xi in [0, 1] and 2..=n_samples rows per cluster");
        }
        let mut position = vec![0; n];
        let mut plot = Vec::with_capacity(n + 1);
        for (i, &row) in self.ordering.iter().enumerate() {
            position[row] = i;
            plot.push(self.reach[row]);
        }
        // A sentinel closes a valley that extends to the final sample.
        plot.push(f64::INFINITY);
        let ratio: Vec<_> = plot.windows(2).map(|p| p[0] / p[1]).collect();
        let q = 1. - xi;
        let steep = |r: f64, down: bool| if down { r >= q.recip() } else { r <= q };
        let mut starts: Vec<Down> = vec![];
        let mut hierarchy = vec![];
        let mut i = 0;
        let mut peak = 0_f64;
        while i < n {
            peak = peak.max(plot[i]);
            let down = steep(ratio[i], true);
            if !down && !steep(ratio[i], false) {
                i += 1;
                continue;
            }
            // Discard descents that have already climbed back too high.
            starts.retain_mut(|s| {
                s.peak = s.peak.max(peak);
                peak.is_finite() && peak <= plot[s.start] * q
            });
            let start = i;
            let mut end = i;
            for (j, &r) in ratio.iter().enumerate().skip(i + 1) {
                if steep(r, down) {
                    end = j;
                } else if j - end > self.min_samples || (down && r < 1.) || (!down && r > 1.) {
                    break;
                }
            }
            i = end + 1;
            peak = plot[i];
            if down {
                starts.push(Down {
                    start,
                    end,
                    peak: 0.,
                });
                continue;
            }
            // Consider the most recent descent first, so a nested valley
            // gets a label before its enclosing (larger) interval.
            for s in starts.iter().rev() {
                if peak * q < s.peak {
                    continue;
                }
                let (mut lo, mut hi) = (s.start, end);
                let left = plot[lo];
                if left * q >= peak {
                    while lo < s.end && plot[lo + 1] > peak {
                        lo += 1;
                    }
                } else if peak * q >= left {
                    while hi > start && plot[hi - 1] > left {
                        hi -= 1;
                    }
                }
                if correct {
                    while lo < hi && plot[lo] <= plot[hi] {
                        let pred = self.predecessor[self.ordering[hi]];
                        if pred >= 0 && (lo..hi).contains(&position[pred as usize]) {
                            break;
                        }
                        hi -= 1;
                    }
                }
                if hi >= start && hi + 1 - lo >= minimum {
                    hierarchy.push([lo, hi]);
                }
            }
        }
        let mut labels = Array1::from_elem(n, -1);
        let mut id = 0;
        for &[lo, hi] in &hierarchy {
            if (lo..=hi).all(|j| labels[self.ordering[j]] < 0) {
                for j in lo..=hi {
                    labels[self.ordering[j]] = id;
                }
                id += 1;
            }
        }
        Ok(XiClusters { labels, hierarchy })
    }
}
