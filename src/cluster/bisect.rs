//! Divisive clustering. Working leaves partition a single set of row IDs;
//! only the two child centroids at each split are needed for routing.
use super::centroid::{Batch, CentroidInit, Clusters, Distances};
use crate::{Labels, Matrix, Result, Vector, csr::Features, mt19937::Mt19937};
use rayon::prelude::*;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BisectingStrategy {
    /// Split the leaf with the largest weighted within-cluster SSE.
    #[default]
    BiggestInertia,
    /// Split the leaf with the most rows, irrespective of weight.
    LargestCluster,
}

#[derive(Clone, Debug)]
pub struct BisectingKMeans {
    pub n_clusters: usize,
    pub strategy: BisectingStrategy,
    /// Each split starts with two random or k-means++ seeds.
    pub init: CentroidInit,
    pub seed: u32,
    pub n_init: usize,
    pub max_iter: usize,
    pub tol: f64,
}

impl Default for BisectingKMeans {
    fn default() -> Self {
        Self {
            n_clusters: 8,
            strategy: BisectingStrategy::default(),
            init: CentroidInit::Random,
            seed: 0,
            n_init: 1,
            max_iter: 300,
            tol: 1e-4,
        }
    }
}

#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
enum Node {
    Split(usize),
    Leaf(usize),
}

/// One decision in a fitted hierarchy. Row 0 of `centers` routes to node
/// `left`, row 1 to `left + 1`. Descendants retain their original split centers.
pub enum BisectingNode<'a> {
    Split {
        left: usize,
        centers: ndarray::ArrayView2<'a, f64>,
    },
    Leaf(usize),
}

/// `predict` descends the tree. `leaves.predict` instead considers every
/// final center at once. Transform and score use the flat list of centers.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct BisectingClusters {
    pub leaves: Clusters,
    nodes: Vec<Node>,
    children: Matrix,
}

#[cfg(feature = "serde")]
mod checkpoint;

impl std::ops::Deref for BisectingClusters {
    type Target = Clusters;
    fn deref(&self) -> &Clusters {
        &self.leaves
    }
}

struct Leaf {
    node: usize,
    ids: Vec<usize>,
    inertia: f64,
}

impl BisectingKMeans {
    pub fn new(n_clusters: usize) -> Self {
        Self {
            n_clusters,
            ..Self::default()
        }
    }
    pub fn fit<'a>(&self, x: impl Into<Features<'a>>) -> Result<BisectingClusters> {
        self.train(Batch::new(x.into(), None)?, false)
    }
    pub fn fit_with_sample_weight<'a>(
        &self,
        x: impl Into<Features<'a>>,
        w: &Vector,
    ) -> Result<BisectingClusters> {
        self.train(Batch::new(x.into(), Some(w))?, false)
    }
    /// Round each candidate split to float32 before assigning rows, choosing
    /// a restart and computing inertia. Lloyd iterations still use float64.
    pub fn fit_f32_centers<'a>(
        &self,
        x: impl Into<Features<'a>>,
        weights: Option<&Vector>,
    ) -> Result<BisectingClusters> {
        self.train(Batch::new(x.into(), weights)?, true)
    }
    fn train(&self, data: Batch<'_>, single: bool) -> Result<BisectingClusters> {
        let (n, p) = data.x.shape();
        let k = self.n_clusters;
        if k == 0
            || k > n
            || self.n_init == 0
            || self.max_iter == 0
            || !self.tol.is_finite()
            || self.tol < 0.
            || matches!(self.init, CentroidInit::Centers(_))
            || k.checked_mul(p)
                .is_none_or(|size| size > isize::MAX as usize / (2 * size_of::<f64>()))
        {
            return Err(
                "expected 1..=n_samples clusters, positive iteration counts, nonnegative tol and random or k-means++ seeds",
            );
        }
        let mut rng = Mt19937::new(self.seed);
        let mut nodes = vec![Node::Leaf(0)];
        // Node zero is the root and has no parent. Every other node's
        // centroid occupies row node_id - 1, even if later split again.
        let mut children = Matrix::zeros((2 * (k - 1), p));
        let mut active = vec![Leaf {
            node: 0,
            ids: (0..n).collect(),
            inertia: 0.,
        }];
        let mut iterations = 0;
        for _ in 1..k {
            // Keep left-to-right leaf order for deterministic equal scores.
            let score = |leaf: &Leaf| match self.strategy {
                BisectingStrategy::BiggestInertia => leaf.inertia,
                BisectingStrategy::LargestCluster => leaf.ids.len() as f64,
            };
            let index = active
                .iter()
                .enumerate()
                .rev()
                .filter(|(_, l)| l.ids.len() >= 2)
                .max_by(|(_, a), (_, b)| score(a).total_cmp(&score(b)))
                .unwrap()
                .0;
            let parent = active.remove(index);
            let batch = data.subset(&parent.ids, false);
            let mut best = None;
            let mut loss = f64::INFINITY;
            for _ in 0..self.n_init {
                let initial = batch.initialize(&self.init, 2, &mut rng)?;
                let (mut centers, mut assigned, steps) =
                    batch.lloyd(initial, self.max_iter, self.tol)?;
                if single {
                    round_centers(&mut centers)?;
                    assigned = batch.assign(&centers)?;
                }
                if assigned.inertia < loss * (1. - 1e-6) {
                    loss = assigned.inertia;
                    best = Some((centers, assigned, steps));
                }
            }
            let (centers, assigned, steps) = best.ok_or("no valid split")?;
            iterations += steps;
            let left = nodes.len();
            nodes[parent.node] = Node::Split(left);
            let mut pair = [0, 1].map(|side| {
                nodes.push(Node::Leaf(0));
                children.row_mut(left + side - 1).assign(&centers.row(side));
                Leaf {
                    node: left + side,
                    ids: vec![],
                    inertia: 0.,
                }
            });
            for (id, (side, d)) in parent.ids.into_iter().zip(assigned.rows) {
                pair[side].ids.push(id);
                pair[side].inertia += data.weight(id) * d;
            }
            active.splice(index..index, pair);
        }
        let mut centers = Matrix::zeros((k, p));
        let mut labels = Labels::zeros(n);
        let mut inertia = 0.;
        if k == 1 {
            // The unsplit root is the feature mean, as in scikit-learn.
            for i in 0..n {
                data.x.visit(i, |j, v| centers[[0, j]] += v / n as f64);
            }
            if single {
                round_centers(&mut centers)?;
            }
            inertia = data.assign(&centers)?.inertia;
        } else {
            for (label, leaf) in active.into_iter().enumerate() {
                nodes[leaf.node] = Node::Leaf(label);
                centers.row_mut(label).assign(&children.row(leaf.node - 1));
                for id in leaf.ids {
                    labels[id] = label;
                }
                inertia += leaf.inertia;
            }
        }
        if !inertia.is_finite() {
            return Err("inertia overflow; rescale X or weights");
        }
        Ok(BisectingClusters {
            leaves: Clusters {
                centers,
                labels,
                inertia,
                iterations,
            },
            children,
            nodes,
        })
    }
}

fn round_centers(centers: &mut Matrix) -> Result<()> {
    centers.mapv_inplace(|v| f64::from(v as f32));
    if centers.iter().any(|v| !v.is_finite()) {
        return Err("bisecting centers exceed float32 range");
    }
    Ok(())
}

impl BisectingClusters {
    /// Walk the hierarchy in creation order, with the root at index zero.
    pub fn hierarchy(&self) -> impl ExactSizeIterator<Item = BisectingNode<'_>> {
        self.nodes.iter().map(|node| match *node {
            Node::Leaf(id) => BisectingNode::Leaf(id),
            Node::Split(left) => BisectingNode::Split {
                left,
                centers: self.children.slice(ndarray::s![left - 1..=left, ..]),
            },
        })
    }

    /// Choose the nearer child at each split. Ties go to the left.
    pub fn predict<'a>(&self, x: impl Into<Features<'a>>) -> Result<Labels> {
        let x = x.into();
        if self.nodes.len() == 1 {
            return self.leaves.predict(x);
        }
        x.validate(|_| true)?;
        let metric = Distances::new(x, &self.children)?;
        let ids = (0..x.shape().0)
            .into_par_iter()
            .with_min_len(512)
            .map(|i| {
                let mut node = 0;
                loop {
                    match self.nodes[node] {
                        Node::Leaf(label) => return Ok(label),
                        Node::Split(left) => {
                            let a = metric.squared(i, left - 1);
                            let b = metric.squared(i, left);
                            if !a.min(b).is_finite() {
                                return Err("distance overflow; rescale X");
                            }
                            node = left + usize::from(b < a);
                        }
                    }
                }
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Labels::from_vec(ids))
    }
}
