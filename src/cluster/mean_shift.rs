//! Flat-kernel mean shift. Each worker follows one seed, retaining only
//! its current neighborhood. Bandwidth estimation also avoids an n×n graph.
use crate::{
    Array1, Axis, Labels, Matrix, Result, Vector, check, euclidean,
    mt19937::Mt19937,
    neighbors::{Index, NearestNeighbors},
};
use rayon::prelude::*;
use std::collections::HashMap;

/// Average distance to neighbor floor(quantile × n), including the query
/// itself. `n_samples` draws a seeded subset without replacement.
pub fn estimate_bandwidth(
    x: &Matrix,
    quantile: f64,
    n_samples: Option<usize>,
    seed: u32,
) -> Result<f64> {
    check(x, x.ncols())?;
    if n_samples == Some(0) || !(0. ..=1.).contains(&quantile) {
        return Err("expected quantile in [0, 1] and positive sample size");
    }
    let sample = match n_samples {
        None => x.clone(),
        Some(n) => x.select(
            Axis(0),
            &Mt19937::new(seed).permutation(x.nrows())[..n.min(x.nrows())],
        ),
    };
    bandwidth(&NearestNeighbors::new().fit_owned(sample)?, quantile)
}

fn bandwidth(index: &Index, quantile: f64) -> Result<f64> {
    let n = index.n_samples_fit();
    let k = ((n as f64 * quantile) as usize).max(1);
    if k == 1 {
        return Ok(0.);
    }
    let distances = index.map(Some(&index.train), (k, f64::INFINITY), |edges| {
        Ok(edges[k - 1].1)
    })?;
    let mean = distances.iter().sum::<f64>() / n as f64;
    if !mean.is_finite() {
        return Err("bandwidth overflow; rescale X");
    }
    Ok(mean)
}

/// Grid centers of sufficiently populated bins, in first appearance order.
pub fn get_bin_seeds(x: &Matrix, size: f64, min_bin_freq: usize) -> Result<Matrix> {
    check(x, x.ncols())?;
    if !size.is_finite() || size < 0. || min_bin_freq == 0 {
        return Err("expected finite nonnegative bin size and positive bin frequency");
    }
    if size == 0. {
        return Ok(x.clone());
    }
    let mut bins = HashMap::new();
    let mut cells = vec![];
    for row in x.rows() {
        let key: Vec<u64> = row
            .iter()
            .map(|&v| ((v / size).round_ties_even() + 0.).to_bits())
            .collect();
        let &mut id = bins.entry(key).or_insert_with(|| {
            cells.push((row, 0));
            cells.len() - 1
        });
        cells[id].1 += 1;
    }
    cells.retain(|&(_, count)| count >= min_bin_freq);
    if cells.len() == x.nrows() {
        return Ok(x.clone());
    }
    if cells.is_empty() {
        return Err("no bin meets min_bin_freq");
    }
    let seeds = Matrix::from_shape_fn((cells.len(), x.ncols()), |(i, j)| {
        (cells[i].0[j] / size).round_ties_even() * size
    });
    check(&seeds, x.ncols())?;
    Ok(seeds)
}

#[derive(Debug, Clone)]
pub struct MeanShift {
    /// `None` estimates the bandwidth using quantile 0.3.
    pub bandwidth: Option<f64>,
    pub seeds: Option<Matrix>,
    pub bin_seeding: bool,
    pub min_bin_freq: usize,
    pub cluster_all: bool,
    pub max_iter: usize,
}

impl Default for MeanShift {
    fn default() -> Self {
        Self {
            bandwidth: None,
            seeds: None,
            bin_seeding: false,
            min_bin_freq: 1,
            cluster_all: true,
            max_iter: 300,
        }
    }
}

pub struct MeanShiftClusters {
    index: Index,
    /// With `cluster_all=false`, training rows outside every mode's bandwidth are -1.
    pub labels: Array1<isize>,
    pub bandwidth: f64,
    pub iterations: usize,
}

impl MeanShiftClusters {
    pub fn centers(&self) -> &Matrix {
        &self.index.train
    }
    /// New points always go to the nearest mode, even beyond the bandwidth.
    pub fn predict(&self, x: &Matrix) -> Result<Labels> {
        Ok(Labels::from_vec(self.index.map(
            Some(x),
            (1, f64::INFINITY),
            |row| Ok(row[0].0),
        )?))
    }
}

struct Mode {
    point: Vector,
    mass: usize,
    steps: usize,
}

impl MeanShift {
    pub fn new(bandwidth: f64) -> Self {
        Self {
            bandwidth: Some(bandwidth),
            ..Self::default()
        }
    }
    pub fn fit(&self, x: &Matrix) -> Result<MeanShiftClusters> {
        self.fit_owned(x.clone())
    }
    pub fn fit_owned(&self, x: Matrix) -> Result<MeanShiftClusters> {
        if self.min_bin_freq == 0 || self.bandwidth.is_some_and(|h| !h.is_finite() || h <= 0.) {
            return Err("expected positive bandwidth and min_bin_freq");
        }
        let index = NearestNeighbors::new().fit_owned(x)?;
        let h = match self.bandwidth {
            Some(h) => h,
            None => bandwidth(&index, 0.3)?,
        };
        let x = &index.train;
        let grid;
        let seeds = match &self.seeds {
            Some(s) => {
                check(s, x.ncols())?;
                s
            }
            None if self.bin_seeding => {
                grid = get_bin_seeds(x, h, self.min_bin_freq)?;
                &grid
            }
            None => x,
        };
        let mut modes = seeds
            .axis_iter(Axis(0))
            .into_par_iter()
            .map_init(Vec::new, |edges, seed| {
                let mut point = seed.to_owned();
                let mut next = Vector::zeros(x.ncols());
                let mut steps = 0;
                loop {
                    index.within(point.view(), h, edges)?;
                    // Copies of the seed cannot move it. Even summing three
                    // copies of 0.1 and dividing can otherwise lose a mode
                    // when automatic bandwidth is zero.
                    if edges.is_empty() || edges.iter().all(|&(_, d)| d == 0.) {
                        break;
                    }
                    // A fixed order yields exactly the same mean for identical
                    // neighborhoods regardless of the seed's search path.
                    edges.sort_unstable_by_key(|v| v.0);
                    next.fill(0.);
                    for &(id, _) in edges.iter() {
                        next += &x.row(id);
                    }
                    next /= edges.len() as f64;
                    if next.iter().any(|v| !v.is_finite()) {
                        return Err("mean overflow; rescale X");
                    }
                    std::mem::swap(&mut point, &mut next);
                    if steps == self.max_iter || euclidean(point.view(), next.view()) <= 1e-3 * h {
                        break;
                    }
                    steps += 1;
                }
                Ok(Mode {
                    point,
                    mass: edges.len(),
                    steps,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let iterations = modes.iter().map(|m| m.steps).max().unwrap();
        modes.retain(|m| m.mass > 0);
        if modes.is_empty() {
            return Err("no samples within bandwidth of any seed");
        }
        // Prefer denser modes. Reverse lexicographic order resolves equal counts.
        modes.sort_unstable_by(|a, b| {
            b.mass
                .cmp(&a.mass)
                .then_with(|| b.point.iter().partial_cmp(a.point.iter()).unwrap())
        });
        modes.dedup_by(|a, b| a.point == b.point);
        let candidates = NearestNeighbors::new()
            .fit_owned(Matrix::from_shape_fn((modes.len(), x.ncols()), |(i, j)| {
                modes[i].point[j]
            }))?;
        let mut keep = vec![];
        let mut covered = vec![false; modes.len()];
        let mut edges = vec![];
        for (i, point) in candidates.train.rows().into_iter().enumerate() {
            if covered[i] {
                continue;
            }
            keep.push(i);
            candidates.within(point, h, &mut edges)?;
            for &(id, _) in &edges {
                covered[id] = true;
            }
        }
        let centers = NearestNeighbors::new().fit_owned(candidates.train.select(Axis(0), &keep))?;
        let labels = centers.map(Some(x), (1, f64::INFINITY), |row| {
            let (id, d) = row[0];
            Ok(if self.cluster_all || d <= h {
                id as isize
            } else {
                -1
            })
        })?;
        Ok(MeanShiftClusters {
            index: centers,
            labels: Array1::from_vec(labels),
            bandwidth: h,
            iterations,
        })
    }
}
