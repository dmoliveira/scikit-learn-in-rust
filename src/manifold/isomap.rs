//! Isomap embeds shortest paths on a symmetric neighborhood graph.
use super::{DistanceMetric, scaling::principal};
use crate::{
    Axis, Matrix, Result, Vector, check,
    cluster::Distances,
    csr::Features,
    metrics::pairwise::Basis,
    neighbors::{Graph, finish_neighbors, push_neighbor},
};
use rayon::prelude::*;
use std::{cmp::Reverse, collections::BinaryHeap};

#[derive(Clone, Copy, Debug)]
pub enum IsomapNeighbors {
    Count(usize),
    Radius(f64),
}

impl IsomapNeighbors {
    fn limits(self, n: usize) -> Result<(usize, f64)> {
        match self {
            Self::Count(k) if k > 0 && k < n => Ok((k, f64::INFINITY)),
            Self::Radius(r) if r.is_finite() && r >= 0. && n > 1 => Ok((n - 1, r)),
            _ => Err("expected 1 <= n_neighbors < n_samples or a nonnegative radius"),
        }
    }
}

/// Estimate geodesic distances on a sparse graph, then apply classical scaling.
#[derive(Clone, Copy, Debug)]
pub struct Isomap {
    pub n_components: usize,
    pub neighbors: IsomapNeighbors,
    pub metric: DistanceMetric,
}

impl Default for Isomap {
    fn default() -> Self {
        Self {
            n_components: 2,
            neighbors: IsomapNeighbors::Count(5),
            metric: DistanceMetric::Euclidean,
        }
    }
}

pub struct IsomapProjection {
    pub embedding: Matrix,
    pub eigenvalues: Vector,
    /// Pairwise shortest paths between training rows.
    pub dist_matrix: Matrix,
    /// Number of connected components before bridging disconnected pairs.
    pub n_connected_components: usize,
    train: Basis,
    config: Isomap,
    coef: Matrix,
    offset: Vector,
    error: f64,
}

// Symmetrize by the union of the directed edges. A zero-distance edge
// between duplicate rows still connects the two vertices.
fn connect(d: &Distances<'_>, graph: &mut Graph) -> Result<usize> {
    let counts: Vec<_> = graph.iter().map(Vec::len).collect();
    for (i, count) in counts.into_iter().enumerate() {
        for e in 0..count {
            let (j, weight) = graph[i][e];
            graph[j].push((i, weight));
        }
    }
    for row in graph.iter_mut() {
        row.sort_unstable_by_key(|&(j, _)| j);
        row.dedup_by_key(|e| e.0);
    }
    let mut seen = vec![false; graph.len()];
    let mut parts: Vec<Vec<usize>> = vec![];
    for start in 0..graph.len() {
        if seen[start] {
            continue;
        }
        let mut stack = vec![start];
        let mut part = vec![];
        seen[start] = true;
        while let Some(i) = stack.pop() {
            part.push(i);
            for &(j, _) in &graph[i] {
                if !seen[j] {
                    seen[j] = true;
                    stack.push(j);
                }
            }
        }
        part.sort_unstable();
        parts.push(part);
    }
    // Complete each pair of original components at its closest endpoints.
    for (a, left) in parts.iter().enumerate() {
        for right in &parts[..a] {
            let mut best = (f64::INFINITY, 0, 0);
            for &i in left {
                for &j in right {
                    let w = d.get(i, j)?;
                    if w < best.0 {
                        best = (w, i, j);
                    }
                }
            }
            let (w, i, j) = best;
            graph[i].push((j, w));
            graph[j].push((i, w));
        }
    }
    Ok(parts.len())
}

/// Shortest-path solver for the connected, symmetrized training graph.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum IsomapPathMethod {
    /// Use Floyd-Warshall when at least one quarter of matrix entries are edges.
    #[default]
    Auto,
    /// One heap search per source, parallelized across sources.
    Dijkstra,
    /// Dense all-pairs relaxation with one row of scratch storage.
    FloydWarshall,
}

fn shortest_paths(graph: &Graph, method: IsomapPathMethod) -> Result<Matrix> {
    let n = graph.len();
    let mut paths = Matrix::from_elem((n, n), f64::INFINITY);
    let dense = method == IsomapPathMethod::FloydWarshall
        || (method == IsomapPathMethod::Auto
            && graph.iter().map(Vec::len).sum::<usize>() >= paths.len().div_ceil(4));
    if dense {
        for (i, edges) in graph.iter().enumerate() {
            paths[[i, i]] = 0.;
            for &(j, distance) in edges {
                paths[[i, j]] = distance;
            }
        }
        let mut pivot = Vector::zeros(n);
        for k in 0..n {
            pivot.assign(&paths.row(k));
            for mut row in paths.rows_mut() {
                let via = row[k];
                if via.is_finite() {
                    row.zip_mut_with(&pivot, |cost, &tail| *cost = cost.min(via + tail));
                }
            }
        }
        check(&paths, n)?;
        return Ok(paths);
    }
    // Nonnegative distances sort by IEEE bits.
    paths
        .axis_iter_mut(Axis(0))
        .into_par_iter()
        .enumerate()
        .for_each_init(BinaryHeap::new, |queue, (source, mut row)| {
            row[source] = 0.;
            queue.push(Reverse((0_u64, source)));
            while let Some(Reverse((bits, i))) = queue.pop() {
                let cost = f64::from_bits(bits);
                if cost > row[i] {
                    continue;
                }
                for &(j, d) in &graph[i] {
                    let alt = cost + d;
                    if alt < row[j] {
                        row[j] = alt;
                        queue.push(Reverse((alt.to_bits(), j)));
                    }
                }
            }
        });
    check(&paths, n)?;
    Ok(paths)
}

impl Isomap {
    pub fn new(n_components: usize) -> Self {
        Self {
            n_components,
            ..Self::default()
        }
    }
    pub fn fit_transform<'a>(&self, x: impl Into<Features<'a>>) -> Result<Matrix> {
        Ok(self.fit(x)?.embedding)
    }
    pub fn fit<'a>(&self, x: impl Into<Features<'a>>) -> Result<IsomapProjection> {
        self.fit_with_path_method(x, IsomapPathMethod::Dijkstra)
    }
    /// Fit with an explicit training path solver. Queries use the same
    /// neighbor attachment rule for every solver.
    pub fn fit_with_path_method<'a>(
        &self,
        x: impl Into<Features<'a>>,
        method: IsomapPathMethod,
    ) -> Result<IsomapProjection> {
        self.fit_graph(x.into(), false, method)
    }

    /// Round shortest paths to float32 before centering, then round the
    /// retained coordinates and eigenvalues before building the query map.
    /// Graph searches, eigensolving and query products use float64.
    pub fn fit_f32_graph<'a>(&self, x: impl Into<Features<'a>>) -> Result<IsomapProjection> {
        self.fit_f32_graph_with_path_method(x, IsomapPathMethod::Dijkstra)
    }
    /// Choose the path solver before rounding the fitted graph to float32.
    pub fn fit_f32_graph_with_path_method<'a>(
        &self,
        x: impl Into<Features<'a>>,
        method: IsomapPathMethod,
    ) -> Result<IsomapProjection> {
        self.fit_graph(x.into(), true, method)
    }

    fn fit_graph(
        &self,
        x: Features<'_>,
        single: bool,
        method: IsomapPathMethod,
    ) -> Result<IsomapProjection> {
        let n = x.shape().0;
        let (k, r) = self.neighbors.limits(n)?;
        if !(1..=n).contains(&self.n_components) {
            return Err("invalid embedding dimension");
        }
        let d = Distances::new(x, self.metric)?;
        let mut graph = d.graph(k, r)?;
        let n_connected_components = connect(&d, &mut graph)?;
        let mut dist_matrix = shortest_paths(&graph, method)?;
        drop(graph);
        if single {
            dist_matrix.mapv_inplace(|v| f64::from(v as f32));
            check(&dist_matrix, n)?;
        }
        let mut map = principal(&dist_matrix, self.n_components)?;
        let largest = map.values[0];
        if largest < 0. || map.values[self.n_components - 1] < -1e-10_f64.max(largest * 1e-5) {
            return Err("negative eigenvalue in selected Isomap modes; reduce n_components");
        }
        if single {
            for (mut col, value) in map.z.columns_mut().into_iter().zip(&mut map.values) {
                *value = f64::from(*value as f32);
                if !value.is_finite() {
                    return Err("Isomap eigenvalue exceeds float32 range");
                }
                if *value == 0. {
                    col.fill(0.);
                } else {
                    col.mapv_inplace(|v| f64::from(v as f32));
                }
            }
        }
        // The cross-kernel projection is K_new H V Λ^(-1/2) minus a fixed
        // training offset. Absorb H into the coefficients once, at fit time.
        let mut coef = map.z.clone();
        for (mut col, &v) in coef.columns_mut().into_iter().zip(&map.values) {
            if v > 0. {
                col /= v;
            } else {
                col.fill(0.);
            }
        }
        coef -= &coef.mean_axis(Axis(0)).unwrap();
        let offset = map.center.column_mean().dot(&coef);
        let train = if self.metric == DistanceMetric::Precomputed {
            Basis::Precomputed(n)
        } else {
            Basis::select(x, None)?
        };
        Ok(IsomapProjection {
            embedding: map.z,
            eigenvalues: map.values,
            dist_matrix,
            n_connected_components,
            train,
            config: *self,
            coef,
            offset,
            error: map.residual / n as f64,
        })
    }
}

impl IsomapProjection {
    /// Frobenius norm of discarded centered kernel modes per training sample.
    pub fn reconstruction_error(&self) -> f64 {
        self.error
    }

    /// Attach queries individually to the training graph. Paths never use
    /// another query as a shortcut. Only one distance row is needed per worker.
    pub fn transform<'a>(&self, x: impl Into<Features<'a>>) -> Result<Matrix> {
        let x = x.into();
        let n = self.dist_matrix.nrows();
        let metric = self.config.metric;
        let (mut k, r) = self.config.neighbors.limits(n)?;
        if r.is_finite() {
            k = n;
        }
        let pair = if let Some(train) = self.train.view() {
            if x.shape().1 != train.shape().1 {
                return Err("number of features changed");
            }
            Some((Distances::new(x, metric)?, Distances::new(train, metric)?))
        } else {
            x.validate(|&v| v >= 0.)?;
            if x.shape().1 != n || !matches!(x, Features::Dense(_)) {
                return Err("expected one dense distance per training row");
            }
            None
        };
        let mut out = Matrix::zeros((x.shape().0, self.coef.ncols()));
        out.axis_iter_mut(Axis(0))
            .into_par_iter()
            .enumerate()
            .try_for_each_init(
                || (Vec::new(), Vector::zeros(n)),
                |(edges, paths), (i, mut row)| {
                    edges.clear();
                    let mut cutoff = r;
                    for j in 0..n {
                        let d = match (&pair, x) {
                            (Some((query, train)), _) => query.cross(i, train, j)?,
                            (None, Features::Dense(a)) => a[[i, j]],
                            _ => unreachable!(),
                        };
                        if d <= cutoff
                            && let Some(c) = push_neighbor(edges, (j, d), k)
                        {
                            cutoff = c;
                        }
                    }
                    if edges.is_empty() {
                        return Err("no training neighbors within query radius");
                    }
                    finish_neighbors(edges, k);
                    paths.fill(f64::INFINITY);
                    for &(j, d) in edges.iter() {
                        for (p, &w) in paths.iter_mut().zip(self.dist_matrix.row(j)) {
                            *p = p.min(d + w);
                        }
                    }
                    paths.mapv_inplace(|v| -0.5 * v * v);
                    row.assign(&(paths.dot(&self.coef) - &self.offset));
                    Ok(())
                },
            )?;
        check(&out, self.coef.ncols())?;
        Ok(out)
    }
}
