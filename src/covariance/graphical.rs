//! Block coordinate descent for sparse inverse covariance estimation.
use super::{FittedCovariance, Precision, inverse};
use crate::{
    Axis, Matrix, Result, Vector, check,
    folds::{Partition, Plan},
    model_selection::Split,
    reduction::fold_mean,
};
use nalgebra::DMatrix;
use ndarray::{ArrayView1, ArrayView2, linalg::general_mat_mul, s};
use rayon::prelude::*;
use std::ops::{Deref, Range};

/// Penalize off-diagonal entries of the precision, leaving variances free.
#[derive(Clone, Copy, Debug)]
pub struct GraphicalLasso {
    pub alpha: f64,
    pub tol: f64,
    pub enet_tol: f64,
    pub max_iter: usize,
    pub assume_centered: bool,
}

impl Default for GraphicalLasso {
    fn default() -> Self {
        Self {
            alpha: 0.01,
            tol: 1e-4,
            enet_tol: 1e-4,
            max_iter: 100,
            assume_centered: false,
        }
    }
}

pub struct GraphicalFit {
    pub model: FittedCovariance,
    /// Shifted penalized negative log likelihood and signed dual gap per sweep.
    pub costs: Vec<(f64, f64)>,
    pub n_iter: usize,
    pub converged: bool,
}

impl Deref for GraphicalFit {
    type Target = FittedCovariance;
    fn deref(&self) -> &Self::Target {
        &self.model
    }
}

// Training folds consist of up to two disjoint slices. Avoid a copy of
// the dataset for each solver running in parallel.
fn empirical(parts: &[ArrayView2<'_, f64>], centered: bool) -> (Vector, Matrix) {
    let p = parts[0].ncols();
    let n = parts.iter().map(|x| x.nrows()).sum::<usize>() as f64;
    let mut location = Vector::zeros(p);
    if !centered {
        for part in parts {
            location += &part.sum_axis(Axis(0));
        }
        location /= n;
    }
    let mut covariance = Matrix::zeros((p, p));
    for part in parts {
        for chunk in part.axis_chunks_iter(Axis(0), (524288 / p).clamp(1, 4096)) {
            let z = &chunk - &location;
            general_mat_mul(1. / n, &z.t(), &z, 1., &mut covariance);
        }
    }
    (location, covariance)
}

// Gather at most one centered block per worker. Copying the whole training
// window would multiply the data size by the number of simultaneous folds.
fn indexed_empirical(x: &Matrix, rows: &[usize]) -> (Vector, Matrix) {
    let p = x.ncols();
    let n = rows.len() as f64;
    let mut mean = Vector::zeros(p);
    for &i in rows {
        mean += &x.row(i);
    }
    mean /= n;
    let mut covariance = Matrix::zeros((p, p));
    let size = (524288 / p).clamp(1, 4096).min(rows.len());
    let mut block = Matrix::zeros((size, p));
    for ids in rows.chunks(size) {
        let mut z = block.slice_mut(s![..ids.len(), ..]);
        for (&i, mut row) in ids.iter().zip(z.rows_mut()) {
            row.assign(&x.row(i));
            row -= &mean;
        }
        general_mat_mul(1. / n, &z.t(), &z, 1., &mut covariance);
    }
    (mean, covariance)
}

fn trace_product(a: &Matrix, b: &Matrix) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

fn logdet(p: &Matrix) -> Option<f64> {
    let a = DMatrix::from_fn(p.nrows(), p.ncols(), |i, j| p[[i, j]]);
    a.cholesky().map(|c| c.ln_determinant())
}

impl GraphicalLasso {
    pub fn new(alpha: f64) -> Self {
        Self {
            alpha,
            ..Self::default()
        }
    }

    pub fn fit(&self, x: &Matrix) -> Result<GraphicalFit> {
        check(x, x.ncols())?;
        let (location, cov) = empirical(&[x.view()], self.assume_centered);
        self.solve(location, &cov, None)
    }

    /// Estimate a precision matrix from a precomputed covariance with zero location.
    pub fn fit_covariance(&self, cov: &Matrix) -> Result<GraphicalFit> {
        self.solve(Vector::zeros(cov.ncols()), cov, None)
    }

    // Solve one lasso with Gram matrix W[-i,-i]. Keeping beta[i] zero
    // avoids constructing p submatrices per outer sweep.
    fn column(&self, i: usize, s: &Matrix, w: &mut Matrix, theta: &mut Matrix) -> Result<()> {
        let p = s.nrows();
        let mut beta = &theta.row(i) / -theta[[i, i]];
        beta[i] = 0.;
        let mut product = w.dot(&beta);
        for _ in 0..self.max_iter.max(20) {
            let (mut change, mut scale) = (0.0_f64, 0.0_f64);
            for j in 0..p {
                if j == i {
                    continue;
                }
                let old = beta[j];
                let raw = s[[i, j]] - product[j] + old * w[[j, j]];
                let next = raw.signum() * (raw.abs() - self.alpha).max(0.) / w[[j, j]];
                if old != next {
                    product.scaled_add(next - old, &w.row(j));
                    beta[j] = next;
                    change = change.max((next - old).abs());
                }
                scale = scale.max(next.abs());
            }
            if change <= self.enet_tol * scale {
                break;
            }
        }
        // Schur complement before replacing this covariance column.
        let variance = w[[i, i]] - w.row(i).dot(&beta);
        if !variance.is_finite() || variance <= 0. {
            return Err("ill-conditioned graphical lasso; rescale or increase alpha");
        }
        theta[[i, i]] = variance.recip();
        for j in 0..p {
            if j != i {
                theta[[i, j]] = -beta[j] / variance;
                theta[[j, i]] = theta[[i, j]];
                w[[i, j]] = product[j];
                w[[j, i]] = product[j];
            }
        }
        Ok(())
    }

    fn solve(&self, location: Vector, s: &Matrix, warm: Option<&Matrix>) -> Result<GraphicalFit> {
        let p = s.nrows();
        check(s, p)?;
        if p < 2
            || s.diag().iter().any(|v| *v <= 0.)
            || s.indexed_iter()
                .any(|((i, j), v)| (*v - s[[j, i]]).abs() > 1e-10 * (1. + v.abs()))
        {
            return Err("expected a symmetric covariance with at least two positive variances");
        }
        if self.max_iter == 0
            || [self.alpha, self.tol, self.enet_tol]
                .iter()
                .any(|a| !a.is_finite() || *a < 0.)
        {
            return Err("invalid graphical lasso settings");
        }
        let mut w = warm.unwrap_or(s).clone();
        if self.alpha > 0. {
            w *= 0.95;
            w.diag_mut().assign(&s.diag());
        }
        let mut precision = inverse(&w)?;
        if !precision.logdet.is_finite() {
            return Err("singular initial covariance");
        }
        let mut costs = Vec::new();
        let mut converged = false;
        for _ in 0..self.max_iter {
            if self.alpha > 0. {
                for i in 0..p {
                    self.column(i, s, &mut w, &mut precision.matrix)?;
                }
                precision.logdet = logdet(&precision.matrix).unwrap_or(f64::NEG_INFINITY);
            }
            let theta = &precision.matrix;
            let offdiag: f64 = theta
                .indexed_iter()
                .filter(|((i, j), _)| i != j)
                .map(|(_, v)| v.abs())
                .sum();
            let penalized = trace_product(s, theta) + self.alpha * offdiag;
            let gap = penalized - p as f64;
            let cost = penalized - precision.logdet + 2. * (p as f64) * std::f64::consts::TAU.ln();
            costs.push((cost, gap));
            if cost.is_finite() && (gap.abs() <= self.tol || self.alpha == 0.) {
                // A small scalar gap can hide errors on inactive edges.
                // Check the inverse residual before accepting the sweep.
                let tolerance = self.tol.max(p as f64 * f64::EPSILON);
                if self.alpha == 0.
                    || w.dot(theta)
                        .indexed_iter()
                        .all(|((i, j), v)| (v - f64::from(i == j)).abs() <= tolerance)
                {
                    converged = true;
                    break;
                }
            }
        }
        if !costs.last().unwrap().0.is_finite() {
            return Err("graphical lasso lost positive definiteness");
        }
        let n_iter = if self.alpha == 0. { 0 } else { costs.len() };
        let model = FittedCovariance {
            location,
            covariance: w,
            precision: Some(precision),
            shrinkage: 0.,
        };
        Ok(GraphicalFit {
            model,
            costs,
            n_iter,
            converged,
        })
    }
}

#[derive(Clone, Debug)]
pub enum AlphaGrid {
    Fixed(Vec<f64>),
    Refine { count: usize, rounds: usize },
}

/// Select alpha by held-out Gaussian likelihood on K-fold or explicit splits.
#[derive(Clone, Debug)]
pub struct GraphicalLassoCV {
    pub alphas: AlphaGrid,
    pub cv: usize,
    pub solver: GraphicalLasso,
}

impl Default for GraphicalLassoCV {
    fn default() -> Self {
        Self {
            alphas: AlphaGrid::Refine {
                count: 4,
                rounds: 4,
            },
            cv: 5,
            solver: GraphicalLasso::default(),
        }
    }
}

pub struct GraphicalSelection {
    pub fit: GraphicalFit,
    pub alpha: f64,
    /// Descending positive candidates, then the empirical baseline (not selectable).
    pub alphas: Vector,
    /// One row per alpha, one column per held-out fold.
    pub scores: Matrix,
}

impl Deref for GraphicalSelection {
    type Target = GraphicalFit;
    fn deref(&self) -> &Self::Target {
        &self.fit
    }
}

fn score_mean(row: ArrayView1<'_, f64>) -> f64 {
    // Do not compensate infinities: a failed solve contributes -inf,
    // which remains visible in the report and ineligible for selection.
    if row.iter().all(|v| v.is_finite()) {
        fold_mean(row)
    } else {
        row.iter().filter(|v| !v.is_finite()).sum()
    }
}

impl GraphicalSelection {
    /// Fold means using the same reduction as selection, including the
    /// empirical comparison in the last row.
    pub fn mean_scores(&self) -> Vector {
        self.scores.map_axis(Axis(1), score_mean)
    }
}

fn likelihood(test: &Matrix, theta: &Precision) -> f64 {
    let constant = test.ncols() as f64 * std::f64::consts::TAU.ln();
    let trace = trace_product(test, &theta.matrix);
    if trace.is_finite() {
        return 0.5 * (theta.logdet - trace - constant);
    }
    // The half trace can fit even if the full trace or an individual
    // product overflows. Halve the larger factor to protect tiny inputs.
    let half_trace: f64 = test
        .iter()
        .zip(&theta.matrix)
        .map(|(&a, &b)| {
            if a.abs() >= b.abs() {
                (0.5 * a) * b
            } else {
                a * (0.5 * b)
            }
        })
        .sum();
    0.5 * (theta.logdet - constant) - half_trace
}

fn center_penalty(delta: &Vector, theta: &Matrix) -> f64 {
    let distance = delta.dot(&theta.dot(delta));
    if distance.is_finite() {
        0.5 * distance
    } else {
        delta.dot(&theta.dot(&(0.5 * delta)))
    }
}

fn grid(hi: f64, lo: f64, count: usize, interior: bool) -> Vec<f64> {
    // Extending the low end by two decades can round it to zero.
    // Repeated positive penalties are valid; zero is reserved for the
    // empirical baseline and would make the next ratio 0/0.
    let lo = lo.max(f64::from_bits(1));
    let padding = usize::from(interior);
    let steps = count - 1 + 2 * padding;
    (0..count)
        .map(|i| (hi * (lo / hi).powf((i + padding) as f64 / steps as f64)).clamp(lo, hi))
        .collect()
}

struct PathRow {
    alpha: f64,
    scores: Vector,
    mean: f64,
}

impl PathRow {
    fn new(alpha: f64, scores: Vector) -> Self {
        Self {
            alpha,
            mean: score_mean(scores.view()),
            scores,
        }
    }
}

// Sort the complete records stably: equal penalties can have different
// warm starts. Tied finite means favor the lower penalty, then the latest
// evaluation. Keep failed rows in place as potential grid boundaries.
fn select_path(path: &mut [PathRow]) -> Result<(usize, usize)> {
    path.sort_by(|a, b| b.alpha.total_cmp(&a.alpha));
    let mut best = None;
    let mut best_score = f64::NEG_INFINITY;
    let mut last_finite = 0;
    for (i, row) in path.iter().enumerate() {
        if row.mean.is_finite() {
            last_finite = i;
            if row.mean >= best_score {
                best = Some(i);
                best_score = row.mean;
            }
        }
    }
    Ok((
        best.ok_or("no alpha produced finite validation scores")?,
        last_finite,
    ))
}

fn bracket(path: &[PathRow], best: usize, last_finite: usize) -> (f64, f64) {
    let left = if best == 0 || best == last_finite {
        best
    } else {
        best - 1
    };
    let hi = path[left].alpha;
    let lo = path.get(best + 1).map_or(0.01 * hi, |row| row.alpha);
    (hi, lo)
}

impl GraphicalLassoCV {
    pub fn fit(&self, x: &Matrix) -> Result<GraphicalSelection> {
        self.select(x, None)
    }

    /// Reuse the same training and validation windows at every refinement.
    pub fn fit_with_splits(&self, x: &Matrix, splits: &[Split]) -> Result<GraphicalSelection> {
        self.select(x, Some(splits))
    }

    fn select(&self, x: &Matrix, splits: Option<&[Split]>) -> Result<GraphicalSelection> {
        let (n, p) = x.dim();
        check(x, p)?;
        if p < 2 {
            return Err("expected at least two features");
        }
        let plan = Plan::new(n, self.cv, splits)?;
        let (count, rounds) = match &self.alphas {
            AlphaGrid::Fixed(v) if !v.is_empty() && v.iter().all(|a| a.is_finite() && *a > 0.) => {
                (v.len(), 1)
            }
            AlphaGrid::Refine { count, rounds } if *count >= 2 && *rounds > 0 => (*count, *rounds),
            _ => return Err("expected positive alphas or a grid with at least two values"),
        };
        // Reserve every candidate before constructing even the first grid.
        // The dense report needs one more row and one column per fold.
        let too_large = "graphical validation path is too large";
        let rows = count
            .checked_mul(rounds)
            .and_then(|n| n.checked_add(1))
            .filter(|&n| n <= isize::MAX as usize / size_of::<f64>() / plan.count)
            .ok_or(too_large)?;
        let mut path = Vec::new();
        path.try_reserve_exact(rows - 1).map_err(|_| too_large)?;
        let (location, s) = empirical(&[x.view()], self.solver.assume_centered);
        check(&s, p)?;
        let mut alphas = if let AlphaGrid::Fixed(v) = &self.alphas {
            v.clone()
        } else {
            let hi = s
                .indexed_iter()
                .filter(|((i, j), _)| i != j)
                .map(|(_, v)| v.abs())
                .fold(0., f64::max);
            if hi == 0. {
                return Err("supply a fixed alpha grid for uncorrelated features");
            }
            grid(hi, hi * 0.01, count, false)
        };
        let folds: Vec<_> = (0..plan.count)
            .into_par_iter()
            .map(|i| {
                let ((mean, train), (test_mean, test)) = match plan.partition(i) {
                    Partition::Block(Range { start, end }) => (
                        empirical(&[x.slice(s![..start, ..]), x.slice(s![end.., ..])], false),
                        empirical(&[x.slice(s![start..end, ..])], false),
                    ),
                    Partition::Indexed(s) => (
                        indexed_empirical(x, &s.train),
                        indexed_empirical(x, &s.test),
                    ),
                };
                // The empirical reference uses training centering for held-out rows.
                let delta = &test_mean - &mean;
                let baseline = inverse(&train).map(|theta| {
                    likelihood(&test, &theta) - center_penalty(&delta, &theta.matrix)
                })?;
                Ok::<_, crate::Error>((train, test, baseline))
            })
            .collect::<Result<_>>()?;
        let mut best = 0;
        let mut cfg = self.solver;
        cfg.max_iter = (cfg.max_iter / 10).max(1);
        for round in 0..rounds {
            let scores: Vec<Vec<_>> = folds
                .par_iter()
                .map(|(train, test, _)| {
                    let mut warm = None;
                    alphas
                        .iter()
                        .map(|&alpha| {
                            let solver = GraphicalLasso { alpha, ..cfg };
                            match solver.solve(Vector::zeros(p), train, warm.as_ref()) {
                                Ok(fit) => {
                                    let score =
                                        likelihood(test, fit.model.precision.as_ref().unwrap());
                                    warm = Some(fit.model.covariance);
                                    score
                                }
                                Err(_) => f64::NEG_INFINITY,
                            }
                        })
                        .collect()
                })
                .collect();
            for (i, &alpha) in alphas.iter().enumerate() {
                let row = Vector::from_iter(scores.iter().map(|v| v[i]));
                path.push(PathRow::new(alpha, row));
            }
            let last_finite;
            (best, last_finite) = select_path(&mut path)?;
            if round + 1 < rounds {
                let (hi, lo) = bracket(&path, best, last_finite);
                alphas = grid(hi, lo, count, true);
            }
        }
        let alpha = path[best].alpha;
        let fit = GraphicalLasso {
            alpha,
            ..self.solver
        }
        .solve(location, &s, None)?;
        Ok(GraphicalSelection {
            fit,
            alpha,
            alphas: Vector::from_iter(path.iter().map(|row| row.alpha).chain([0.])),
            scores: Matrix::from_shape_fn((rows, plan.count), |(i, j)| {
                if i == path.len() {
                    folds[j].2
                } else {
                    path[i].scores[j]
                }
            }),
        })
    }
}

#[cfg(test)]
mod tests;
