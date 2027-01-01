//! Least-angle regression with a thin QR basis. Parameterize each segment
//! by the decrease in maximum absolute residual correlation. This avoids
//! dividing by the length of an equiangular vector just to multiply it back.
use super::{
    LinearModel,
    active::{Active, Design},
};
use crate::{Matrix, Result, Vector, csr::Features, mt19937::Mt19937};
use std::ops::Deref;

#[derive(Clone, Copy, Debug)]
pub struct LarsOptions {
    pub fit_intercept: bool,
    pub max_iter: usize,
    /// Restrict Lasso paths to nonnegative slopes.
    pub positive: bool,
}

impl Default for LarsOptions {
    fn default() -> Self {
        Self {
            fit_intercept: true,
            max_iter: 500,
            positive: false,
        }
    }
}

/// Least-angle regression (LAR). Slopes move together so that active
/// features lose the same amount of absolute correlation per step.
#[derive(Clone, Copy, Debug)]
pub struct Lars {
    pub n_nonzero_coefs: usize,
    pub fit_intercept: bool,
}

impl Default for Lars {
    fn default() -> Self {
        Self {
            n_nonzero_coefs: 500,
            fit_intercept: true,
        }
    }
}

/// Least-angle Lasso drops features when their coefficients cross zero.
#[derive(Clone, Copy, Debug)]
pub struct LassoLars {
    pub alpha: f64,
    pub options: LarsOptions,
}

impl Default for LassoLars {
    fn default() -> Self {
        Self {
            alpha: 1.,
            options: LarsOptions::default(),
        }
    }
}

/// A sparse representation of the solution where the direction changes.
#[derive(Debug)]
pub struct LarsKnot {
    pub active: Vec<usize>,
    pub weights: Vec<f64>,
    pub intercept: f64,
    pub residual_sum_squares: f64,
}

#[derive(Debug)]
pub struct LarsPath {
    pub model: LinearModel,
    /// Descending penalties, including the initial all-zero slopes.
    pub alphas: Vector,
    pub knots: Vec<LarsKnot>,
}

impl Deref for LarsPath {
    type Target = LinearModel;
    fn deref(&self) -> &LinearModel {
        &self.model
    }
}

impl LarsPath {
    pub fn n_iter(&self) -> usize {
        self.knots.len() - 1
    }
    pub fn active(&self) -> &[usize] {
        &self.knots.last().unwrap().active
    }
    /// Explicit features × knots array. Only allocate this for plotting.
    pub fn coefficients(&self) -> Matrix {
        let mut m = Matrix::zeros((self.coef.len(), self.knots.len()));
        for (j, k) in self.knots.iter().enumerate() {
            for (&i, &v) in k.active.iter().zip(&k.weights) {
                m[[i, j]] = v;
            }
        }
        m
    }
    /// Interpolate along the piecewise linear path, clamping outside the
    /// fitted interval to the nearest endpoint.
    pub fn model_at(&self, alpha: f64) -> Result<LinearModel> {
        if !alpha.is_finite() || alpha < 0. {
            return Err("expected finite nonnegative alpha");
        }
        let (a, b, t) = interval(self.alphas.as_slice().unwrap(), alpha);
        let mut coef = Vector::zeros(self.coef.len());
        let mut intercept = 0.;
        for (k, fraction) in [(&self.knots[a], 1. - t), (&self.knots[b], t)] {
            intercept += fraction * k.intercept;
            for (&j, &v) in k.active.iter().zip(&k.weights) {
                coef[j] += fraction * v;
            }
        }
        Ok(LinearModel { coef, intercept })
    }
}

pub(super) fn interval(grid: &[f64], alpha: f64) -> (usize, usize, f64) {
    let j = grid.partition_point(|&v| v > alpha);
    if j == 0 {
        return (0, 0, 0.);
    }
    if j == grid.len() {
        return (j - 1, j - 1, 0.);
    }
    (j - 1, j, (grid[j - 1] - alpha) / (grid[j - 1] - grid[j]))
}

impl Lars {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn with_n_nonzero_coefs(mut self, n: usize) -> Self {
        self.n_nonzero_coefs = n;
        self
    }
    pub fn with_fit_intercept(mut self, v: bool) -> Self {
        self.fit_intercept = v;
        self
    }
    pub fn fit<'a>(&self, x: impl Into<Features<'a>>, y: &Vector) -> Result<LarsPath> {
        LarsOptions {
            fit_intercept: self.fit_intercept,
            max_iter: self.n_nonzero_coefs,
            positive: false,
        }
        .path(x.into(), y, false, 0.)
    }

    /// Fit after adding seeded uniform noise to the targets before centering.
    /// See [`LarsOptions::path_with_jitter`] for the noise convention.
    pub fn fit_with_jitter<'a>(
        &self,
        x: impl Into<Features<'a>>,
        y: &Vector,
        jitter: f64,
        seed: u32,
    ) -> Result<LarsPath> {
        self.fit(x, &jittered(y, jitter, seed)?)
    }
}

impl LassoLars {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn with_alpha(mut self, a: f64) -> Self {
        self.alpha = a;
        self
    }
    pub fn with_fit_intercept(mut self, v: bool) -> Self {
        self.options.fit_intercept = v;
        self
    }
    pub fn with_positive(mut self, v: bool) -> Self {
        self.options.positive = v;
        self
    }
    pub fn with_max_iter(mut self, n: usize) -> Self {
        self.options.max_iter = n;
        self
    }
    pub fn fit<'a>(&self, x: impl Into<Features<'a>>, y: &Vector) -> Result<LarsPath> {
        self.options.path(x.into(), y, true, self.alpha)
    }

    /// Fit with the same target perturbation as [`Lars::fit_with_jitter`].
    pub fn fit_with_jitter<'a>(
        &self,
        x: impl Into<Features<'a>>,
        y: &Vector,
        jitter: f64,
        seed: u32,
    ) -> Result<LarsPath> {
        self.options
            .path_with_jitter(x.into(), y, true, self.alpha, jitter, seed)
    }
}

fn jittered(y: &Vector, jitter: f64, seed: u32) -> Result<Vector> {
    if !jitter.is_finite() || jitter < 0. {
        return Err("expected finite nonnegative jitter");
    }
    let mut rng = Mt19937::new(seed);
    Ok(Vector::from_iter(
        y.iter().map(|&v| v + jitter * rng.uniform()),
    ))
}

#[derive(Clone, Copy)]
enum Event {
    End,
    Enter(usize),
    Drop(usize),
}

struct State {
    basis: Active,
    signs: Vec<f64>,
    weights: Vec<f64>,
    excluded: Vec<bool>,
}

impl State {
    fn remove(&mut self, pos: usize) {
        self.excluded[self.basis.ids[pos]] = false;
        self.basis.remove(pos);
        self.signs.remove(pos);
        self.weights.remove(pos);
    }

    fn next(
        &self,
        level: f64,
        target: f64,
        corr: &Vector,
        rates: &Vector,
        d: &[f64],
        opts: Direction,
    ) -> (f64, Event) {
        let mut step = level - target;
        let mut event = Event::End;
        if self.basis.ids.len() < opts.rank_bound {
            for (j, &blocked) in self.excluded.iter().enumerate() {
                if blocked {
                    continue;
                }
                // A signed correlation meets the falling active level when
                // level - t = sign * (corr[j] - t * rates[j]).
                for sign in [1., -1.] {
                    if sign < 0. && opts.positive {
                        break;
                    }
                    let slope = 1. - sign * rates[j];
                    if slope <= opts.eps {
                        continue;
                    }
                    let gap = level - sign * corr[j];
                    let t = if gap <= opts.floor { 0. } else { gap / slope };
                    if t < step {
                        step = t;
                        event = Event::Enter(j);
                    }
                }
            }
        }
        if opts.lasso {
            for (i, (&w, &v)) in self.weights.iter().zip(d).enumerate() {
                if self.signs[i] * v < 0. {
                    let crossing = (-w / v).max(0.);
                    if crossing < step {
                        step = crossing;
                        event = Event::Drop(i);
                    }
                }
            }
        }
        (step, event)
    }
}

#[derive(Clone, Copy)]
struct Direction {
    lasso: bool,
    positive: bool,
    rank_bound: usize,
    eps: f64,
    floor: f64,
}

impl LarsOptions {
    // Sparse coding needs only the final active entries, not a full
    // regularization path for each row.
    pub(crate) fn coefficients(
        self,
        x: &Matrix,
        y: &Vector,
        lasso: bool,
        alpha: f64,
    ) -> Result<Vector> {
        let data = Design::new(x.into(), y, self.fit_intercept, 0..0)?;
        let mut last = Vec::new();
        self.walk(&data, lasso, alpha, |_, ids, weights, _| {
            last.clear();
            last.extend(ids.iter().copied().zip(weights.iter().copied()));
            Ok(())
        })?;
        let mut out = Vector::zeros(x.ncols());
        for (i, w) in last {
            out[i] = w;
        }
        Ok(out)
    }

    /// Add `jitter * U` to each target in row order before tracing the path.
    /// `U` is uniform on `[0, 1)` from the NumPy RandomState-compatible stream.
    /// Jitter must be finite and nonnegative. Reusing a seed for several
    /// target columns gives each row the same perturbation across columns.
    pub fn path_with_jitter(
        self,
        x: Features<'_>,
        y: &Vector,
        lasso: bool,
        alpha: f64,
        jitter: f64,
        seed: u32,
    ) -> Result<LarsPath> {
        self.path(x, &jittered(y, jitter, seed)?, lasso, alpha)
    }

    /// Trace a LAR (`lasso = false`) or Lasso path down to `alpha`.
    pub fn path(self, x: Features<'_>, y: &Vector, lasso: bool, alpha: f64) -> Result<LarsPath> {
        let data = Design::new(x, y, self.fit_intercept, 0..0)?;
        let (mut alphas, mut knots) = (vec![], vec![]);
        self.walk(&data, lasso, alpha, |a, active, weights, r| {
            let intercept = data.intercept(active, weights)?;
            let rss = r.dot(r);
            if !rss.is_finite() {
                return Err("least-angle loss overflow");
            }
            alphas.push(a);
            knots.push(LarsKnot {
                active: active.to_vec(),
                weights: weights.to_vec(),
                intercept,
                residual_sum_squares: rss,
            });
            Ok(())
        })?;
        let last = knots.last().unwrap();
        let model = data.model(&last.active, &last.weights)?;
        Ok(LarsPath {
            model,
            alphas: Vector::from_vec(alphas),
            knots,
        })
    }

    pub(super) fn walk(
        self,
        data: &Design<'_>,
        lasso: bool,
        alpha: f64,
        mut visit: impl FnMut(f64, &[usize], &[f64], &Vector) -> Result<()>,
    ) -> Result<()> {
        let n = data.n as f64;
        let target = alpha * n;
        if self.max_iter == 0 || alpha < 0. || !target.is_finite() || (self.positive && !lasso) {
            return Err(
                "expected positive max_iter, nonnegative alpha and positivity only for Lasso",
            );
        }
        let p = data.mean.len();
        let mut state = State {
            basis: Active::default(),
            signs: vec![],
            weights: vec![],
            excluded: vec![false; p],
        };
        let mut r = data.y.clone();
        let mut corr = Vector::zeros(p);
        let mut rates = Vector::zeros(p);
        data.correlations(&r, &mut corr)?;
        let (mut level, mut first) = (0., 0);
        for (j, &v) in corr.iter().enumerate() {
            let value = if self.positive { v } else { v.abs() };
            if value > level {
                (level, first) = (value, j);
            }
        }
        let eps = 32. * f64::EPSILON * n.sqrt();
        let opts = Direction {
            lasso,
            positive: self.positive,
            rank_bound: data.rank_bound,
            eps,
            floor: eps * level,
        };
        visit(alpha.max(level / n), &[], &[], &r)?;
        let mut enter = Some(first);
        let (mut it, mut ties) = (0, 0);
        while level > target && it < self.max_iter && data.rank_bound > 0 {
            if let Some(j) = enter.take() {
                state.excluded[j] = true;
                if state.basis.push(data, j)? {
                    state
                        .signs
                        .push(if self.positive { 1. } else { corr[j].signum() });
                    state.weights.push(0.);
                }
            }
            if state.basis.ids.is_empty() {
                break;
            }
            let (d, u) = state.basis.equiangular(&state.signs);
            data.correlations(&u, &mut rates)?;
            let (step, event) = state.next(level, target, &corr, &rates, &d, opts);
            if step > 0. {
                for (w, &v) in state.weights.iter_mut().zip(&d) {
                    *w += step * v;
                }
                r.scaled_add(-step, &u);
                corr.scaled_add(-step, &rates);
                level = if matches!(event, Event::End) || level - step <= target + opts.floor {
                    target
                } else {
                    level - step
                };
            }
            match event {
                Event::End => {}
                Event::Enter(j) => enter = Some(j),
                Event::Drop(i) => state.remove(i),
            }
            if step == 0. {
                // Resolve simultaneous entries before emitting another knot.
                ties += 1;
                if ties > 2 * p {
                    return Err("degenerate least-angle path");
                }
                continue;
            }
            ties = 0;
            it += 1;
            visit(level / n, &state.basis.ids, &state.weights, &r)?;
        }
        Ok(())
    }
}
