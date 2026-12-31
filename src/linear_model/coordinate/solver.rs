//! Block coordinate descent. The one-target case reduces to soft
//! thresholding. The same workspace can follow a descending penalty path.
use super::{
    CoordinateOrder, ElasticNet, MultiCoordinateFit, MultiLinearModel, MultiTaskFit,
    design::{self, Center},
};
use crate::{
    Axis, Matrix, Result, Vector,
    csr::{CsrMatrix, Features},
};
use ndarray::{ArrayView1, ArrayView2};

enum Columns {
    Dense(Matrix),
    Sparse(CsrMatrix),
}

pub(super) struct Solver {
    columns: Columns,
    mean: Vector,
    norms: Vector,
    target_mean: Vector,
    // Each row is contiguous in the innermost loop of the update.
    pub(super) residual: Matrix, // targets × observations
    pub(super) coef: Matrix,     // features × targets
    center: Option<Center>,
    energy: f64,
}

fn squared(a: &Matrix) -> f64 {
    a.rows().into_iter().map(|r| r.dot(&r)).sum()
}

fn norm(a: ArrayView1<'_, f64>) -> f64 {
    if a.len() == 1 {
        a[0].abs()
    } else {
        a.dot(&a).sqrt()
    }
}

impl Solver {
    pub(super) fn train(
        x: Features<'_>,
        y: ArrayView2<'_, f64>,
        w: Option<&Vector>,
        options: ElasticNet,
        order: CoordinateOrder,
        start: Option<ArrayView2<'_, f64>>,
    ) -> Result<MultiTaskFit> {
        Self::check_data(x, y)?;
        Self::check_start(start, y.ncols(), x.shape().1)?;
        Self::pack(x, y, w, options.fit_intercept, None)?.fit(options, order, start)
    }

    fn check_start(start: Option<ArrayView2<'_, f64>>, q: usize, p: usize) -> Result<()> {
        if let Some(b) = start
            && (b.dim() != (q, p) || !crate::finite_matrix(b))
        {
            return Err("warm start requires finite coefficients matching targets and features");
        }
        Ok(())
    }

    pub(super) fn check_data(x: Features<'_>, y: ArrayView2<'_, f64>) -> Result<()> {
        let (n, p) = x.shape();
        // A CsrMatrix is already finite and nonempty by construction.
        if let Features::Dense(a) = x {
            crate::check(a, p)?;
        }
        if y.nrows() != n || y.is_empty() || !crate::finite_matrix(y) {
            return Err("expected one row of finite targets per observation");
        }
        // An empty CSR row can declare a width larger than any dense row.
        // Check the coefficient table and the extra transpose offset before
        // allocating even the per-feature norms.
        if p > isize::MAX as usize / size_of::<f64>() / y.ncols()
            || (matches!(x, Features::Sparse(_)) && p >= isize::MAX as usize / size_of::<usize>())
        {
            return Err("too many features for the coordinate solver");
        }
        Ok(())
    }

    /// Requires checked features, targets and indices. Normalize weights
    /// within the requested training subset, in its own row order.
    pub(super) fn pack(
        x: Features<'_>,
        y: ArrayView2<'_, f64>,
        w: Option<&Vector>,
        intercept: bool,
        order: Option<&[usize]>,
    ) -> Result<Self> {
        let w = if let Some(rows) = order {
            let selected = w.map(|w| Vector::from_iter(rows.iter().map(|&i| w[i])));
            design::weights(selected.as_ref(), rows.len())?
        } else {
            design::weights(w, y.nrows())?
        };
        let anchor = intercept.then(|| design::anchor(w.as_ref()));
        Self::prepared(x, y, w, anchor, order)
    }

    fn prepared(
        x: Features<'_>,
        y: ArrayView2<'_, f64>,
        w: Option<Vector>,
        anchor: Option<usize>,
        order: Option<&[usize]>,
    ) -> Result<Self> {
        let p = x.shape().1;
        let (residual, target_mean) = design::dense(y, order, anchor, w.as_ref());
        let mut norms = Vector::zeros(p);
        let (columns, mean, center) = match x {
            Features::Dense(a) => {
                let (xt, mean) = design::dense(a.view(), order, anchor, w.as_ref());
                for (j, col) in xt.rows().into_iter().enumerate() {
                    norms[j] = col.dot(&col);
                }
                (Columns::Dense(xt), mean, None)
            }
            Features::Sparse(a) => {
                let (xt, mean, center) = design::sparse(a, order, anchor, w, &mut norms);
                (Columns::Sparse(xt), mean, center)
            }
        };
        let q = y.ncols();
        let energy = squared(&residual);
        if !energy.is_finite() || norms.iter().any(|s| !s.is_finite()) {
            return Err("coordinate descent overflow; rescale training data");
        }
        Ok(Self {
            columns,
            mean,
            norms,
            target_mean,
            residual,
            coef: Matrix::zeros((p, q)),
            center,
            energy,
        })
    }

    /// Prepare X once and keep just one response in the solver. In particular
    /// neither the residual nor the stopping tolerance carries between targets.
    pub(super) fn independent(
        x: Features<'_>,
        y: &Matrix,
        weights: Option<&Vector>,
        options: ElasticNet,
        order: CoordinateOrder,
        start: Option<&Matrix>,
    ) -> Result<MultiCoordinateFit> {
        Self::check_data(x, y.view())?;
        let (p, q) = (x.shape().1, y.ncols());
        Self::check_start(start.map(|slopes| slopes.view()), q, p)?;
        let w = design::weights(weights, y.nrows())?;
        let anchor = options.fit_intercept.then(|| design::anchor(w.as_ref()));
        let first = y.column(0).insert_axis(Axis(1));
        let mut solver = Self::prepared(x, first, w.clone(), anchor, None)?;
        let mut result = MultiCoordinateFit {
            model: MultiLinearModel {
                coef: Matrix::zeros((q, p)),
                intercept: Vector::zeros(q),
            },
            n_iter: Vec::with_capacity(q),
            dual_gap: Vector::zeros(q),
            converged: Vec::with_capacity(q),
        };
        let seed = order.seeds().next();
        for (t, target) in y.columns().into_iter().enumerate() {
            if t > 0 {
                solver.coef.fill(0.);
                let mut r = solver.residual.row_mut(0);
                r.assign(&target);
                solver.target_mean[0] = design::center_scale(r.view_mut(), anchor, w.as_ref());
                solver.energy = r.dot(&r);
                if !solver.energy.is_finite() {
                    return Err("coordinate descent overflow; rescale training data");
                }
            }
            let row = start.map(|b| b.row(t).insert_axis(Axis(0)));
            let (steps, gap, ok) = solver.solve(options, seed, row)?;
            result.model.intercept[t] = solver.intercept()?[0];
            result.model.coef.row_mut(t).assign(&solver.coef.column(0));
            result.n_iter.push(steps);
            result.dual_gap[t] = gap;
            result.converged.push(ok);
        }
        Ok(result)
    }

    fn implicit(&self, j: usize) -> bool {
        self.center.as_ref().is_some_and(|c| c.implicit[j])
    }

    fn correlation(&self, j: usize, t: usize, sum: f64) -> f64 {
        let r = self.residual.row(t);
        match &self.columns {
            Columns::Dense(a) => a.row(j).dot(&r),
            Columns::Sparse(a) => {
                let dot = a.row(j).map(|(i, v)| v * r[i]).sum::<f64>();
                if self.implicit(j) {
                    dot - self.mean[j] * sum
                } else {
                    dot
                }
            }
        }
    }

    /// At a zero solution all block correlations must be inside the
    /// penalty ball. This is its smallest radius per observation.
    pub(super) fn max_penalty(&self, positive: bool) -> Result<f64> {
        let q = self.residual.nrows();
        let sums = self
            .center
            .as_ref()
            .map_or_else(|| Vector::zeros(q), |c| self.residual.dot(&c.root));
        let mut best = 0_f64;
        let mut rho = Vector::zeros(q);
        for j in 0..self.coef.nrows() {
            for t in 0..q {
                rho[t] = self.correlation(j, t, sums[t]);
            }
            let length = if positive { rho[0] } else { norm(rho.view()) };
            if !length.is_finite() {
                return Err("non-finite initial correlation");
            }
            best = best.max(length);
        }
        Ok(best / self.residual.ncols() as f64)
    }

    fn update(&mut self, j: usize, t: usize, delta: f64) {
        let mut r = self.residual.row_mut(t);
        match &self.columns {
            Columns::Dense(a) => r.scaled_add(delta, &a.row(j)),
            Columns::Sparse(a) => {
                for (i, v) in a.row(j) {
                    r[i] += delta * v;
                }
            }
        }
    }

    // Start from the centered, weighted response. Sparse columns with
    // implicit zeros share a single mean correction per response.
    fn subtract_prediction(&mut self) -> Result<()> {
        for t in 0..self.coef.ncols() {
            let mut shift = 0.;
            for j in 0..self.coef.nrows() {
                let b = self.coef[[j, t]];
                if b != 0. {
                    self.update(j, t, -b);
                    if self.implicit(j) {
                        shift += b * self.mean[j];
                    }
                }
            }
            if let Some(c) = &self.center {
                self.residual.row_mut(t).scaled_add(shift, &c.root);
            }
        }
        if !squared(&self.residual).is_finite() {
            return Err("non-finite warm start residual; rescale coefficients or data");
        }
        Ok(())
    }

    fn residual_sums(&self, sums: &mut Vector) {
        if let Some(c) = &self.center {
            for (sum, r) in sums.iter_mut().zip(self.residual.rows()) {
                *sum = r.dot(&c.root);
            }
        }
    }

    pub(super) fn intercept(&self) -> Result<Vector> {
        let b = &self.target_mean - &self.mean.dot(&self.coef);
        if b.iter().any(|v| !v.is_finite()) {
            return Err("non-finite intercept");
        }
        Ok(b)
    }

    pub(super) fn fit(
        mut self,
        options: ElasticNet,
        order: CoordinateOrder,
        start: Option<ArrayView2<'_, f64>>,
    ) -> Result<MultiTaskFit> {
        let (n_iter, dual_gap, converged) = self.solve(options, order.seeds().next(), start)?;
        let intercept = self.intercept()?;
        Ok(MultiTaskFit {
            coef: self.coef.reversed_axes(),
            intercept,
            n_iter,
            dual_gap,
            converged,
        })
    }

    pub(super) fn solve(
        &mut self,
        options: ElasticNet,
        mut seed: Option<u32>,
        start: Option<ArrayView2<'_, f64>>,
    ) -> Result<(usize, f64, bool)> {
        let n = self.residual.ncols() as f64;
        let (p, q) = self.coef.dim();
        if seed.is_some() && p > 1 << 31 {
            return Err("random coordinate selection supports at most 2^31 features");
        }
        let ElasticNet {
            alpha,
            l1_ratio,
            positive,
            tol,
            max_iter,
            ..
        } = options;
        let penalty = alpha * n;
        if !penalty.is_finite()
            || penalty <= 0.
            || !(0.0..=1.).contains(&l1_ratio)
            || !tol.is_finite()
            || tol <= 0.
            || max_iter == 0
            || (positive && q != 1)
        {
            return Err(
                "require positive alpha, tol and max_iter, 0 <= l1_ratio <= 1 and a single target for positivity",
            );
        }
        let (l1, l2) = (penalty * l1_ratio, penalty * (1. - l1_ratio));
        let threshold = tol * self.energy;
        if !threshold.is_finite() || self.norms.iter().any(|s| !(s + l2).is_finite()) {
            return Err("penalty or tolerance overflow");
        }
        let mut target = None;
        if let Some(start) = start {
            // A random sweep can skip a block, so make the initial point
            // feasible even on columns the solver never visits.
            for ((t, j), &b) in start.indexed_iter() {
                if self.norms[j] > 0. && (!positive || b > 0.) {
                    self.coef[[j, t]] = b;
                }
            }
            if self.coef.iter().any(|&b| b != 0.) {
                target = Some(self.residual.clone());
                self.subtract_prediction()?;
            }
        }
        let mut sums = Vector::zeros(q);
        let mut rho = Vector::zeros(q);
        self.residual_sums(&mut sums);
        for it in 1..=max_iter {
            let (mut change, mut largest) = (0_f64, 0_f64);
            for step in 0..p {
                let j = seed
                    .as_mut()
                    .map_or(step, |s| super::super::random_index(s, p));
                let d = self.norms[j];
                if d == 0. {
                    continue;
                }
                for t in 0..q {
                    rho[t] = self.correlation(j, t, sums[t]) + self.coef[[j, t]] * d;
                }
                let length = norm(rho.view());
                if !length.is_finite() {
                    return Err("non-finite correlation; rescale training data");
                }
                // Minimize (d+l2)||b||²/2 - rhoᵀb + l1||b||. Every active
                // block is parallel to rho; only its length is shrunk.
                let active = length > l1 && (!positive || rho[0] > 0.);
                for t in 0..q {
                    let next = if active {
                        (rho[t] / length) * ((length - l1) / (d + l2))
                    } else {
                        0.
                    };
                    let delta = self.coef[[j, t]] - next;
                    if delta != 0. {
                        self.update(j, t, delta);
                        if self.implicit(j) {
                            sums[t] += delta * self.mean[j] * n;
                        }
                        self.coef[[j, t]] = next;
                    }
                    change = change.max(delta.abs());
                    largest = largest.max(next.abs());
                }
            }
            if let Some(c) = &self.center {
                for (sum, mut r) in sums.iter_mut().zip(self.residual.rows_mut()) {
                    let correction = -r.dot(&c.root) / n;
                    r.scaled_add(correction, &c.root);
                    *sum = r.dot(&c.root);
                }
            }
            // In a random sweep even zero change may mean we missed a
            // useful feature. The dual gap checks every column.
            if change <= tol * largest || it == max_iter {
                // A large starting prediction can round away a small new
                // target. Rebuild once before trusting the first certificate.
                if let Some(y) = target.take() {
                    self.residual = y;
                    self.subtract_prediction()?;
                    self.residual_sums(&mut sums);
                }
                let gap = self.gap(&sums, l1, l2, positive)?;
                if gap <= threshold || it == max_iter {
                    return Ok((it, gap / n, gap <= threshold));
                }
            }
        }
        unreachable!("the last iteration returns its certificate")
    }

    // Augment X by sqrt(l2) I. Feasibility requires every row of the
    // augmented residual correlations to lie in the l1-radius Euclidean
    // ball. A single pass gives the scale and the complementary slackness.
    fn gap(&self, sums: &Vector, l1: f64, l2: f64, positive: bool) -> Result<f64> {
        let (mut bound, mut penalty, mut pairing) = (0_f64, 0., 0.);
        let mut ridge = 0.;
        let mut gradient = Vector::zeros(self.coef.ncols());
        for (j, b) in self.coef.rows().into_iter().enumerate() {
            for (t, g) in gradient.iter_mut().enumerate() {
                let c = self.correlation(j, t, sums[t]);
                *g = c - l2 * b[t];
                if l1 == 0. {
                    ridge += if positive && c < 0. {
                        0.5 * l2 * b[t] * b[t] - c * b[t]
                    } else {
                        0.5 * (*g) * (*g) / l2
                    };
                }
            }
            let length = if positive {
                gradient[0]
            } else {
                norm(gradient.view())
            };
            if !length.is_finite() {
                return Err("non-finite dual correlation");
            }
            bound = bound.max(length);
            penalty += l1 * norm(b);
            pairing += b.dot(&gradient);
        }
        let gap = if l1 == 0. {
            ridge
        } else {
            let scale = if bound > l1 { l1 / bound } else { 1. };
            let energy = squared(&self.residual) + l2 * squared(&self.coef);
            0.5 * (1. - scale).powi(2) * energy + (penalty - scale * pairing).max(0.)
        };
        if !gap.is_finite() || !penalty.is_finite() || !pairing.is_finite() {
            return Err("coordinate descent did not produce finite scores");
        }
        Ok(gap)
    }
}
