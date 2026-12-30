//! Active-set quantile regression with an L1 penalty. The dense basis
//! contains only nonzero parameters and observations tied at zero residual.
//! A line search can pass many pinball kinks in a single pivot.
use super::{LinearModel, validate};
use crate::{Result, Vector, csr::Features};
use nalgebra::{DMatrix, DVector};

mod indicator;

#[derive(Clone, Copy, Debug)]
pub struct QuantileRegressor {
    pub quantile: f64,
    /// Multiplies the L1 norm in the *mean* weighted pinball objective.
    pub alpha: f64,
    pub fit_intercept: bool,
    pub max_iter: usize,
    /// Absolute tolerance on dual constraints after normalizing weights.
    pub tol: f64,
}

impl Default for QuantileRegressor {
    fn default() -> Self {
        Self {
            quantile: 0.5,
            alpha: 1.,
            fit_intercept: true,
            max_iter: 10_000,
            tol: 1e-10,
        }
    }
}

#[derive(Debug)]
pub struct QuantileFit {
    pub model: LinearModel,
    pub n_iter: usize,
    pub converged: bool,
    /// Mean pinball loss plus the L1 penalty.
    pub objective: f64,
    /// Signed residual subgradients, including normalized sample weights.
    pub dual: Vector,
    pub max_violation: f64,
}

impl std::ops::Deref for QuantileFit {
    type Target = LinearModel;
    fn deref(&self) -> &LinearModel {
        &self.model
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Term {
    Parameter(usize),
    Residual(usize),
}

#[derive(Clone, Copy)]
struct Kink {
    term: Term,
    step: f64,
    jump: f64,
}

impl Kink {
    fn compare(&self, other: &Self) -> std::cmp::Ordering {
        self.step
            .total_cmp(&other.step)
            .then(self.term.cmp(&other.term))
    }
}

// The directional derivative starts at -need and only increases. Select
// the first breakpoint where it becomes nonnegative in linear time.
fn crossing(mut events: &mut [Kink], mut need: f64) -> Result<Kink> {
    while !events.is_empty() {
        let (left, pivot, right) = events.select_nth_unstable_by(events.len() / 2, Kink::compare);
        let before = left.iter().map(|e| e.jump).sum::<f64>();
        if before >= need {
            events = left;
        } else if before + pivot.jump >= need {
            return Ok(*pivot);
        } else {
            need -= before + pivot.jump;
            events = right;
        }
    }
    Err("no finite quantile breakpoint; rescale inputs")
}

struct Problem<'a> {
    x: Features<'a>,
    y: &'a Vector,
    w: Vector,
    cfg: QuantileRegressor,
}

impl Problem<'_> {
    fn tied(&self, i: usize, r: f64) -> bool {
        r.abs() <= 64. * f64::EPSILON * (1. + self.y[i].abs())
    }
    fn penalty(&self, j: usize) -> f64 {
        if j == self.x.shape().1 {
            0.
        } else {
            self.cfg.alpha
        }
    }
    fn visit(&self, i: usize, mut f: impl FnMut(usize, f64)) {
        self.x.visit(i, &mut f);
        if self.cfg.fit_intercept {
            f(self.x.shape().1, 1.);
        }
    }
    fn value(&self, i: usize, j: usize) -> f64 {
        if j == self.x.shape().1 {
            return 1.;
        }
        match self.x {
            Features::Dense(x) => x[[i, j]],
            Features::Sparse(x) => x.value(i, j),
        }
    }
}

struct Basis {
    rows: Vec<usize>,
    cols: Vec<usize>,
    // Fixed residuals and inactive coefficients have side zero. Keep the
    // side of a basic zero across degenerate pivots instead of guessing it.
    residual_side: Vector,
    coef_side: Vector,
}

impl Basis {
    fn side(&mut self, t: Term) -> &mut f64 {
        match t {
            Term::Parameter(j) => &mut self.coef_side[j],
            Term::Residual(i) => &mut self.residual_side[i],
        }
    }
    fn pivot(&mut self, enter: Term, sign: f64, leave: Term) {
        *self.side(enter) = sign;
        *self.side(leave) = 0.;
        match enter {
            Term::Parameter(j) => self.cols.push(j),
            Term::Residual(i) => self.rows.retain(|&r| r != i),
        }
        match leave {
            Term::Parameter(j) => self.cols.retain(|&c| c != j),
            Term::Residual(i) => self.rows.push(i),
        }
    }
}

impl Problem<'_> {
    // When many rows lie on the fitted plane, individual zero-length
    // pivots can take one pass per tie. Try distributing the required
    // correlation over all tied rows. Only accept a complete certificate:
    // each dual is in its interval, all slopes satisfy their bounds and
    // the primal and dual objectives agree.
    fn certify_ties(
        &self,
        basis: &Basis,
        residual: &Vector,
        objective: f64,
    ) -> Option<(Vector, f64)> {
        let active = &basis.cols;
        let k = active.len();
        let q = self.cfg.quantile;
        let tol = self.cfg.tol;
        let mut gram = DMatrix::zeros(k, k);
        let mut rhs = DVector::from_iterator(
            k,
            active.iter().map(|&j| self.penalty(j) * basis.coef_side[j]),
        );
        let mut row = DVector::zeros(k);
        let mut dual = Vector::zeros(residual.len());
        for (i, &w) in self.w.iter().enumerate() {
            if w == 0. {
                continue;
            }
            for (v, &j) in row.iter_mut().zip(active) {
                *v = self.value(i, j);
            }
            if self.tied(i, residual[i]) {
                gram.ger(w, &row, &row, 1.);
            } else {
                dual[i] = w * if residual[i] > 0. { q } else { q - 1. };
                rhs.axpy(-dual[i], &row, 1.);
            }
        }
        let mult = gram.cholesky()?.solve(&rhs);
        let mut corr = Vector::zeros(basis.coef_side.len());
        for (i, &w) in self.w.iter().enumerate() {
            if w == 0. {
                continue;
            }
            if self.tied(i, residual[i]) {
                let u = active
                    .iter()
                    .zip(&mult)
                    .map(|(&j, &v)| self.value(i, j) * v)
                    .sum::<f64>();
                if !(q - 1. ..=q).contains(&u) {
                    return None;
                }
                dual[i] = w * u;
            }
            self.visit(i, |j, x| corr[j] += dual[i] * x);
        }
        let mut violation = 0_f64;
        for (j, &v) in corr.iter().enumerate() {
            if !v.is_finite() {
                return None;
            }
            violation = violation.max(v.abs() - self.penalty(j));
        }
        let gap = (objective - self.y.dot(&dual)).abs();
        (violation <= tol && gap <= tol * (1. + objective)).then_some((dual, violation))
    }

    fn solve(&self) -> Result<QuantileFit> {
        let (n, p) = self.x.shape();
        let dim = super::super::parameter_count(p, self.cfg.fit_intercept, 1)?;
        if !self.cfg.fit_intercept {
            // The indicator shortcut groups row indices by feature.
            if p > isize::MAX as usize / size_of::<Vec<usize>>() {
                return Err("too many features for quantile indicator groups");
            }
            if let Some(fit) = self.indicators() {
                return Ok(fit);
            }
        }
        let q = self.cfg.quantile;
        let mut basis = Basis {
            rows: vec![],
            cols: vec![],
            coef_side: Vector::zeros(dim),
            residual_side: self.y.mapv(|v| if v < 0. { -1. } else { 1. }),
        };
        let mut coef = Vector::zeros(dim);
        let mut residual = Vector::zeros(n);
        let mut dual = Vector::zeros(n);
        let mut corr = Vector::zeros(dim);
        let mut direction = Vector::zeros(dim);
        let mut events = Vec::with_capacity(n);
        let mut bland = false;
        for step in 0..=self.cfg.max_iter {
            // At a vertex B beta_S = y_E. Rebuild the small basis to avoid
            // accumulating pivot error across long paths.
            let (fixed, active) = (&basis.rows, &basis.cols);
            let k = active.len();
            let b = DMatrix::from_fn(k, k, |i, j| self.value(fixed[i], active[j]));
            let transpose = b.transpose().lu();
            let lu = b.lu();
            let solve = |rhs: DVector<f64>, transposed: bool| {
                if k == 0 {
                    return Ok(rhs);
                }
                let factor = if transposed { &transpose } else { &lu };
                factor.solve(&rhs).ok_or("singular quantile basis")
            };
            let beta = solve(
                DVector::from_iterator(k, fixed.iter().map(|&i| self.y[i])),
                false,
            )?;
            coef.fill(0.);
            for (&j, &v) in active.iter().zip(beta.iter()) {
                coef[j] = v;
            }
            // Non-tied residuals pin the dual at an endpoint. Solve for
            // the remaining entries from X_Sᵀu = alpha * sign(beta_S).
            corr.fill(0.);
            dual.fill(0.);
            let mut objective = self.cfg.alpha
                * active
                    .iter()
                    .filter(|&&j| j < p)
                    .map(|&j| coef[j].abs())
                    .sum::<f64>();
            let mut ties = 0;
            for i in 0..n {
                if self.w[i] == 0. {
                    continue;
                }
                let side = basis.residual_side[i];
                let u = if side == 0. {
                    0.
                } else {
                    self.w[i] * if side > 0. { q } else { q - 1. }
                };
                dual[i] = u;
                let mut pred = 0.;
                self.visit(i, |j, x| {
                    pred += x * coef[j];
                    corr[j] += x * u;
                });
                residual[i] = self.y[i] - pred;
                ties += usize::from(self.tied(i, residual[i]));
                objective += self.w[i] * residual[i] * if residual[i] >= 0. { q } else { q - 1. };
            }
            let rhs = DVector::from_iterator(
                k,
                active
                    .iter()
                    .map(|&j| self.penalty(j) * basis.coef_side[j] - corr[j]),
            );
            let tied = solve(rhs, true)?;
            for (&i, &u) in fixed.iter().zip(tied.iter()) {
                dual[i] = u;
                self.visit(i, |j, x| corr[j] += x * u);
            }
            if !objective.is_finite()
                || corr
                    .iter()
                    .chain(&dual)
                    .chain(&coef)
                    .any(|v| !v.is_finite())
            {
                return Err("quantile fit overflow; rescale data");
            }
            let mut best = None;
            let mut max_violation = 0_f64;
            let mut consider = |term: Term, sign: f64, gain: f64| {
                max_violation = max_violation.max(gain);
                if gain > self.cfg.tol
                    && best.is_none_or(|(t, _, g)| {
                        if bland {
                            term < t
                        } else {
                            gain > g || (gain == g && term < t)
                        }
                    })
                {
                    best = Some((term, sign, gain));
                }
            };
            for j in 0..dim {
                if basis.coef_side[j] == 0. {
                    consider(
                        Term::Parameter(j),
                        corr[j].signum(),
                        corr[j].abs() - self.penalty(j),
                    );
                }
            }
            for &i in fixed {
                consider(Term::Residual(i), 1., dual[i] - q * self.w[i]);
                consider(Term::Residual(i), -1., (q - 1.) * self.w[i] - dual[i]);
            }
            if best.is_some()
                && !bland
                && k > 0
                && ties > k
                && let Some((certificate, violation)) =
                    self.certify_ties(&basis, &residual, objective)
            {
                dual = certificate;
                max_violation = violation;
                best = None;
            }
            if best.is_none() || step == self.cfg.max_iter {
                let intercept = if self.cfg.fit_intercept { coef[p] } else { 0. };
                let coef = Vector::from_iter(coef.into_iter().take(p));
                return Ok(QuantileFit {
                    model: LinearModel { coef, intercept },
                    n_iter: step,
                    converged: best.is_none(),
                    objective,
                    dual,
                    max_violation,
                });
            }
            let (enter, sign, gain) = best.unwrap();
            direction.fill(0.);
            if let Term::Parameter(j) = enter {
                direction[j] = sign;
            }
            let rhs = DVector::from_iterator(
                k,
                fixed.iter().map(|&i| {
                    -sign
                        * match enter {
                            Term::Parameter(j) => self.value(i, j),
                            Term::Residual(row) => f64::from(row == i),
                        }
                }),
            );
            let delta = solve(rhs, false)?;
            for (&j, &v) in active.iter().zip(delta.iter()) {
                direction[j] = v;
            }
            events.clear();
            for &j in active {
                let d = direction[j];
                if self.penalty(j) > 0. && d * basis.coef_side[j] < 0. {
                    events.push(Kink {
                        term: Term::Parameter(j),
                        step: (-coef[j] / d).max(0.),
                        jump: 2. * self.cfg.alpha * d.abs(),
                    });
                }
            }
            for i in 0..n {
                if basis.residual_side[i] == 0. || self.w[i] == 0. {
                    continue;
                }
                let (mut rate, mut scale) = (0., 0.);
                self.visit(i, |j, x| {
                    let d = x * direction[j];
                    rate += d;
                    scale += d.abs();
                });
                if rate * basis.residual_side[i] > 64. * f64::EPSILON * scale {
                    events.push(Kink {
                        term: Term::Residual(i),
                        step: (residual[i] / rate).max(0.),
                        jump: self.w[i] * rate.abs(),
                    });
                }
            }
            // After a zero-length step use lowest-index simplex pivots
            // until progress resumes. Otherwise skip intermediate kinks.
            let leave = if bland {
                *events
                    .iter()
                    .min_by(|a, b| a.compare(b))
                    .ok_or("degenerate quantile direction")?
            } else {
                crossing(&mut events, gain - 0.5 * self.cfg.tol)?
            };
            if !leave.step.is_finite() {
                return Err("nonfinite quantile step");
            }
            for event in &events {
                if event.compare(&leave).is_lt() {
                    *basis.side(event.term) *= -1.;
                }
            }
            basis.pivot(enter, sign, leave.term);
            bland = leave.step == 0.;
        }
        unreachable!()
    }
}

impl QuantileRegressor {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn with_alpha(mut self, alpha: f64) -> Self {
        self.alpha = alpha;
        self
    }
    pub fn with_quantile(mut self, q: f64) -> Self {
        self.quantile = q;
        self
    }
    pub fn fit<'a>(&self, x: impl Into<Features<'a>>, y: &Vector) -> Result<QuantileFit> {
        self.train(x.into(), y, None)
    }
    pub fn fit_with_sample_weight<'a>(
        &self,
        x: impl Into<Features<'a>>,
        y: &Vector,
        w: &Vector,
    ) -> Result<QuantileFit> {
        self.train(x.into(), y, Some(w))
    }
    fn train(&self, x: Features<'_>, y: &Vector, weights: Option<&Vector>) -> Result<QuantileFit> {
        x.validate(|_| true)?;
        let n = x.shape().0;
        let mass = validate(n, y, weights)?;
        if !(0. < self.quantile && self.quantile < 1.)
            || self.alpha < 0.
            || !self.alpha.is_finite()
            || !self.tol.is_finite()
            || self.tol <= 0.
            || self.max_iter == 0
        {
            return Err(
                "expected quantile in (0,1), nonnegative alpha and positive tolerance and iterations",
            );
        }
        let w = Vector::from_shape_fn(n, |i| weights.map_or(1., |w| w[i]) / mass);
        Problem {
            x,
            y,
            w,
            cfg: *self,
        }
        .solve()
    }
}
