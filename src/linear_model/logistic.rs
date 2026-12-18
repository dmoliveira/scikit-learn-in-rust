use super::SolverStop;
use crate::lbfgs;
use crate::{
    Axis, Labels, Matrix, Result, Vector, argmax,
    csr::Features,
    logit::{
        binary_log_probabilities, binary_loss, binary_probabilities, likelihood, log_probabilities,
    },
    sample_weight::{self, Rules},
};
use rayon::prelude::*;

mod cv;
pub use cv::{LogisticRegressionCV, LogisticScore, LogisticSelection};

/// L2-regularized logistic regression. Binary models fit one logit; multiclass
/// models fit a joint softmax. `alpha` multiplies the squared coefficient
/// penalty in the summed loss (`alpha = 1/C`); intercepts are not penalized.
#[derive(Clone, Copy, Debug)]
pub struct LogisticRegression {
    pub alpha: f64,
    pub fit_intercept: bool,
    pub max_iter: usize,
    pub tol: f64,
    pub balanced: bool,
}

impl Default for LogisticRegression {
    fn default() -> Self {
        Self {
            alpha: 1.,
            fit_intercept: true,
            max_iter: 100,
            tol: 1e-4,
            balanced: false,
        }
    }
}

#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct LogisticModel {
    classes: Vec<usize>,
    coef: Matrix,
    intercept: Vector,
    stop_reason: SolverStop,
    pub n_iter: usize,
    pub converged: bool,
    pub gradient_norm: f64,
    pub loss: f64,
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for LogisticModel {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        use super::checkpoint::{valid_classes, valid_outputs};
        #[derive(serde::Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Snapshot {
            classes: Vec<usize>,
            coef: Matrix,
            intercept: Vector,
            stop_reason: SolverStop,
            n_iter: usize,
            converged: bool,
            gradient_norm: f64,
            loss: f64,
        }
        let s = Snapshot::deserialize(d)?;
        let valid_stop = match s.stop_reason {
            SolverStop::Evaluated => s.n_iter == 0,
            SolverStop::Converged => s.converged,
            SolverStop::IterationLimit => !s.converged && s.n_iter > 0,
            SolverStop::Stalled => !s.converged,
            _ => false,
        };
        if !valid_outputs(&s.coef, &s.intercept)
            || !valid_classes(&s.classes, s.coef.nrows())
            || !valid_stop
            || !s.gradient_norm.is_finite()
            || s.gradient_norm < 0.
            || !s.loss.is_finite()
        {
            return Err(serde::de::Error::custom("invalid logistic model"));
        }
        Ok(Self {
            classes: s.classes,
            coef: s.coef,
            intercept: s.intercept,
            stop_reason: s.stop_reason,
            n_iter: s.n_iter,
            converged: s.converged,
            gradient_norm: s.gradient_norm,
            loss: s.loss,
        })
    }
}

// Store parameters feature-major during optimization. Scoring and gradient
// accumulation both touch only stored entries for sparse training documents.
struct Objective<'a> {
    x: Features<'a>,
    classes: Vec<usize>,
    codes: Vec<usize>,
    weights: Vector,
    outputs: usize,
    options: LogisticRegression,
}

// An explicit fold can be much smaller than the input (e.g. a rolling
// window). Visit its rows in order without copying or scanning the rest.
#[derive(Clone, Copy)]
struct Training<'a> {
    weights: &'a Vector,
    rows: Option<&'a [usize]>,
}

impl Training<'_> {
    fn len(self) -> usize {
        self.rows.map_or(self.weights.len(), <[usize]>::len)
    }

    fn mass(self) -> f64 {
        match self.rows {
            Some(rows) => rows.iter().map(|&i| self.weights[i]).sum(),
            None => self.weights.sum(),
        }
    }
}

// Match the sparse and strided paths: start with the bias, then add features
// in their original order, including when cross-validation masks some rows.
fn linear_score(row: &[f64], slopes: &[f64], bias: f64) -> f64 {
    row.iter().zip(slopes).fold(bias, |z, (&x, &w)| z + x * w)
}

impl Objective<'_> {
    fn dim(&self) -> usize {
        (self.x.shape().1 + usize::from(self.options.fit_intercept)) * self.outputs
    }

    fn logits(&self, params: &[f64], i: usize, scores: &mut [f64]) {
        let c = self.outputs;
        if self.options.fit_intercept {
            scores.copy_from_slice(&params[self.x.shape().1 * c..]);
        } else {
            scores.fill(0.);
        }
        self.x.visit(i, |j, v| {
            for (s, w) in scores.iter_mut().zip(&params[j * c..]) {
                *s += v * w;
            }
        });
    }

    // One logit per row. Accumulate its weighted residual directly into the
    // slopes while the row is still hot, without a sample-sized score buffer.
    fn binary_chunk<'a>(
        &self,
        samples: impl Iterator<Item = (&'a [f64], usize, f64)>,
        params: &[f64],
        gradient: &mut [f64],
    ) -> f64 {
        let p = self.x.shape().1;
        let bias = params.get(p).copied().unwrap_or(0.);
        let (slopes, intercept) = gradient.split_at_mut(p);
        let (mut loss, mut sum) = (0., 0.);
        for (row, class, weight) in samples {
            if weight == 0. {
                continue;
            }
            let z = linear_score(row, &params[..p], bias);
            let (value, residual) = binary_loss(z, class);
            loss += weight * value;
            let error = weight * residual;
            for (g, &x) in slopes.iter_mut().zip(row) {
                *g += x * error;
            }
            sum += error;
        }
        if let Some(g) = intercept.first_mut() {
            *g += sum;
        }
        loss
    }

    fn binary_dense(
        &self,
        data: &[f64],
        training: Training<'_>,
        params: &[f64],
        gradient: &mut [f64],
    ) -> f64 {
        // Fixed boundaries and an ordered merge keep L-BFGS steps independent
        // of the Rayon pool size. Each shard stores just a loss and a gradient.
        let n = training.len();
        let rows = 2048.max(n.div_ceil(64));
        let p = self.x.shape().1;
        let weights = training.weights.as_slice().unwrap();
        let chunk = |start, end, dst: &mut [f64]| {
            if let Some(ids) = training.rows {
                let samples = ids[start..end]
                    .iter()
                    .map(|&i| (&data[i * p..(i + 1) * p], self.codes[i], weights[i]));
                self.binary_chunk(samples, params, dst)
            } else {
                let samples = data[start * p..end * p]
                    .chunks_exact(p)
                    .zip(&self.codes[start..end])
                    .zip(&weights[start..end])
                    .map(|((x, &y), &w)| (x, y, w));
                self.binary_chunk(samples, params, dst)
            }
        };
        let width = 1 + gradient.len();
        let count = n.div_ceil(rows);
        if count < 3 || width > 8192 / count {
            return chunk(0, n, gradient);
        }
        let mut parts = vec![0.; count * width];
        parts
            .par_chunks_exact_mut(width)
            .enumerate()
            .for_each(|(i, part)| {
                part[0] = chunk(i * rows, ((i + 1) * rows).min(n), &mut part[1..]);
            });
        let mut loss = 0.;
        for part in parts.chunks_exact(width) {
            loss += part[0];
            for (g, delta) in gradient.iter_mut().zip(&part[1..]) {
                *g += delta;
            }
        }
        loss
    }

    // Share each group of C adjacent slopes across four independent rows.
    // Keep the sparse path's addition order, both along each row for logits
    // and down each column for gradients (including explicit CV folds).
    fn softmax_dense<const C: usize>(
        &self,
        data: &[f64],
        training: Training<'_>,
        params: &[f64],
        gradient: &mut [f64],
    ) -> f64 {
        const BATCH: usize = 4;
        let p = self.x.shape().1;
        let (slopes, bias) = params.as_chunks::<C>().0.split_at(p);
        let (grad, intercept) = gradient.as_chunks_mut::<C>().0.split_at_mut(p);
        let initial = bias.first().copied().unwrap_or([0.; C]);
        let mut active = (0..training.len())
            .map(|k| training.rows.map_or(k, |rows| rows[k]))
            .filter(|&i| training.weights[i] != 0.);
        let mut loss = 0.;
        while let Some(first) = active.next() {
            // Pad a short final block with a valid row, but no residual.
            let mut ids = [first; BATCH];
            let mut count = 1;
            for (slot, i) in ids[1..].iter_mut().zip(active.by_ref()) {
                *slot = i;
                count += 1;
            }
            let rows = ids.map(|i| &data[i * p..(i + 1) * p]);
            let mut scores = [initial; BATCH];
            for (j, w) in slopes.iter().enumerate() {
                for (row, score) in rows.iter().zip(&mut scores) {
                    let v = row[j];
                    for k in 0..C {
                        score[k] += v * w[k];
                    }
                }
            }
            for (&i, score) in ids.iter().zip(&mut scores[..count]) {
                let weight = training.weights[i];
                loss += weight * likelihood(score, self.codes[i]);
                for v in &mut *score {
                    *v *= weight;
                }
                if let Some(g) = intercept.first_mut() {
                    for k in 0..C {
                        g[k] += score[k];
                    }
                }
            }
            scores[count..].fill([0.; C]);
            for (j, g) in grad.iter_mut().enumerate() {
                for (row, score) in rows.iter().zip(&scores) {
                    let v = row[j];
                    for k in 0..C {
                        g[k] += v * score[k];
                    }
                }
            }
        }
        loss
    }

    fn accumulate(&self, training: Training<'_>, params: &[f64], gradient: &mut [f64]) -> f64 {
        let c = self.outputs;
        if let Features::Dense(x) = self.x
            && let Some(data) = x.as_slice()
        {
            match c {
                1 if training.weights.as_slice().is_some() => {
                    return self.binary_dense(data, training, params, gradient);
                }
                3 => return self.softmax_dense::<3>(data, training, params, gradient),
                4 => return self.softmax_dense::<4>(data, training, params, gradient),
                5 => return self.softmax_dense::<5>(data, training, params, gradient),
                6 => return self.softmax_dense::<6>(data, training, params, gradient),
                7 => return self.softmax_dense::<7>(data, training, params, gradient),
                8 => return self.softmax_dense::<8>(data, training, params, gradient),
                _ => {}
            }
        }
        let end = self.x.shape().1 * c;
        let mut scores = vec![0.; c];
        let mut loss = 0.;
        for k in 0..training.len() {
            let i = training.rows.map_or(k, |rows| rows[k]);
            let weight = training.weights[i];
            if weight == 0. {
                continue;
            }
            self.logits(params, i, &mut scores);
            loss += weight * likelihood(&mut scores, self.codes[i]);
            for v in &mut scores {
                *v *= weight;
            }
            self.x.visit(i, |j, v| {
                for (g, s) in gradient[j * c..].iter_mut().zip(&scores) {
                    *g += v * s;
                }
            });
            if self.options.fit_intercept {
                for (g, s) in gradient[end..].iter_mut().zip(&scores) {
                    *g += s;
                }
            }
        }
        loss
    }

    fn evaluate(
        &self,
        training: Training<'_>,
        mass: f64,
        l2: f64,
        params: &[f64],
        gradient: &mut [f64],
    ) -> f64 {
        let mut loss = self.accumulate(training, params, gradient);
        let end = self.x.shape().1 * self.outputs;
        for (g, &w) in gradient.iter_mut().zip(&params[..end]) {
            loss += 0.5 * l2 * w * w;
            *g += l2 * w;
        }
        for g in gradient {
            *g /= mass;
        }
        loss / mass
    }

    fn solve(
        &self,
        training: Training<'_>,
        alpha: f64,
        ratio: f64,
        init: Vec<f64>,
        max_iter: usize,
    ) -> Result<lbfgs::Solution> {
        let mass = training.mass();
        if !mass.is_finite() || mass <= 0. || !(0.0..=1.).contains(&ratio) {
            return Err("expected positive sample mass and an L1 ratio in [0,1]");
        }
        let l2 = alpha * (1. - ratio);
        let l1 = alpha * ratio / mass;
        lbfgs::minimize_l1(
            init,
            max_iter,
            self.options.tol,
            self.x.shape().1 * self.outputs,
            l1,
            |w, g| self.evaluate(training, mass, l2, w, g),
        )
    }

    fn model(self, solution: lbfgs::Solution, max_iter: usize) -> LogisticModel {
        let (p, outputs) = (self.x.shape().1, self.outputs);
        let coef = Matrix::from_shape_fn((outputs, p), |(k, j)| solution.params[j * outputs + k]);
        let intercept = if self.options.fit_intercept {
            Vector::from_iter(solution.params[p * outputs..].iter().copied())
        } else {
            Vector::zeros(outputs)
        };
        let converged = solution.gradient_norm <= self.options.tol;
        let stop_reason = if max_iter == 0 {
            SolverStop::Evaluated
        } else if converged {
            SolverStop::Converged
        } else if solution.iterations == max_iter {
            SolverStop::IterationLimit
        } else {
            SolverStop::Stalled
        };
        LogisticModel {
            classes: self.classes,
            coef,
            intercept,
            n_iter: solution.iterations,
            loss: solution.loss,
            gradient_norm: solution.gradient_norm,
            converged,
            stop_reason,
        }
    }
}

impl LogisticRegression {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn with_alpha(mut self, alpha: f64) -> Self {
        self.alpha = alpha;
        self
    }
    pub fn with_c(self, c: f64) -> Self {
        self.with_alpha(1. / c)
    }
    pub fn with_max_iter(mut self, max_iter: usize) -> Self {
        self.max_iter = max_iter;
        self
    }
    pub fn with_tol(mut self, tol: f64) -> Self {
        self.tol = tol;
        self
    }
    pub fn with_fit_intercept(mut self, fit: bool) -> Self {
        self.fit_intercept = fit;
        self
    }

    pub fn fit<'a>(&self, x: impl Into<Features<'a>>, y: &Labels) -> Result<LogisticModel> {
        self.fit_elastic(x, y, None, 0.)
    }
    pub fn fit_with_sample_weight<'a>(
        &self,
        x: impl Into<Features<'a>>,
        y: &Labels,
        w: &Vector,
    ) -> Result<LogisticModel> {
        self.fit_elastic(x, y, Some(w), 0.)
    }

    /// Mix L1 and L2 regularization on the slopes. The intercept is free.
    pub fn fit_elastic<'a>(
        &self,
        x: impl Into<Features<'a>>,
        y: &Labels,
        weights: Option<&Vector>,
        l1_ratio: f64,
    ) -> Result<LogisticModel> {
        let objective = self.prepare(x.into(), y, weights)?;
        let solution = objective.solve(
            Training {
                weights: &objective.weights,
                rows: None,
            },
            self.alpha,
            l1_ratio,
            vec![0.; objective.dim()],
            self.max_iter,
        )?;
        Ok(objective.model(solution, self.max_iter))
    }

    fn prepare<'a>(
        &self,
        x: Features<'a>,
        y: &Labels,
        weights: Option<&Vector>,
    ) -> Result<Objective<'a>> {
        if self.alpha < 0.
            || !self.alpha.is_finite()
            || self.tol <= 0.
            || !self.tol.is_finite()
            || self.max_iter == 0
        {
            return Err("require finite nonnegative alpha and positive tol and max_iter");
        }
        x.validate(|_| true)?;
        let n = x.shape().0;
        if n != y.len() {
            return Err("expected one label per row");
        }
        let mass = sample_weight::check(weights, n, Rules::FINITE_MASS)?;
        let mut weights = weights.cloned().unwrap_or_else(|| Vector::ones(n));
        let mut classes = y.to_vec();
        classes.sort_unstable();
        classes.dedup();
        classes.shrink_to_fit();
        if classes.len() < 2 {
            return Err("logistic regression requires at least two classes; got only one class");
        }
        let codes: Vec<_> = y
            .iter()
            .map(|c| classes.binary_search(c).unwrap())
            .collect();
        if self.balanced {
            // Balancing divides by class mass. Ordinary weighted fitting does
            // not: keep all observed classes, including zero-weight classes.
            let mut counts = vec![0.; classes.len()];
            for (&k, &w) in codes.iter().zip(&weights) {
                counts[k] += w;
            }
            if counts.contains(&0.) {
                return Err("balanced class weights require positive weight in each class");
            }
            for (&k, w) in codes.iter().zip(&mut weights) {
                *w = (*w / counts[k]) * (mass / classes.len() as f64);
            }
        }
        let outputs = if classes.len() == 2 { 1 } else { classes.len() };
        Ok(Objective {
            x,
            classes,
            codes,
            weights,
            outputs,
            options: *self,
        })
    }
}

impl LogisticModel {
    pub fn classes(&self) -> &[usize] {
        &self.classes
    }
    pub fn weight_matrix(&self) -> &Matrix {
        &self.coef
    }
    pub fn intercept_vec(&self) -> &Vector {
        &self.intercept
    }
    pub fn is_binary(&self) -> bool {
        self.classes.len() == 2
    }
    pub fn n_iter(&self) -> usize {
        self.n_iter
    }
    /// Distinguish an exhausted budget from a stalled L-BFGS line search.
    pub fn stop_reason(&self) -> SolverStop {
        self.stop_reason
    }

    fn validate(&self, x: Features<'_>) -> Result<()> {
        if x.shape().1 != self.coef.ncols() {
            return Err("feature count mismatch");
        }
        x.validate(|_| true)
    }

    // Write the requested outputs in one pass instead of allocating a column
    // of logits and a second matrix of log probabilities for predict_proba.
    fn binary_output<const C: usize>(
        &self,
        x: Features<'_>,
        convert: impl Fn(f64) -> [f64; C] + Sync,
    ) -> Result<Matrix> {
        self.validate(x)?;
        let (n, p) = x.shape();
        let slopes = self.coef.as_slice().unwrap();
        let bias = self.intercept[0];
        let dense = match x {
            Features::Dense(a) => a.as_slice(),
            Features::Sparse(_) => None,
        };
        let mut out = Matrix::zeros((n, C));
        out.as_slice_mut()
            .unwrap()
            .par_chunks_exact_mut(C)
            .with_min_len(512)
            .enumerate()
            .try_for_each(|(i, dst)| {
                let z = if let Some(data) = dense {
                    linear_score(&data[i * p..(i + 1) * p], slopes, bias)
                } else {
                    let mut z = bias;
                    x.visit(i, |j, v| z += v * slopes[j]);
                    z
                };
                if !z.is_finite() {
                    return Err("logit overflow; rescale query features");
                }
                dst.copy_from_slice(&convert(z));
                Ok(())
            })?;
        Ok(out)
    }

    // The fitted matrix is class-major. Reuse each coefficient for eight
    // independent dot products, always starting from the bias.
    fn dense_scores(&self, data: &[f64], slopes: &[f64], out: &mut [f64]) {
        const BATCH: usize = 8;
        let (c, p) = self.coef.dim();
        out.par_chunks_mut(BATCH * c)
            .with_min_len(128 / BATCH)
            .zip(data.par_chunks(BATCH * p))
            .for_each(|(dst, rows)| {
                if dst.len() < BATCH * c {
                    for (row, scores) in rows.chunks_exact(p).zip(dst.chunks_exact_mut(c)) {
                        for (j, w) in slopes.chunks_exact(p).enumerate() {
                            scores[j] = linear_score(row, w, self.intercept[j]);
                        }
                    }
                    return;
                }
                let inputs: [_; BATCH] = std::array::from_fn(|i| &rows[i * p..(i + 1) * p]);
                for (j, w) in slopes.chunks_exact(p).enumerate() {
                    let mut sums = [self.intercept[j]; BATCH];
                    for (f, &v) in w.iter().enumerate() {
                        for r in 0..BATCH {
                            sums[r] += inputs[r][f] * v;
                        }
                    }
                    for r in 0..BATCH {
                        dst[r * c + j] = sums[r];
                    }
                }
            });
    }

    /// One column for binary log-odds, otherwise one score per class.
    pub fn decision_function<'a>(&self, x: impl Into<Features<'a>>) -> Result<Matrix> {
        let x = x.into();
        if self.is_binary() {
            return self.binary_output(x, |z| [z]);
        }
        self.validate(x)?;
        let n = x.shape().0;
        let mut out = Matrix::zeros((n, self.coef.nrows()));
        if let Features::Dense(x) = x
            && let Some(data) = x.as_slice()
            && let Some(slopes) = self.coef.as_slice()
        {
            self.dense_scores(data, slopes, out.as_slice_mut().unwrap());
        } else {
            out.axis_iter_mut(Axis(0))
                .into_par_iter()
                .with_min_len(128)
                .enumerate()
                .for_each(|(i, mut row)| {
                    row.assign(&self.intercept);
                    x.visit(i, |j, v| row.scaled_add(v, &self.coef.column(j)));
                });
        }
        if out.iter().any(|v| !v.is_finite()) {
            return Err("logit overflow; rescale query features");
        }
        Ok(out)
    }

    pub fn predict_log_proba<'a>(&self, x: impl Into<Features<'a>>) -> Result<Matrix> {
        if self.is_binary() {
            return self.binary_output(x.into(), binary_log_probabilities);
        }
        Ok(log_probabilities(self.decision_function(x)?))
    }
    pub fn predict_proba<'a>(&self, x: impl Into<Features<'a>>) -> Result<Matrix> {
        if self.is_binary() {
            return self.binary_output(x.into(), binary_probabilities);
        }
        Ok(self.predict_log_proba(x)?.mapv_into(f64::exp))
    }
    pub fn predict<'a>(&self, x: impl Into<Features<'a>>) -> Result<Labels> {
        Ok(self.decision_function(x)?.map_axis(Axis(1), |row| {
            let k = if self.is_binary() {
                usize::from(row[0] > 0.)
            } else {
                argmax(row)
            };
            self.classes[k]
        }))
    }
}
