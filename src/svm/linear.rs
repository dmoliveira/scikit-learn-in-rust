use super::{ClassWeight, SolverStatus, classification, penalties, regression, stopping};
use crate::{Labels, Matrix, Result, Vector, argmax, check, csr::Features, mt19937::Mt19937};
use ndarray::{ArrayView1, Axis};
use rayon::prelude::*;

/// Minimize half the squared weight norm plus C times the sum of losses.
/// The optional bias is the weight of a synthetic, regularized feature.
#[derive(Clone, Copy, Debug)]
pub struct LinearOptions {
    pub c: f64,
    pub fit_intercept: bool,
    pub intercept_scaling: f64,
    pub tol: f64,
    pub max_iter: usize,
    pub seed: u32,
}

impl Default for LinearOptions {
    fn default() -> Self {
        Self {
            c: 1.,
            fit_intercept: true,
            intercept_scaling: 1.,
            tol: 1e-4,
            max_iter: 1000,
            seed: 0,
        }
    }
}

/// L2-regularized binary or one-vs-rest classifier.
#[derive(Clone, Debug)]
pub struct LinearSVC {
    /// Use squared hinge loss (default) instead of hinge loss.
    pub squared: bool,
    /// In multiclass one-vs-rest fits, only the positive class receives
    /// its multiplier. Binary fits use both class multipliers.
    pub class_weight: ClassWeight,
    pub options: LinearOptions,
}

impl Default for LinearSVC {
    fn default() -> Self {
        Self {
            squared: true,
            class_weight: ClassWeight::Uniform,
            options: LinearOptions::default(),
        }
    }
}

/// L2-regularized epsilon-insensitive regression.
#[derive(Clone, Copy, Debug, Default)]
pub struct LinearSVR {
    pub epsilon: f64,
    /// Square the distance beyond the epsilon tube.
    pub squared: bool,
    pub options: LinearOptions,
}

#[derive(Clone, Debug)]
pub struct LinearSVCFit {
    pub classes: Vec<usize>,
    /// One row for the higher binary label, otherwise one per class.
    pub coef: Matrix,
    pub intercept: Vector,
    /// Signed dual coefficients, with training samples along columns.
    pub dual_coef: Matrix,
    pub status: Vec<SolverStatus>,
}

#[derive(Clone, Debug)]
pub struct LinearSVRFit {
    pub coef: Vector,
    pub intercept: f64,
    /// Signed dual coefficients in training order.
    pub dual_coef: Vector,
    pub status: SolverStatus,
}

fn score(x: Features<'_>, i: usize, coef: ArrayView1<'_, f64>, bias: f64) -> f64 {
    let mut value = bias;
    x.visit(i, |j, v| value += coef[j] * v);
    value
}

struct Coordinate {
    lower: f64,
    upper: f64,
    norm: f64,
    diagonal: f64,
}

fn check_workspace((n, p): (usize, usize), planes: usize) -> Result<()> {
    // Even for CSR, each hyperplane stores p slopes and n dual coefficients
    // in separate dense tables. The solver visits one plane at a time.
    let bytes = isize::MAX as usize;
    if n.max(p) > bytes / size_of::<f64>() / planes || n > bytes / size_of::<Coordinate>() {
        return Err("linear SVM workspace is too large");
    }
    Ok(())
}

impl LinearOptions {
    // Signed dual u: minimize ||X' u||²/2 - y'u + eps ||u||₁.
    // Squared loss replaces the C box by u_i²/(4 C_i). Classification
    // additionally restricts the sign to y_i, with y_i in {-1,+1}.
    fn solve(
        self,
        x: Features<'_>,
        y: &Vector,
        costs: &Vector,
        squared: bool,
        tube: Option<f64>,
    ) -> Result<LinearSVRFit> {
        stopping(self.max_iter, self.tol)?;
        let scale = self.intercept_scaling;
        if self.fit_intercept && (!scale.is_finite() || scale <= 0.) {
            return Err("expected finite positive intercept scaling");
        }
        let bias_norm = if self.fit_intercept {
            scale * scale
        } else {
            0.
        };
        let eps = tube.unwrap_or(0.);
        let (n, p) = x.shape();
        let mut coords = Vec::with_capacity(n);
        let mut order = Vec::new();
        for (i, &cost) in costs.iter().enumerate() {
            let mut norm = bias_norm;
            // A zero-cost row has a fixed zero dual. Its finite entries can
            // overflow when squared, but never contribute to an update.
            if cost > 0. {
                order.push(i);
                x.visit(i, |_, v| norm += v * v);
            }
            let quadratic = squared && cost > 0.;
            let diagonal = if quadratic { 0.5 / cost } else { 0. };
            if !(norm + diagonal).is_finite() {
                return Err("linear SVM curvature overflow; rescale inputs");
            }
            let cap = if quadratic { f64::INFINITY } else { cost };
            coords.push(Coordinate {
                lower: if tube.is_some() || y[i] < 0. {
                    -cap
                } else {
                    0.
                },
                upper: if tube.is_some() || y[i] > 0. { cap } else { 0. },
                norm,
                diagonal,
            });
        }
        let mut rng = Mt19937::new(self.seed);
        let mut coef = Vector::zeros(p);
        let mut intercept = 0.;
        let mut dual = Vector::zeros(n);
        for n_iter in 1..=self.max_iter {
            rng.shuffle(&mut order);
            for &i in &order {
                let q = &coords[i];
                let residual = y[i] - score(x, i, coef.view(), intercept) + dual[i] * q.norm;
                let curvature = q.norm + q.diagonal;
                // For an empty row and no bias the loss is constant in
                // the primal; the dual subproblem can be purely linear.
                let optimum = if residual > eps {
                    if curvature == 0. {
                        q.upper
                    } else {
                        (residual - eps) / curvature
                    }
                } else if residual < -eps {
                    if curvature == 0. {
                        q.lower
                    } else {
                        (residual + eps) / curvature
                    }
                } else {
                    0.
                };
                let next = optimum.clamp(q.lower, q.upper);
                let step = next - dual[i];
                if !residual.is_finite() || !step.is_finite() {
                    return Err("nonfinite linear SVM update");
                }
                if step != 0. {
                    dual[i] = next;
                    x.visit(i, |j, v| coef[j] += step * v);
                    intercept += step * bias_norm;
                }
            }
            // Evaluate both one-sided derivatives at the *same* iterate.
            let mut violation = 0.0_f64;
            for &i in &order {
                let q = &coords[i];
                let g = score(x, i, coef.view(), intercept) - y[i] + q.diagonal * dual[i];
                if !g.is_finite() {
                    return Err("nonfinite linear SVM gradient");
                }
                if dual[i] < q.upper {
                    violation = violation.max(-g + if dual[i] < 0. { eps } else { -eps });
                }
                if dual[i] > q.lower {
                    violation = violation.max(g + if dual[i] > 0. { eps } else { -eps });
                }
            }
            let converged = violation <= self.tol;
            if converged || n_iter == self.max_iter {
                return Ok(LinearSVRFit {
                    coef,
                    intercept,
                    dual_coef: dual,
                    status: SolverStatus {
                        n_iter,
                        violation,
                        converged,
                    },
                });
            }
        }
        unreachable!()
    }
}

impl LinearSVC {
    pub fn new(c: f64) -> Self {
        Self {
            options: LinearOptions {
                c,
                ..Default::default()
            },
            ..Default::default()
        }
    }

    pub fn fit<'a>(&self, x: impl Into<Features<'a>>, y: &Labels) -> Result<LinearSVCFit> {
        self.train(x.into(), y, None)
    }

    pub fn fit_with_sample_weight<'a>(
        &self,
        x: impl Into<Features<'a>>,
        y: &Labels,
        w: &Vector,
    ) -> Result<LinearSVCFit> {
        self.train(x.into(), y, Some(w))
    }

    fn train(&self, x: Features<'_>, y: &Labels, w: Option<&Vector>) -> Result<LinearSVCFit> {
        let costs = penalties(x, self.options.c, w)?;
        let (classes, costs) = classification(costs, y, &self.class_weight, None)?;
        let k = if classes.len() == 2 { 1 } else { classes.len() };
        check_workspace(x.shape(), k)?;
        let mut coef = Matrix::zeros((k, x.shape().1));
        let mut dual_coef = Matrix::zeros((k, y.len()));
        let mut intercept = Vector::zeros(k);
        let mut status = Vec::with_capacity(k);
        for j in 0..k {
            let positive = classes[if k == 1 { 1 } else { j }];
            let signs = y.mapv(|label| if label == positive { 1. } else { -1. });
            // LIBLINEAR uses the base penalty for the pooled negative
            // class, retaining the individual sample weights on both sides.
            let ovr_costs =
                (k > 1 && !matches!(self.class_weight, ClassWeight::Uniform)).then(|| {
                    Vector::from_shape_fn(y.len(), |i| {
                        if y[i] == positive {
                            costs[i]
                        } else {
                            self.options.c * w.map_or(1., |weights| weights[i])
                        }
                    })
                });
            let fit = self.options.solve(
                x,
                &signs,
                ovr_costs.as_ref().unwrap_or(&costs),
                self.squared,
                None,
            )?;
            coef.row_mut(j).assign(&fit.coef);
            dual_coef.row_mut(j).assign(&fit.dual_coef);
            intercept[j] = fit.intercept;
            status.push(fit.status);
        }
        Ok(LinearSVCFit {
            classes,
            coef,
            intercept,
            dual_coef,
            status,
        })
    }
}

impl LinearSVCFit {
    pub fn decision_function<'a>(&self, x: impl Into<Features<'a>>) -> Result<Matrix> {
        Self::decision_primal(x, &self.coef, &self.intercept)
    }

    /// Evaluate just the fitted hyperplanes. Accumulate from the bias in
    /// solver order: blocking a dense product can turn a small margin into a tie.
    pub fn decision_primal<'a>(
        x: impl Into<Features<'a>>,
        coef: &Matrix,
        intercept: &Vector,
    ) -> Result<Matrix> {
        let x = x.into();
        x.validate(|_| true)?;
        if x.shape().1 != coef.ncols() || coef.nrows() != intercept.len() || intercept.is_empty() {
            return Err("feature or response count mismatch");
        }
        let mut scores = Matrix::zeros((x.shape().0, coef.nrows()));
        if let (Some(weights), Some(bias)) = (coef.as_slice(), intercept.as_slice()) {
            const BLOCK: usize = 128;
            scores
                .as_slice_mut()
                .unwrap()
                .par_chunks_mut(BLOCK * bias.len())
                .enumerate()
                .for_each(|(block, out)| {
                    if bias.len() == 1 {
                        margins::<8, 1>(x, block * BLOCK, weights, bias, out);
                    } else {
                        margins::<4, 4>(x, block * BLOCK, weights, bias, out);
                    }
                });
        } else {
            scores
                .axis_iter_mut(Axis(0))
                .into_par_iter()
                .with_min_len(128)
                .enumerate()
                .for_each(|(i, mut row)| {
                    for (j, margin) in row.iter_mut().enumerate() {
                        *margin = score(x, i, coef.row(j), intercept[j]);
                    }
                });
        }
        check(&scores, coef.nrows())?;
        Ok(scores)
    }

    pub fn predict<'a>(&self, x: impl Into<Features<'a>>) -> Result<Labels> {
        let scores = self.decision_function(x)?;
        Ok(Labels::from_iter(scores.rows().into_iter().map(|row| {
            self.classes[if row.len() == 1 {
                usize::from(row[0] > 0.)
            } else {
                argmax(row)
            }]
        })))
    }
}

// Keep independent sums in flight across queries and classes, never across
// features. A short final tile repeats the last row/plane in unused lanes.
fn margins<const ROWS: usize, const PLANES: usize>(
    x: Features<'_>,
    first: usize,
    coef: &[f64],
    intercept: &[f64],
    out: &mut [f64],
) {
    let k = intercept.len();
    let width = x.shape().1;
    let dense = match x {
        Features::Dense(rows) if out.len() >= 4 * k => rows.as_slice(),
        _ => None,
    };
    for start in (0..k).step_by(PLANES) {
        let count = PLANES.min(k - start);
        let weights: [_; PLANES] = std::array::from_fn(|j| {
            let index = start + j.min(count - 1);
            &coef[index * width..][..width]
        });
        let mut bias = [0.; PLANES];
        bias[..count].copy_from_slice(&intercept[start..][..count]);
        let Some(data) = dense else {
            // Traverse the stored columns just once per group of planes.
            for (i, row) in out.chunks_exact_mut(k).enumerate() {
                let mut sums = bias;
                x.visit(first + i, |f, value| {
                    for j in 0..PLANES {
                        sums[j] += value * weights[j][f];
                    }
                });
                row[start..][..count].copy_from_slice(&sums[..count]);
            }
            continue;
        };
        let queries = data[first * width..].chunks(ROWS * width);
        for (query, scores) in queries.zip(out.chunks_mut(ROWS * k)) {
            let last = query.len() / width - 1;
            let rows: [_; ROWS] = std::array::from_fn(|i| &query[i.min(last) * width..][..width]);
            let mut sums = [bias; ROWS];
            for f in 0..width {
                for i in 0..ROWS {
                    let value = rows[i][f];
                    for j in 0..PLANES {
                        sums[i][j] += value * weights[j][f];
                    }
                }
            }
            for (row, sum) in scores.chunks_exact_mut(k).zip(sums) {
                row[start..][..count].copy_from_slice(&sum[..count]);
            }
        }
    }
}

impl LinearSVR {
    pub fn new(c: f64) -> Self {
        Self {
            options: LinearOptions {
                c,
                ..Default::default()
            },
            ..Default::default()
        }
    }

    pub fn fit<'a>(&self, x: impl Into<Features<'a>>, y: &Vector) -> Result<LinearSVRFit> {
        self.train(x.into(), y, None)
    }

    pub fn fit_with_sample_weight<'a>(
        &self,
        x: impl Into<Features<'a>>,
        y: &Vector,
        w: &Vector,
    ) -> Result<LinearSVRFit> {
        self.train(x.into(), y, Some(w))
    }

    fn train(&self, x: Features<'_>, y: &Vector, w: Option<&Vector>) -> Result<LinearSVRFit> {
        let costs = regression(x, y, self.options.c, w, self.epsilon)?;
        check_workspace(x.shape(), 1)?;
        self.options
            .solve(x, y, &costs, self.squared, Some(self.epsilon))
    }
}

impl LinearSVRFit {
    pub fn predict<'a>(&self, x: impl Into<Features<'a>>) -> Result<Vector> {
        Self::predict_primal(x, &self.coef, self.intercept)
    }

    /// Score with just the fitted line, after discarding the per-row dual variables.
    /// Start at the bias and add features in column order, as in the solver.
    pub fn predict_primal<'a>(
        x: impl Into<Features<'a>>,
        coef: &Vector,
        intercept: f64,
    ) -> Result<Vector> {
        let x = x.into();
        x.validate(|_| true)?;
        if x.shape().1 != coef.len() {
            return Err("feature count mismatch");
        }
        let out = Vector::from_shape_fn(x.shape().0, |i| score(x, i, coef.view(), intercept));
        if out.iter().any(|v| !v.is_finite()) {
            return Err("nonfinite prediction");
        }
        Ok(out)
    }
}

#[test]
fn workspace_bounds_include_both_tables_and_per_row_coordinates() {
    let limit = isize::MAX as usize / size_of::<f64>();
    for planes in [1, 3, 8] {
        let p = limit / planes;
        let n = p.min(isize::MAX as usize / size_of::<Coordinate>());
        assert!(check_workspace((n, p), planes).is_ok());
        assert!(check_workspace((n, p + 1), planes).is_err());
        assert!(check_workspace((n + 1, p), planes).is_err());
    }
}
