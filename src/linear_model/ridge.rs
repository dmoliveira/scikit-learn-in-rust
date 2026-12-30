//! Penalized least squares and signed one-vs-rest targets.
use super::{
    LinearModel, LsqrDiagnostics, MultiLinearModel, Ridge, RidgeStats,
    least_squares::{RegressionData, tolerance},
};
use crate::{
    Array2, Axis, Labels, Matrix, Result, Vector, argmax,
    csr::{CsrMatrix, Features},
    sample_weight::{self, Rules},
};
use ndarray::ArrayView2;

mod codes;
pub use codes::IndicatorCodes;
mod cv;
pub use cv::{RidgeCV, RidgeClassifierCV, RidgeSelection};
mod indicator;
mod press;
mod slope;
use slope::SignedColumn;

impl Ridge {
    pub fn fit<'a>(&self, x: impl Into<Features<'a>>, y: &Vector) -> Result<LinearModel> {
        let x = x.into();
        if let Features::Dense(a) = x
            && a.ncols() <= a.nrows()
            && self.alpha > 0.
            && let Ok(fit) = RidgeStats::from_batch(a, y)?.solve(self.alpha)
        {
            return Ok(fit);
        }
        // A Gram pivot can be lost to rounding. Batch fits still have X
        // and can use the directly regularized SVD in that case.
        self.solve(x, y.view().insert_axis(Axis(1)), None, true)
            .map(MultiLinearModel::single)
    }

    pub fn fit_with_sample_weight<'a>(
        &self,
        x: impl Into<Features<'a>>,
        y: &Vector,
        w: &Vector,
    ) -> Result<LinearModel> {
        self.solve(x, y.view().insert_axis(Axis(1)), Some(w), true)
            .map(MultiLinearModel::single)
    }

    pub fn fit_multiple<'a>(
        &self,
        x: impl Into<Features<'a>>,
        y: &Matrix,
    ) -> Result<MultiLinearModel> {
        self.solve(x, y.view(), None, true)
    }

    /// Minimize the weighted sum of squared errors plus `alpha * ||coef||²`.
    /// The optional intercept is not penalized. Dense responses share an
    /// SVD or a well-conditioned penalized Cholesky factor; sparse fits
    /// use an implicitly augmented LSQR operator.
    pub fn solve<'a>(
        &self,
        x: impl Into<Features<'a>>,
        y: ArrayView2<'_, f64>,
        weights: Option<&Vector>,
        fit_intercept: bool,
    ) -> Result<MultiLinearModel> {
        let data = RegressionData::new(x.into(), y, weights)?;
        if y.ncols() > 1
            && let Some(model) = press::tall_ridge(&data, fit_intercept, self.alpha)
        {
            return Ok(model);
        }
        data.full_ridge(fit_intercept, self.alpha)
    }

    /// Sparse Ridge with an explicit relative tolerance and step budget per
    /// target. Returns the last iterate and one report per column of `y`.
    pub fn solve_lsqr(
        &self,
        x: &CsrMatrix,
        y: ArrayView2<'_, f64>,
        weights: Option<&Vector>,
        fit_intercept: bool,
        tol: f64,
        max_iter: usize,
    ) -> Result<(MultiLinearModel, Vec<LsqrDiagnostics>)> {
        if max_iter == 0 {
            return Err("expected a positive LSQR iteration limit");
        }
        let data = RegressionData::new(x.into(), y, weights)?;
        let rows: Vec<_> = (0..y.nrows()).collect();
        data.ridge_with_reports(&rows, fit_intercept, tol, self.alpha, Some(max_iter))
    }
}

impl RegressionData<'_> {
    fn full_ridge(&self, intercept: bool, alpha: f64) -> Result<MultiLinearModel> {
        if let Features::Sparse(x) = self.x
            && self.weights.is_none()
            && self.y.ncols() == 1
            && let Some(fit) = indicator::solve(x, self.y.column(0), intercept, alpha)
        {
            return Ok(fit);
        }
        let rows: Vec<_> = (0..self.y.nrows()).collect();
        self.ridge(&rows, intercept, tolerance(self.x), alpha)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct RidgeClassifier {
    pub alpha: f64,
    pub fit_intercept: bool,
    /// Multiply sample weights by inverse class frequencies.
    pub balanced: bool,
}

impl Default for RidgeClassifier {
    fn default() -> Self {
        Self {
            alpha: 1.,
            fit_intercept: true,
            balanced: false,
        }
    }
}

#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct RidgeDecision {
    pub model: MultiLinearModel,
    pub classes: Vec<usize>,
}

fn winner(scores: ndarray::ArrayView1<'_, f64>) -> usize {
    if scores.len() == 1 {
        usize::from(scores[0] > 0.)
    } else {
        argmax(scores)
    }
}

impl RidgeDecision {
    /// One signed margin for two classes; one score per class otherwise.
    pub fn decision_function<'a>(&self, x: impl Into<Features<'a>>) -> Result<Matrix> {
        self.model.predict(x)
    }

    pub fn predict<'a>(&self, x: impl Into<Features<'a>>) -> Result<Labels> {
        Ok(self
            .decision_function(x)?
            .map_axis(Axis(1), |row| self.classes[winner(row)]))
    }
}

/// One signed margin for each independent binary membership. A row may
/// belong to any number of classes, including none. Exact zeros are negative.
///
/// ```
/// use sklearn_rust::{array, linear_model::RidgeClassifier};
/// let x = array![[-1.], [1.]];
/// let y = array![[0, 1, 1], [1, 0, 1]];
/// let fit = RidgeClassifier::new(2.).fit_multilabel(&x, &y, None)?;
/// assert_eq!(fit.predict(&x)?, y);
/// assert_eq!(fit.score(&x, &y)?, 1.);
/// # Ok::<_, sklearn_rust::Error>(())
/// ```
#[derive(Clone, Debug)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(deny_unknown_fields)
)]
pub struct MultilabelRidgeDecision {
    /// Coefficient rows and intercepts follow the training columns.
    pub model: MultiLinearModel,
}

impl MultilabelRidgeDecision {
    pub fn decision_function<'a>(&self, x: impl Into<Features<'a>>) -> Result<Matrix> {
        self.model.predict(x)
    }

    pub fn predict<'a>(&self, x: impl Into<Features<'a>>) -> Result<Array2<usize>> {
        Ok(self.decision_function(x)?.mapv(|v| usize::from(v > 0.)))
    }

    /// Subset accuracy: every indicator in a row must match.
    pub fn score<'a>(&self, x: impl Into<Features<'a>>, y: &Array2<usize>) -> Result<f64> {
        if y.iter().any(|&v| v > 1) {
            return Err("expected binary indicators");
        }
        crate::multiclass::subset_accuracy(y, &self.predict(x)?)
    }
}

fn indicators(
    n: usize,
    y: &Array2<usize>,
    w: Option<&Vector>,
    balanced: bool,
) -> Result<(Matrix, Vector)> {
    if n != y.nrows() || y.is_empty() || y.iter().any(|&v| v > 1) {
        return Err("expected one nonempty binary indicator row per sample");
    }
    sample_weight::check(w, n, Rules::POSITIVE)?;
    let mut weights = w.cloned().unwrap_or_else(|| Vector::ones(n));
    if balanced {
        // Each membership contributes its own inverse-frequency factor.
        // A constant column has only one observed class and contributes one.
        for column in y.columns() {
            let ones = column.sum();
            if ones == 0 || ones == n {
                continue;
            }
            let factors = [
                n as f64 / (2. * (n - ones) as f64),
                n as f64 / (2. * ones as f64),
            ];
            for (weight, &code) in weights.iter_mut().zip(column) {
                let next = *weight * factors[code];
                if !next.is_finite() || (next == 0. && *weight != 0.) {
                    return Err("balanced indicator weight out of range");
                }
                *weight = next;
            }
        }
    }
    Ok((y.mapv(|v| if v == 0 { -1. } else { 1. }), weights))
}

struct Signed {
    classes: Vec<usize>,
    targets: Matrix,
    weights: Vector,
}

impl Signed {
    fn new(n: usize, y: &Labels, weights: Option<&Vector>, balanced: bool) -> Result<Self> {
        if n == 0 || y.len() != n {
            return Err("expected at least one training row and one label per row");
        }
        sample_weight::check(weights, n, Rules::POSITIVE)?;
        let mut classes = y.to_vec();
        classes.sort_unstable();
        classes.dedup();
        let k = classes.len();
        if k < 2 {
            return Err("ridge classification requires at least two classes; got only one class");
        }
        let mut targets = Matrix::from_elem((n, if k == 2 { 1 } else { k }), -1.);
        let mut weights = weights.cloned().unwrap_or_else(|| Vector::ones(n));
        let mut counts = vec![0_usize; k];
        for (i, c) in y.iter().enumerate() {
            let j = classes.binary_search(c).unwrap();
            counts[j] += 1;
            if k > 2 {
                targets[[i, j]] = 1.;
            } else if j == 1 {
                targets[[i, 0]] = 1.;
            }
        }
        if balanced {
            for (w, c) in weights.iter_mut().zip(y) {
                let count = counts[classes.binary_search(c).unwrap()];
                *w *= n as f64 / k as f64 / count as f64;
            }
        }
        Ok(Self {
            classes,
            targets,
            weights,
        })
    }
}

impl RidgeClassifier {
    pub fn new(alpha: f64) -> Self {
        Self {
            alpha,
            ..Self::default()
        }
    }
    pub fn fit<'a>(&self, x: impl Into<Features<'a>>, y: &Labels) -> Result<RidgeDecision> {
        self.train(x.into(), y, None)
    }
    pub fn fit_with_sample_weight<'a>(
        &self,
        x: impl Into<Features<'a>>,
        y: &Labels,
        w: &Vector,
    ) -> Result<RidgeDecision> {
        self.train(x.into(), y, Some(w))
    }

    /// Fit 0/1 memberships on dense or CSR features. `balanced` multiplies
    /// the row weight by the class-frequency factor of every column.
    pub fn fit_multilabel<'a>(
        &self,
        x: impl Into<Features<'a>>,
        y: &Array2<usize>,
        weights: Option<&Vector>,
    ) -> Result<MultilabelRidgeDecision> {
        let x = x.into();
        let (targets, weights) = indicators(x.shape().0, y, weights, self.balanced)?;
        Ok(MultilabelRidgeDecision {
            model: self.solve_signed(x, &targets, &weights)?,
        })
    }

    fn train(&self, x: Features<'_>, y: &Labels, w: Option<&Vector>) -> Result<RidgeDecision> {
        let Signed {
            classes,
            targets,
            weights,
        } = Signed::new(x.shape().0, y, w, self.balanced)?;
        let model = self.solve_signed(x, &targets, &weights)?;
        Ok(RidgeDecision { model, classes })
    }

    fn solve_signed(
        &self,
        x: Features<'_>,
        targets: &Matrix,
        weights: &Vector,
    ) -> Result<MultiLinearModel> {
        let data = RegressionData::new(x, targets.view(), Some(weights))?;
        SignedColumn::new(&data, self.fit_intercept, 0..targets.nrows())
            .and_then(|column| column.solve(self.alpha))
            .or_else(|| press::tall_ridge(&data, self.fit_intercept, self.alpha))
            .map_or_else(|| data.full_ridge(self.fit_intercept, self.alpha), Ok)
    }
}
