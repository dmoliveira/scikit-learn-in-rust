//! Penalized least squares and signed one-vs-rest targets.
use super::{
    LinearModel, LsqrDiagnostics, MultiLinearModel, Ridge, RidgeStats,
    least_squares::{RegressionData, tolerance},
};
use crate::{
    Axis, Labels, Matrix, Result, Vector, argmax,
    csr::{CsrMatrix, Features},
    sample_weight::{self, Rules},
};
use ndarray::ArrayView2;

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
    fn train(&self, x: Features<'_>, y: &Labels, w: Option<&Vector>) -> Result<RidgeDecision> {
        let Signed {
            classes,
            targets,
            weights,
        } = Signed::new(x.shape().0, y, w, self.balanced)?;
        let data = RegressionData::new(x, targets.view(), Some(&weights))?;
        let model = SignedColumn::new(&data, self.fit_intercept, 0..y.len())
            .and_then(|column| column.solve(self.alpha))
            .or_else(|| press::tall_ridge(&data, self.fit_intercept, self.alpha))
            .map_or_else(|| data.full_ridge(self.fit_intercept, self.alpha), Ok)?;
        Ok(RidgeDecision { model, classes })
    }
}
