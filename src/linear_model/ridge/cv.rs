//! Default ridge validation uses exact deleted residuals. Fold validation
//! uses R² for regression and accuracy for classification. Only integer
//! single-label classification plans infer stratified folds.
use super::{
    LinearModel, MultiLinearModel, MultilabelRidgeDecision, RegressionData, RidgeDecision, Signed,
    SignedColumn, indicators, press, tolerance, winner,
};
use crate::{
    Array2, Axis, Labels, Matrix, Result, Vector, argmax,
    csr::Features,
    folds::Plan,
    metrics::native::{RegressionMetric, RegressionStats},
    model_selection::Split,
};
use ndarray::{Array3, ArrayView2};

#[derive(Clone, Copy)]
enum Response<'a> {
    Regression,
    Classes(&'a Labels),
    Indicators,
}

#[derive(Clone, Debug)]
pub struct RidgeCV {
    pub alphas: Vec<f64>,
    pub fit_intercept: bool,
    /// `None` uses leave-one-out; otherwise use contiguous validation folds.
    pub cv: Option<usize>,
    /// Store per-observation weighted squared errors in leave-one-out mode.
    pub store_cv_results: bool,
    /// In leave-one-out mode, choose independently for each response.
    pub alpha_per_target: bool,
}

impl Default for RidgeCV {
    fn default() -> Self {
        Self {
            alphas: vec![0.1, 1., 10.],
            fit_intercept: true,
            cv: None,
            store_cv_results: false,
            alpha_per_target: false,
        }
    }
}

#[derive(Clone, Debug)]
pub struct RidgeClassifierCV {
    pub alphas: Vec<f64>,
    pub fit_intercept: bool,
    /// `None` scores leave-one-out errors on signed targets. An integer
    /// maximizes mean accuracy on stratified single-label folds or mean
    /// subset accuracy on contiguous multilabel folds.
    pub cv: Option<usize>,
    pub store_cv_results: bool,
    pub balanced: bool,
}

impl Default for RidgeClassifierCV {
    fn default() -> Self {
        Self {
            alphas: RidgeCV::default().alphas,
            fit_intercept: true,
            cv: None,
            store_cv_results: false,
            balanced: false,
        }
    }
}

#[derive(Clone, Debug)]
pub struct RidgeSelection<T> {
    pub model: T,
    /// One selected penalty, or one per target with `alpha_per_target`.
    pub alpha: Vector,
    pub best_score: Vector,
    /// Candidate rows in input order, one column per selection.
    pub scores: Matrix,
    /// Optional leave-one-out errors: samples × responses × candidates.
    pub cv_results: Option<Array3<f64>>,
}

impl<T> std::ops::Deref for RidgeSelection<T> {
    type Target = T;
    fn deref(&self) -> &T {
        &self.model
    }
}

impl<T> RidgeSelection<T> {
    fn map<U>(self, f: impl FnOnce(T) -> U) -> RidgeSelection<U> {
        RidgeSelection {
            model: f(self.model),
            alpha: self.alpha,
            best_score: self.best_score,
            scores: self.scores,
            cv_results: self.cv_results,
        }
    }
}

impl RidgeCV {
    pub fn new(alphas: impl Into<Vec<f64>>) -> Self {
        Self {
            alphas: alphas.into(),
            ..Self::default()
        }
    }

    pub fn fit<'a>(
        &self,
        x: impl Into<Features<'a>>,
        y: &Vector,
    ) -> Result<RidgeSelection<LinearModel>> {
        Ok(self
            .solve(x, y.view().insert_axis(Axis(1)), None)?
            .map(MultiLinearModel::single))
    }

    pub fn fit_with_sample_weight<'a>(
        &self,
        x: impl Into<Features<'a>>,
        y: &Vector,
        w: &Vector,
    ) -> Result<RidgeSelection<LinearModel>> {
        Ok(self
            .solve(x, y.view().insert_axis(Axis(1)), Some(w))?
            .map(MultiLinearModel::single))
    }

    pub fn fit_multiple<'a>(
        &self,
        x: impl Into<Features<'a>>,
        y: &Matrix,
    ) -> Result<RidgeSelection<MultiLinearModel>> {
        self.solve(x, y.view(), None)
    }

    pub fn solve<'a>(
        &self,
        x: impl Into<Features<'a>>,
        y: ArrayView2<'_, f64>,
        w: Option<&Vector>,
    ) -> Result<RidgeSelection<MultiLinearModel>> {
        self.select(
            RegressionData::new(x.into(), y, w)?,
            Response::Regression,
            None,
        )
    }

    /// Select a shared penalty on exactly the supplied training and test rows.
    pub fn fit_with_splits<'a>(
        &self,
        x: impl Into<Features<'a>>,
        y: &Vector,
        splits: &[Split],
        w: Option<&Vector>,
    ) -> Result<RidgeSelection<LinearModel>> {
        Ok(self
            .solve_with_splits(x, y.view().insert_axis(Axis(1)), splits, w)?
            .map(MultiLinearModel::single))
    }

    /// Multi-response version of [`Self::fit_with_splits`].
    pub fn solve_with_splits<'a>(
        &self,
        x: impl Into<Features<'a>>,
        y: ArrayView2<'_, f64>,
        splits: &[Split],
        w: Option<&Vector>,
    ) -> Result<RidgeSelection<MultiLinearModel>> {
        self.select(
            RegressionData::new(x.into(), y, w)?,
            Response::Regression,
            Some(splits),
        )
    }

    fn select(
        &self,
        data: RegressionData<'_>,
        response: Response<'_>,
        splits: Option<&[Split]>,
    ) -> Result<RidgeSelection<MultiLinearModel>> {
        let cv = splits.map(<[Split]>::len).or(self.cv);
        if data.y.nrows() < 2
            || self.alphas.is_empty()
            || self
                .alphas
                .iter()
                .any(|&a| !a.is_finite() || a < 0. || (cv.is_none() && a == 0.))
        {
            return Err(
                "need two rows and finite nonnegative penalties, strictly positive for leave-one-out",
            );
        }
        let refit = match response {
            Response::Regression => None,
            _ => SignedColumn::new(&data, self.fit_intercept, 0..data.y.nrows()),
        };
        if let Some(count) = cv {
            if self.store_cv_results || self.alpha_per_target {
                return Err(
                    "storing deleted errors and per-target selection require leave-one-out",
                );
            }
            let plan = Plan::new(data.y.nrows(), count, splits)?;
            self.fold_scores(&data, response, plan, refit)
        } else {
            press::fit(&data, self, refit)
        }
    }

    pub(super) fn finish(
        &self,
        scores: Matrix,
        cv_results: Option<Array3<f64>>,
        fit: impl FnOnce(&Vector) -> Result<MultiLinearModel>,
    ) -> Result<RidgeSelection<MultiLinearModel>> {
        if scores.iter().any(|v| !v.is_finite()) {
            return Err("nonfinite ridge validation score");
        }
        let selected = scores.map_axis(Axis(0), argmax);
        let alpha = selected.mapv(|i| self.alphas[i]);
        let best_score = Vector::from_shape_fn(selected.len(), |j| scores[[selected[j], j]]);
        Ok(RidgeSelection {
            model: fit(&alpha)?,
            alpha,
            best_score,
            scores,
            cv_results,
        })
    }

    fn fold_scores(
        &self,
        data: &RegressionData<'_>,
        response: Response<'_>,
        plan: Plan<'_>,
        refit: Option<SignedColumn>,
    ) -> Result<RidgeSelection<MultiLinearModel>> {
        let n = data.y.nrows();
        let folds = plan.tests(match response {
            Response::Classes(y) => Some(y),
            _ => None,
        })?;
        let mut scores = Matrix::zeros((self.alphas.len(), 1));
        let solve = |rows: &[usize], a| data.ridge(rows, self.fit_intercept, tolerance(data.x), a);
        let mut held_out = Vec::new();
        let mut complement = Vec::new();
        for f in 0..plan.count {
            let (train, test) = folds.rows(f);
            if matches!(response, Response::Regression) && test.len() < 2 {
                return Err("R² requires at least two samples per validation fold");
            }
            let train = train.unwrap_or_else(|| {
                held_out.resize(n, false);
                for &i in test {
                    held_out[i] = true;
                }
                complement.clear();
                complement.extend((0..n).filter(|&i| !held_out[i]));
                for &i in test {
                    held_out[i] = false;
                }
                &complement
            });
            let truth = data.y.select(Axis(0), test);
            let weights =
                Vector::from_iter(test.iter().map(|&i| data.weights.map_or(1., |w| w[i])));
            let mass = weights.sum();
            if !mass.is_finite() || mass <= 0. {
                return Err("each validation fold needs positive finite weight");
            }
            let mut pred = Matrix::zeros(truth.dim());
            let column = match response {
                Response::Regression => None,
                _ => SignedColumn::new(data, self.fit_intercept, train.iter().copied()),
            };
            let products = self
                .alphas
                .iter()
                .any(|&a| a > 0.)
                .then(|| press::TallRidge::new(data, self.fit_intercept, Some(train)))
                .flatten();
            let mut validation = None;
            for (a, &alpha) in self.alphas.iter().enumerate() {
                if let Features::Dense(x) = data.x
                    && let Some(fit) = products.as_ref().and_then(|p| p.solve(alpha))
                {
                    let queries = validation.get_or_insert_with(|| x.select(Axis(0), test));
                    pred = fit.predict(&*queries)?;
                } else {
                    let fit = column
                        .as_ref()
                        .and_then(|c| c.solve(alpha))
                        .map_or_else(|| solve(train, alpha), Ok)?;
                    for (&i, mut row) in test.iter().zip(pred.rows_mut()) {
                        row.assign(&fit.intercept);
                        data.x
                            .visit(i, |j, v| row.scaled_add(v, &fit.coef.column(j)));
                    }
                }
                let score = match response {
                    Response::Regression => {
                        RegressionStats::from_weighted(&truth, &pred, &weights)?
                            .score(RegressionMetric::R2)?
                    }
                    Response::Classes(_) | Response::Indicators => {
                        crate::check(&pred, truth.ncols())?;
                        truth
                            .rows()
                            .into_iter()
                            .zip(pred.rows())
                            .zip(&weights)
                            .filter_map(|((t, p), &w)| {
                                let hit = if matches!(response, Response::Indicators) {
                                    t.iter().zip(p).all(|(&a, &b)| (a > 0.) == (b > 0.))
                                } else {
                                    winner(t) == winner(p)
                                };
                                hit.then_some(w)
                            })
                            .sum::<f64>()
                            / mass
                    }
                };
                scores[[a, 0]] += score / plan.count as f64;
            }
        }
        self.finish(scores, None, |alpha| {
            refit
                .and_then(|c| c.solve(alpha[0]))
                .or_else(|| press::tall_ridge(data, self.fit_intercept, alpha[0]))
                .map_or_else(|| data.full_ridge(self.fit_intercept, alpha[0]), Ok)
        })
    }
}

impl RidgeClassifierCV {
    pub fn new(alphas: impl Into<Vec<f64>>) -> Self {
        Self {
            alphas: alphas.into(),
            ..Self::default()
        }
    }
    pub fn fit<'a>(
        &self,
        x: impl Into<Features<'a>>,
        y: &Labels,
    ) -> Result<RidgeSelection<RidgeDecision>> {
        self.train(x.into(), y, None, None)
    }
    pub fn fit_with_sample_weight<'a>(
        &self,
        x: impl Into<Features<'a>>,
        y: &Labels,
        w: &Vector,
    ) -> Result<RidgeSelection<RidgeDecision>> {
        self.train(x.into(), y, Some(w), None)
    }
    /// Use caller-supplied folds in place of the default stratification.
    pub fn fit_with_splits<'a>(
        &self,
        x: impl Into<Features<'a>>,
        y: &Labels,
        splits: &[Split],
        w: Option<&Vector>,
    ) -> Result<RidgeSelection<RidgeDecision>> {
        self.train(x.into(), y, w, Some(splits))
    }

    /// Choose one penalty for all indicator columns. With `cv=None`,
    /// minimize the mean deleted squared error across signed memberships.
    pub fn fit_multilabel<'a>(
        &self,
        x: impl Into<Features<'a>>,
        y: &Array2<usize>,
        weights: Option<&Vector>,
    ) -> Result<RidgeSelection<MultilabelRidgeDecision>> {
        self.multilabel(x.into(), y, weights, None)
    }

    /// Maximize the mean weighted subset accuracy over the supplied folds.
    pub fn fit_multilabel_with_splits<'a>(
        &self,
        x: impl Into<Features<'a>>,
        y: &Array2<usize>,
        splits: &[Split],
        weights: Option<&Vector>,
    ) -> Result<RidgeSelection<MultilabelRidgeDecision>> {
        self.multilabel(x.into(), y, weights, Some(splits))
    }

    fn multilabel(
        &self,
        x: Features<'_>,
        y: &Array2<usize>,
        weights: Option<&Vector>,
        splits: Option<&[Split]>,
    ) -> Result<RidgeSelection<MultilabelRidgeDecision>> {
        let (targets, weights) = indicators(x.shape().0, y, weights, self.balanced)?;
        let data = RegressionData::new(x, targets.view(), Some(&weights))?;
        Ok(self
            .grid()
            .select(data, Response::Indicators, splits)?
            .map(|model| MultilabelRidgeDecision { model }))
    }

    fn train(
        &self,
        x: Features<'_>,
        y: &Labels,
        w: Option<&Vector>,
        splits: Option<&[Split]>,
    ) -> Result<RidgeSelection<RidgeDecision>> {
        let Signed {
            classes,
            targets,
            weights,
        } = Signed::new(x.shape().0, y, w, self.balanced)?;
        let data = RegressionData::new(x, targets.view(), Some(&weights))?;
        Ok(self
            .grid()
            .select(data, Response::Classes(y), splits)?
            .map(|model| RidgeDecision { model, classes }))
    }

    fn grid(&self) -> RidgeCV {
        RidgeCV {
            alphas: self.alphas.clone(),
            fit_intercept: self.fit_intercept,
            cv: self.cv,
            store_cv_results: self.store_cv_results,
            alpha_per_target: false,
        }
    }
}
