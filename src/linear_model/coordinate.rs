use super::{LinearModel, MultiLinearModel};
use crate::{Axis, Matrix, Result, Vector, csr::Features, mt19937::Mt19937};
use std::ops::Deref;

mod cv;
mod design;
mod solver;
pub use cv::{
    AlphaGrid, CoordinateSelection, ElasticNetCV, LassoCV, MultiTaskElasticNetCV, MultiTaskLassoCV,
    PathOptions, PenaltyPath,
};
use solver::Solver;

/// Feature visits in one sweep of Lasso or ElasticNet, including joint fits.
///
/// ```
/// use sklearn_rust::{Matrix, array, linear_model::{CoordinateOrder, Lasso}};
/// let x = Matrix::eye(4);
/// let y = array![1., 2., 3., 4.];
/// let cfg = Lasso::new().with_fit_intercept(false).with_alpha(0.0625).with_max_iter(1);
/// let fit = cfg.fit_with_order(&x, &y, None, CoordinateOrder::Random(0))?;
/// // One sweep visits features 1, 2, 2, 3. Feature 0 still needs an update.
/// assert_eq!(fit.coef, array![0., 1.75, 2.75, 3.75]);
/// assert!(!fit.converged);
/// # Ok::<_, sklearn_rust::Error>(())
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CoordinateOrder {
    /// Visit every column in order. This is the default for `fit`.
    #[default]
    Cyclic,
    /// Draw as many columns as there are features, with replacement.
    /// A joint fit updates every response for the chosen feature at once.
    Random(u32),
}

impl CoordinateOrder {
    // Each penalty gets a fresh stream, so a change in its iteration count
    // cannot change the draws for the next penalty on the path.
    fn seeds(self) -> impl Iterator<Item = u32> {
        let mut rng = match self {
            Self::Cyclic => None,
            Self::Random(seed) => Some(Mt19937::new(seed)),
        };
        std::iter::from_fn(move || {
            rng.as_mut()
                .map(|r| (r.interval(i32::MAX as usize - 1) as u32).max(1))
        })
    }
}

/// Coordinate descent for
/// `||y-Xw||²/(2n) + alpha * (l1_ratio * ||w||₁ + (1-l1_ratio) * ||w||²/2)`.
///
/// Lasso and ElasticNet, including joint fits and cross-validation, normalize
/// sample weights to mean one before taking square roots. All nonzero entries
/// must share a sign, and each training and validation set needs a contributor.
#[derive(Clone, Copy, Debug)]
pub struct ElasticNet {
    pub alpha: f64,
    pub l1_ratio: f64,
    pub fit_intercept: bool,
    pub max_iter: usize,
    pub tol: f64,
    pub positive: bool,
}

impl Default for ElasticNet {
    fn default() -> Self {
        Self {
            alpha: 1.,
            l1_ratio: 0.5,
            fit_intercept: true,
            max_iter: 1000,
            tol: 1e-4,
            positive: false,
        }
    }
}

/// L1-only regression. Intercepts are never penalized.
#[derive(Clone, Copy, Debug)]
pub struct Lasso(ElasticNet);
impl Default for Lasso {
    fn default() -> Self {
        Self(ElasticNet::default().with_l1_ratio(1.))
    }
}

/// Joint regression with a sum of feature-wise coefficient norms and an
/// optional squared Frobenius penalty. Each feature is updated across all
/// responses in one block.
#[derive(Clone, Copy, Debug, Default)]
pub struct MultiTaskElasticNet(ElasticNet);

/// Joint Lasso regression, encouraging the same features across targets.
#[derive(Clone, Copy, Debug)]
pub struct MultiTaskLasso(ElasticNet);

impl Default for MultiTaskLasso {
    fn default() -> Self {
        Self(Lasso::default().0)
    }
}

/// A linear predictor and an optimization certificate. A truncated run still
/// returns its last iterate; inspect `converged` before using its coefficients.
#[derive(Debug)]
pub struct CoordinateFit {
    pub model: LinearModel,
    pub n_iter: usize,
    pub dual_gap: f64,
    pub converged: bool,
}

impl Deref for CoordinateFit {
    type Target = LinearModel;
    fn deref(&self) -> &Self::Target {
        &self.model
    }
}

/// One independent coordinate-descent solution per response. The model has
/// one coefficient row per target. Diagnostics follow the same order.
///
/// ```
/// use sklearn_rust::{array, linear_model::Lasso};
/// let x = array![[-1.,0.], [1.,0.], [0.,-1.], [0.,1.]];
/// let y = array![[-1.,-2.], [1.,2.], [0.,-1.], [0.,1.]];
/// let fit = Lasso::new().with_alpha(0.125).fit_multiple(&x, &y, None)?;
/// assert_eq!(fit.coef, array![[0.75,0.], [1.75,0.75]]);
/// assert_eq!(fit.converged, [true, true]);
/// assert_eq!(fit.predict(&array![[1.,1.]])?, array![[0.75,2.5]]);
/// # Ok::<_, sklearn_rust::Error>(())
/// ```
#[derive(Debug)]
pub struct MultiCoordinateFit {
    pub model: MultiLinearModel,
    pub n_iter: Vec<usize>,
    pub dual_gap: Vector,
    pub converged: Vec<bool>,
}

impl Deref for MultiCoordinateFit {
    type Target = MultiLinearModel;
    fn deref(&self) -> &Self::Target {
        &self.model
    }
}

impl MultiCoordinateFit {
    /// Uniform mean of the per-target R² scores.
    pub fn score<'a>(&self, x: impl Into<Features<'a>>, y: &Matrix) -> Result<f64> {
        use crate::metrics::native::{RegressionMetric, RegressionStats};
        RegressionStats::from_batch(y, &self.predict(x)?)?.score(RegressionMetric::R2)
    }
}

#[derive(Debug)]
pub struct MultiTaskFit {
    /// One row per target and one column per input feature.
    pub coef: Matrix,
    pub intercept: Vector,
    pub n_iter: usize,
    pub dual_gap: f64,
    pub converged: bool,
}

impl MultiTaskFit {
    /// Mean of the individual targets' coefficients of determination.
    pub fn score<'a>(&self, x: impl Into<Features<'a>>, y: &Matrix) -> Result<f64> {
        use crate::metrics::native::{RegressionMetric, RegressionStats};
        RegressionStats::from_batch(y, &self.predict(x)?)?.score(RegressionMetric::R2)
    }

    pub fn predict<'a>(&self, x: impl Into<Features<'a>>) -> Result<Matrix> {
        super::least_squares::predict(x.into(), &self.coef, &self.intercept)
    }

    fn single(self) -> CoordinateFit {
        CoordinateFit {
            model: LinearModel {
                coef: self.coef.index_axis_move(Axis(0), 0),
                intercept: self.intercept[0],
            },
            n_iter: self.n_iter,
            dual_gap: self.dual_gap,
            converged: self.converged,
        }
    }
}

macro_rules! setters {
    ($($method:ident: $field:ident: $ty:ty),+) => {
        impl ElasticNet {
            pub fn new() -> Self { Self::default() }
            $(pub fn $method(mut self, value:$ty) -> Self { self.$field = value; self })+
        }
        impl Lasso {
            pub fn new() -> Self { Self::default() }
            $(pub fn $method(mut self, value:$ty) -> Self { self.0.$field = value; self })+
        }
        impl MultiTaskElasticNet {
            pub fn new() -> Self { Self::default() }
            $(pub fn $method(mut self, value:$ty) -> Self { self.0.$field = value; self })+
        }
        impl MultiTaskLasso {
            pub fn new() -> Self { Self::default() }
            $(pub fn $method(mut self, value:$ty) -> Self { self.0.$field = value; self })+
        }
    };
}
setters!(with_alpha:alpha:f64, with_fit_intercept:fit_intercept:bool, with_tol:tol:f64,
         with_max_iter:max_iter:usize);

impl Lasso {
    pub fn with_positive(mut self, positive: bool) -> Self {
        self.0.positive = positive;
        self
    }
    pub fn fit<'a>(&self, x: impl Into<Features<'a>>, y: &Vector) -> Result<CoordinateFit> {
        self.0.fit(x, y)
    }
    pub fn fit_with_sample_weight<'a>(
        &self,
        x: impl Into<Features<'a>>,
        y: &Vector,
        w: &Vector,
    ) -> Result<CoordinateFit> {
        self.0.fit_with_sample_weight(x, y, w)
    }

    /// Choose a feature order and optional sample weights.
    pub fn fit_with_order<'a>(
        &self,
        x: impl Into<Features<'a>>,
        y: &Vector,
        weights: Option<&Vector>,
        order: CoordinateOrder,
    ) -> Result<CoordinateFit> {
        self.0.fit_with_order(x, y, weights, order)
    }

    /// Start from a previous coefficient vector. See [`ElasticNet::fit_from`].
    pub fn fit_from<'a>(
        &self,
        x: impl Into<Features<'a>>,
        y: &Vector,
        weights: Option<&Vector>,
        order: CoordinateOrder,
        start: Option<&Vector>,
    ) -> Result<CoordinateFit> {
        self.0.fit_from(x, y, weights, order, start)
    }

    /// Fit each target separately with the same L1 penalty and optional row weights.
    /// Use [`MultiTaskLasso`] for a penalty that couples the targets.
    pub fn fit_multiple<'a>(
        &self,
        x: impl Into<Features<'a>>,
        y: &Matrix,
        weights: Option<&Vector>,
    ) -> Result<MultiCoordinateFit> {
        self.0.fit_multiple(x, y, weights)
    }

    /// Fit each response independently, restarting the chosen order for each.
    pub fn fit_multiple_with_order<'a>(
        &self,
        x: impl Into<Features<'a>>,
        y: &Matrix,
        weights: Option<&Vector>,
        order: CoordinateOrder,
    ) -> Result<MultiCoordinateFit> {
        self.0.fit_multiple_with_order(x, y, weights, order)
    }

    /// Start each response from its own row of coefficients.
    pub fn fit_multiple_from<'a>(
        &self,
        x: impl Into<Features<'a>>,
        y: &Matrix,
        weights: Option<&Vector>,
        order: CoordinateOrder,
        start: Option<&Matrix>,
    ) -> Result<MultiCoordinateFit> {
        self.0.fit_multiple_from(x, y, weights, order, start)
    }
}

impl ElasticNet {
    pub fn with_positive(mut self, positive: bool) -> Self {
        self.positive = positive;
        self
    }

    pub fn with_l1_ratio(mut self, ratio: f64) -> Self {
        self.l1_ratio = ratio;
        self
    }

    pub fn fit<'a>(&self, x: impl Into<Features<'a>>, y: &Vector) -> Result<CoordinateFit> {
        self.fit_with_order(x, y, None, CoordinateOrder::Cyclic)
    }
    /// A common nonzero factor, including −1, cancels during normalization.
    pub fn fit_with_sample_weight<'a>(
        &self,
        x: impl Into<Features<'a>>,
        y: &Vector,
        w: &Vector,
    ) -> Result<CoordinateFit> {
        self.fit_with_order(x, y, Some(w), CoordinateOrder::Cyclic)
    }

    /// Fit a matrix of targets with independent penalties and stopping tests.
    /// Dense and CSR inputs share a single prepared design across the solves.
    /// Use [`MultiTaskElasticNet`] to penalize feature norms across targets.
    pub fn fit_multiple<'a>(
        &self,
        x: impl Into<Features<'a>>,
        y: &Matrix,
        weights: Option<&Vector>,
    ) -> Result<MultiCoordinateFit> {
        self.fit_multiple_with_order(x, y, weights, CoordinateOrder::Cyclic)
    }

    /// Fit each response independently, restarting the chosen order for each.
    pub fn fit_multiple_with_order<'a>(
        &self,
        x: impl Into<Features<'a>>,
        y: &Matrix,
        weights: Option<&Vector>,
        order: CoordinateOrder,
    ) -> Result<MultiCoordinateFit> {
        self.fit_multiple_from(x, y, weights, order, None)
    }

    /// Initialize independent fits with one coefficient row per target,
    /// in the same order as [`MultiCoordinateFit::model`]. Each response
    /// gets a fresh iteration budget and stopping test.
    pub fn fit_multiple_from<'a>(
        &self,
        x: impl Into<Features<'a>>,
        y: &Matrix,
        weights: Option<&Vector>,
        order: CoordinateOrder,
        start: Option<&Matrix>,
    ) -> Result<MultiCoordinateFit> {
        Solver::independent(x.into(), y, weights, *self, order, start)
    }

    /// Choose a feature order and optional sample weights.
    pub fn fit_with_order<'a>(
        &self,
        x: impl Into<Features<'a>>,
        y: &Vector,
        weights: Option<&Vector>,
        order: CoordinateOrder,
    ) -> Result<CoordinateFit> {
        self.fit_from(x, y, weights, order, None)
    }

    /// Start from one finite slope per feature, or from zero with `None`.
    /// The current rows and weights determine the intercept, residual and
    /// tolerance. A new fit restarts the feature order and iteration counter.
    /// Zero-norm columns start at zero, as do negative slopes under positivity.
    ///
    /// ```
    /// use sklearn_rust::{array, linear_model::{CoordinateOrder, Lasso}};
    /// let x = array![[1., 1.], [1., 0.], [0., 1.], [0., 0.]];
    /// let y = array![4., 2., 1., 0.];
    /// let cfg = Lasso::new().with_alpha(0.125).with_fit_intercept(false).with_max_iter(1);
    /// let first = cfg.fit(&x, &y)?;
    /// let second = cfg.fit_from(&x, &y, None, CoordinateOrder::Cyclic, Some(&first.coef))?;
    /// assert_eq!(first.coef, array![2.75, 0.875]);
    /// assert_eq!(second.coef, array![2.3125, 1.09375]);
    /// # Ok::<_, sklearn_rust::Error>(())
    /// ```
    pub fn fit_from<'a>(
        &self,
        x: impl Into<Features<'a>>,
        y: &Vector,
        weights: Option<&Vector>,
        order: CoordinateOrder,
        start: Option<&Vector>,
    ) -> Result<CoordinateFit> {
        Ok(Solver::train(
            x.into(),
            y.view().insert_axis(Axis(1)),
            weights,
            *self,
            order,
            start.map(|v| v.view().insert_axis(Axis(0))),
        )?
        .single())
    }
}

impl MultiTaskElasticNet {
    pub fn with_l1_ratio(mut self, ratio: f64) -> Self {
        self.0.l1_ratio = ratio;
        self
    }
}

macro_rules! joint {
    ($name:ident) => {
        impl $name {
            pub fn fit<'a>(&self, x: impl Into<Features<'a>>, y: &Matrix) -> Result<MultiTaskFit> {
                self.fit_with_order(x, y, None, CoordinateOrder::Cyclic)
            }
            pub fn fit_with_sample_weight<'a>(
                &self,
                x: impl Into<Features<'a>>,
                y: &Matrix,
                w: &Vector,
            ) -> Result<MultiTaskFit> {
                self.fit_with_order(x, y, Some(w), CoordinateOrder::Cyclic)
            }
            /// Choose the order of feature blocks and optional sample weights.
            pub fn fit_with_order<'a>(
                &self,
                x: impl Into<Features<'a>>,
                y: &Matrix,
                weights: Option<&Vector>,
                order: CoordinateOrder,
            ) -> Result<MultiTaskFit> {
                self.fit_from(x, y, weights, order, None)
            }
            /// Start from a finite targets-by-features matrix, or zero with
            /// `None`. Recompute the intercept and optimize all targets jointly.
            pub fn fit_from<'a>(
                &self,
                x: impl Into<Features<'a>>,
                y: &Matrix,
                weights: Option<&Vector>,
                order: CoordinateOrder,
                start: Option<&Matrix>,
            ) -> Result<MultiTaskFit> {
                Solver::train(
                    x.into(),
                    y.view(),
                    weights,
                    self.0,
                    order,
                    start.map(|slopes| slopes.view()),
                )
            }
        }
    };
}
joint!(MultiTaskElasticNet);
joint!(MultiTaskLasso);
