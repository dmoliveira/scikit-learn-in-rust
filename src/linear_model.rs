//! Least squares, additive ridge statistics and sparse coordinate descent.
use crate::{Axis, Labels, Matrix, Result, Vector, csr::Features, reduction::roundoff};
use nalgebra::{DMatrix, DVector};
use ndarray::{ArrayView1, ArrayView2, Zip, linalg::general_mat_mul, s};
use rayon::prelude::*;

mod active;
mod pursuit;
pub use pursuit::{
    OrthogonalMatchingPursuit, OrthogonalMatchingPursuitCV, PursuitFit, PursuitPath,
    PursuitSelection,
};
mod coordinate;
pub use coordinate::{
    AlphaGrid, CoordinateFit, CoordinateOrder, CoordinateSelection, ElasticNet, ElasticNetCV,
    Lasso, LassoCV, MultiCoordinateFit, MultiTaskElasticNet, MultiTaskElasticNetCV, MultiTaskFit,
    MultiTaskLasso, MultiTaskLassoCV, PathOptions, PenaltyPath,
};
mod bayesian;
pub use bayesian::{ARDRegression, BayesianFit, BayesianOptions, BayesianRidge};
#[cfg(feature = "serde")]
mod checkpoint;
mod glm;
pub use glm::{GammaRegressor, GlmFit, GlmOptions, Link, PoissonRegressor, TweedieRegressor};
mod grouped_ridge;
pub use grouped_ridge::{ConditionalGroupedRidge, GroupOffset, GroupedRidge};
mod logistic;
pub use logistic::{
    LogisticFit, LogisticModel, LogisticPreconditioner, LogisticRegression, LogisticRegressionCV,
    LogisticScore, LogisticSelection, OffsetLogisticModel,
};
mod lars;
pub use lars::{Lars, LarsKnot, LarsOptions, LarsPath, LassoLars};
mod least_squares;
pub use least_squares::{LinearRegression, LsqrDiagnostics, MultiLinearModel};
mod ridge;
pub use ridge::{
    IndicatorCodes, MultilabelRidgeDecision, RidgeCV, RidgeClassifier, RidgeClassifierCV,
    RidgeDecision, RidgeSelection,
};
mod robust;
pub use robust::{
    HuberFit, HuberRegressor, QuantileFit, QuantileRegressor, RANSACRegressor, RansacFit,
    RansacLoss, TheilSenFit, TheilSenOptions, TheilSenRegressor,
};
mod selection;
pub use selection::{LarsCV, LarsCriterion, LarsSelection, LassoLarsCV, LassoLarsIC};
mod stochastic;
pub use stochastic::{
    SGDClassifier, SGDOneClassSVM, SGDRegressor, SgdBatch, SgdClassWeight, SgdClassifierFit,
    SgdLoss, SgdOptions, SgdOutlierFit, SgdPenalty, SgdRate, SgdRegressorFit,
};

#[cfg(feature = "full")]
pub use ferrolearn_linear as backend;
#[cfg(feature = "full")]
pub use ferrolearn_linear::sgd;

// The same 31-bit xorshift draws drive SGD row permutations and random
// coordinate updates. Keep all 32 state bits between draws.
fn random_index(state: &mut u32, width: usize) -> usize {
    *state ^= *state << 13;
    *state ^= *state >> 17;
    *state ^= *state << 5;
    (*state & 0x7fff_ffff) as usize % width
}

/// Why an iterative solver returned a model. Invalid inputs return `Err`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum SolverStop {
    /// The solver's stopping test passed, possibly on the last allowed step.
    Converged,
    /// The iteration budget ended before the stopping test passed.
    IterationLimit,
    /// The solver could not take another step at the current precision.
    Stalled,
    /// SGD completed the requested epochs with tolerance checks disabled.
    FixedEpochs,
    /// A single online batch was processed.
    PartialFit,
    /// Cross-validation evaluated the averaged model without refitting.
    Evaluated,
}

// CSR shape metadata can describe more columns than a dense parameter
// vector can hold. Include a bias only when it shares the slope storage.
fn parameter_count(features: usize, intercept: bool, outputs: usize) -> Result<usize> {
    features
        .checked_add(usize::from(intercept))
        .and_then(|width| width.checked_mul(outputs))
        .filter(|&len| len <= isize::MAX as usize / size_of::<f64>())
        .ok_or("too many features for linear model")
}

#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct LinearModel {
    pub coef: Vector,
    pub intercept: f64,
}

impl LinearModel {
    /// Predict one dense observation without allocating an output vector.
    /// Accepts a borrowed slice or an ndarray row, including strided views.
    /// Nonfinite products or sums trigger an exact retry. A prediction
    /// outside the finite range of `f64` returns an error.
    ///
    /// ```
    /// use sklearn_rust::{array, linear_model::SGDRegressor};
    /// let x = array![[1., 0.], [0., 1.]];
    /// let fit = SGDRegressor::default().partial_fit(&x, &array![3., 2.], None)?;
    /// let next = fit.predict_one(&[1., 0.])?;
    /// assert_eq!(next, fit.predict_one(x.row(0))?);
    /// # Ok::<(), &'static str>(())
    /// ```
    pub fn predict_one<'a>(&self, row: impl Into<ArrayView1<'a, f64>>) -> Result<f64> {
        let row = row.into();
        if row.is_empty() || row.len() != self.coef.len() {
            return Err("expected non-empty row with matching feature count");
        }
        if row.iter().any(|v| !v.is_finite()) {
            return Err("X must be finite");
        }
        let value = row.dot(&self.coef) + self.intercept;
        if value.is_finite() {
            return Ok(value);
        }
        crate::binary_units::affine(
            row.iter().copied().zip(self.coef.iter().copied()),
            self.intercept,
        )
    }

    pub fn predict<'a>(&self, x: impl Into<Features<'a>>) -> Result<Vector> {
        self.scores(x.into(), self.intercept)
    }

    fn scores(&self, x: Features<'_>, bias: f64) -> Result<Vector> {
        if x.shape().1 != self.coef.len() {
            return Err("feature count mismatch");
        }
        x.validate(|_| true)?;
        let mut scores = match x {
            Features::Dense(x) => x.dot(&self.coef),
            Features::Sparse(x) => Vector::from_shape_fn(x.shape().0, |i| {
                x.row(i).map(|(j, v)| self.coef[j] * v).sum::<f64>()
            }),
        };
        for (i, score) in scores.iter_mut().enumerate() {
            *score += bias;
            if !score.is_finite() {
                *score = retry_prediction(x, i, self.coef.view(), bias)?;
            }
        }
        Ok(scores)
    }
}

#[cold]
fn retry_prediction(
    x: Features<'_>,
    i: usize,
    coef: ArrayView1<'_, f64>,
    bias: f64,
) -> Result<f64> {
    use crate::binary_units::affine;
    match x {
        Features::Dense(x) => affine(x.row(i).iter().copied().zip(coef.iter().copied()), bias),
        Features::Sparse(x) => affine(x.row(i).map(|(j, v)| (v, coef[j])), bias),
    }
}

/// One-vs-rest perceptron with deterministic sample order and early stopping.
pub struct Perceptron {
    pub max_iter: usize,
}

pub type LinearClassifier = SgdClassifierFit;

impl Perceptron {
    pub fn fit<'a>(&self, x: impl Into<Features<'a>>, y: &Labels) -> Result<LinearClassifier> {
        SGDClassifier {
            loss: SgdLoss::Perceptron,
            options: SgdOptions {
                learning_rate: SgdRate::Constant(1.),
                penalty: SgdPenalty::None,
                shuffle: false,
                tol: None,
                max_iter: self.max_iter,
                ..Default::default()
            },
            ..Default::default()
        }
        .fit(x, y)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Ridge {
    pub alpha: f64,
}

impl Ridge {
    pub fn new(alpha: f64) -> Self {
        Self { alpha }
    }
}

/// Merge independent shards in any fixed order. Stores O(p²) state for p features.
#[derive(Clone, Debug)]
pub struct RidgeStats {
    count: usize,
    mx: Vector,
    my: f64,
    gram: Matrix,
    rhs: Vector,
    tail: MeanCorrection,
}

// A midpoint can fall between adjacent floating-point numbers. Keep the
// lost fraction for later batches as well as for the current centered product.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
struct MeanCorrection {
    x: Vector,
    y: f64,
}

fn add_to_mean(high: &mut f64, low: &mut f64, delta: f64) {
    let sum = *high + delta;
    let residual = *low + roundoff(*high, delta, sum);
    *high = sum + residual;
    *low = roundoff(sum, residual, *high);
}

impl RidgeStats {
    pub fn count(&self) -> usize {
        self.count
    }
    pub fn n_features(&self) -> usize {
        self.mx.len()
    }

    pub fn from_batch(x: &Matrix, y: &Vector) -> Result<Self> {
        if x.is_empty() || x.nrows() != y.len() {
            return Err("expected non-empty X and one target per sample");
        }
        // Bound the number of p² intermediates. Wide matrices stay on one worker.
        let rows = 4096.max(x.nrows().div_ceil(64));
        if x.nrows() <= rows * 2 || x.ncols() > 256 {
            return Self::shard(x.view(), y.view());
        }
        let parts = x
            .axis_chunks_iter(Axis(0), rows)
            .into_par_iter()
            .zip(y.axis_chunks_iter(Axis(0), rows).into_par_iter())
            .map(|(a, b)| Self::shard(a, b))
            .collect::<Result<Vec<_>>>()?;
        // Merge in input order regardless of the number of Rayon workers.
        let mut parts = parts.into_iter();
        let mut stats = parts.next().unwrap();
        for part in parts {
            stats.merge(&part)?;
        }
        Ok(stats)
    }

    fn shard(x: ArrayView2<f64>, y: ArrayView1<f64>) -> Result<Self> {
        if !crate::finite_matrix(x) || y.iter().any(|v| !v.is_finite()) {
            return Err("X and y must be finite");
        }
        // Accumulate deviations, so summing a large common offset cannot
        // introduce spurious variation even in an exactly constant column.
        let base = x.row(0);
        let mut mx = Vector::zeros(x.ncols());
        for row in x.rows() {
            Zip::from(&mut mx)
                .and(row)
                .and(base)
                .for_each(|sum, &v, &origin| *sum += v - origin);
        }
        mx /= x.nrows() as f64;
        let mut low = Vector::zeros(x.ncols());
        Zip::from(&mut mx)
            .and(&mut low)
            .and(base)
            .for_each(|mean, tail, &origin| add_to_mean(mean, tail, origin));
        let (mut my, mut y_low) = (y[0], 0.);
        add_to_mean(
            &mut my,
            &mut y_low,
            y.iter().map(|v| v - y[0]).sum::<f64>() / y.len() as f64,
        );
        // Center before multiplying, even for inputs with large offsets.
        // Reuse at most 128 KiB (or one wide row) for the centered design.
        let p = x.ncols();
        let rows = (16384 / p).clamp(1, x.nrows());
        let mut block = Matrix::zeros((rows, p));
        let mut gram = Matrix::zeros((p, p));
        let mut rhs = Vector::zeros(p);
        let adjusted = low.iter().any(|&v| v != 0.);
        for (features, targets) in x
            .axis_chunks_iter(Axis(0), rows)
            .zip(y.axis_chunks_iter(Axis(0), rows))
        {
            let mut z = block.slice_mut(s![..features.nrows(), ..]);
            let centered = Zip::from(&mut z).and(features).and_broadcast(&mx);
            if adjusted {
                centered
                    .and_broadcast(&low)
                    .for_each(|out, &v, &mean, &tail| *out = (v - mean) - tail);
            } else {
                centered.for_each(|out, &v, &mean| *out = v - mean);
            }
            let b = rhs.as_slice_mut().unwrap();
            for (row, &target) in z.as_slice().unwrap().chunks_exact(p).zip(targets) {
                let residual = (target - my) - y_low;
                for (sum, &value) in b.iter_mut().zip(row) {
                    *sum += value * residual;
                }
            }
            general_mat_mul(1., &z.t(), &z, 1., &mut gram);
        }
        if !crate::finite_matrix(gram.view()) || rhs.iter().any(|v| !v.is_finite()) {
            return Err("ridge statistics overflow; rescale inputs");
        }
        Ok(Self {
            count: x.nrows(),
            gram,
            rhs,
            mx,
            my,
            tail: MeanCorrection { x: low, y: y_low },
        })
    }

    pub fn merge(&mut self, other: &Self) -> Result<()> {
        *self = self.merged(other)?;
        Ok(())
    }

    fn merged(&self, other: &Self) -> Result<Self> {
        if self.mx.len() != other.mx.len() {
            return Err("cannot merge different feature counts");
        }
        let n = self
            .count
            .checked_add(other.count)
            .ok_or("sample count overflow")?;
        let fraction = other.count as f64 / n as f64;
        let weight = self.count as f64 * fraction;
        let mut dx = &other.mx - &self.mx;
        Zip::from(&mut dx)
            .and(&other.tail.x)
            .and(&self.tail.x)
            .for_each(|d, &r, &l| *d += r - l);
        let dy = (other.my - self.my) + (other.tail.y - self.tail.y);
        let mut gram = &self.gram + &other.gram;
        for (i, mut row) in gram.rows_mut().into_iter().enumerate() {
            row.scaled_add(weight * dx[i], &dx);
        }
        let mut rhs = &self.rhs + &other.rhs;
        rhs.scaled_add(weight * dy, &dx);
        if !crate::finite_matrix(gram.view()) || rhs.iter().any(|v| !v.is_finite()) {
            return Err("ridge statistics overflow; rescale inputs");
        }
        let mut mx = self.mx.clone();
        let mut my = self.my;
        let mut tail = self.tail.clone();
        Zip::from(&mut mx)
            .and(&mut tail.x)
            .and(&dx)
            .for_each(|mean, tail, &delta| add_to_mean(mean, tail, fraction * delta));
        add_to_mean(&mut my, &mut tail.y, fraction * dy);
        Ok(Self {
            count: n,
            mx,
            my,
            gram,
            rhs,
            tail,
        })
    }

    pub fn partial_fit(&mut self, x: &Matrix, y: &Vector) -> Result<()> {
        self.merge(&Self::from_batch(x, y)?)
    }

    /// Append observations and return their combined model. The statistics
    /// advance only if both the update and the requested solve succeed.
    /// Use [`Self::partial_fit`] for updates that do not require a solve.
    pub fn partial_fit_and_solve(
        &mut self,
        x: &Matrix,
        y: &Vector,
        alpha: f64,
    ) -> Result<LinearModel> {
        let next = self.merged(&Self::from_batch(x, y)?)?;
        let model = next.solve(alpha)?;
        *self = next;
        Ok(model)
    }

    /// Solve again with a different regularizer without revisiting the samples.
    /// If a pivot is below the resolution of the stored Gram matrix, use a
    /// larger penalty or call [`Ridge::solve`] with the original observations.
    pub fn solve(&self, alpha: f64) -> Result<LinearModel> {
        self.solve_with_scale(alpha, None)
    }

    /// Minimize `sum((y - b - Xw)²) + alpha * ||w||² + strength * ||Dw||²`
    /// for a finite rectangular `factor` D with one column per feature.
    /// Requires positive finite `alpha` and nonnegative finite `strength`.
    /// Zero rows (including a zero-height matrix) add no penalty.
    ///
    /// Each observation in these statistics has unit weight. Neither penalty
    /// affects the sample count or the intercept. Estimate any data-dependent
    /// factor or feature scales inside each training fold. The returned model
    /// predicts in the original input basis. This forms a modified Gram matrix
    /// using O(features²) workspace, without augmenting the training rows.
    ///
    /// ```
    /// use sklearn_rust::{array, linear_model::RidgeStats};
    /// let stats = RidgeStats::from_batch(
    ///     &array![[8.,9.],[9.,8.],[11.,12.],[12.,11.]], &array![2.,2.,8.,8.])?;
    /// let model = stats.solve_with_factor(2., &array![[1., 1.]], 4.)?;
    /// assert!((model.predict_one(&[11.,11.])? - 44./7.).abs() < 1e-12);
    /// # Ok::<_, sklearn_rust::Error>(())
    /// ```
    pub fn solve_with_factor(
        &self,
        alpha: f64,
        factor: &Matrix,
        strength: f64,
    ) -> Result<LinearModel> {
        let p = self.n_features();
        if !alpha.is_finite()
            || alpha <= 0.
            || !strength.is_finite()
            || strength < 0.
            || factor.ncols() != p
            || !crate::finite_matrix(factor.view())
        {
            return Err(
                "expected positive alpha, nonnegative strength and a finite factor with one column per feature",
            );
        }
        if strength == 0. || factor.nrows() == 0 {
            return self.solve(alpha);
        }
        // Scale before forming products: DᵀD may overflow even when its
        // weighted contribution is small. Accumulate separately from XᵀX.
        let root = strength.sqrt();
        let mut gram = Matrix::zeros((p, p));
        let mut scaled = Vector::zeros(p);
        for row in factor.rows() {
            Zip::from(&mut scaled)
                .and(row)
                .for_each(|v, &x| *v = root * x);
            for i in 0..p {
                for j in 0..=i {
                    gram[[i, j]] += scaled[i] * scaled[j];
                }
            }
        }
        for i in 0..p {
            for j in 0..=i {
                let value = gram[[i, j]] + self.gram[[i, j]];
                if !value.is_finite() {
                    return Err("ridge factor overflow; rescale the factor or features");
                }
                gram[[i, j]] = value;
                gram[[j, i]] = value;
            }
        }
        self.solve_system(alpha, &gram, &self.rhs, None, Some(factor))
    }

    /// Solve with the penalty in standardized feature units. Population
    /// scales come from these training statistics, using the same unit
    /// divisor for constant and numerically constant columns as
    /// [`crate::preprocessing::StandardScaler`].
    ///
    /// The returned slopes and intercept operate directly on original
    /// feature values. Like [`Self::solve`], this requires a finite positive
    /// penalty and reports unresolved pivots. The statistics can be reused at
    /// other penalties without keeping or replaying the training rows.
    ///
    /// ```
    /// use sklearn_rust::{array, linear_model::RidgeStats};
    /// let mut stats = RidgeStats::from_batch(&array![[0., 0.], [0., 2000.]], &array![6., 12.])?;
    /// stats.partial_fit(&array![[2., 0.], [2., 2000.]], &array![10., 16.])?;
    /// let model = stats.solve_standardized(4.)?;
    /// assert!((model.predict_one(&[3., 500.])? - 12.25).abs() < 1e-12);
    /// # Ok::<(), sklearn_rust::Error>(())
    /// ```
    pub fn solve_standardized(&self, alpha: f64) -> Result<LinearModel> {
        let scale = Vector::from_shape_fn(self.mx.len(), |j| {
            crate::preprocessing::standard_divisor(self.mx[j], self.gram[[j, j]], self.count as f64)
        });
        self.solve_with_scale(alpha, Some(scale))
    }

    fn solve_with_scale(&self, alpha: f64, scale: Option<Vector>) -> Result<LinearModel> {
        if !alpha.is_finite() || alpha <= 0.0 {
            return Err("streaming ridge requires positive finite alpha");
        }
        let standardized = scale.as_ref().map(|s| {
            let gram = Matrix::from_shape_fn(self.gram.dim(), |(i, j)| {
                let (large, small) = (s[i].max(s[j]), s[i].min(s[j]));
                let value = self.gram[[i, j]];
                // Dividing separately avoids a rounded or overflowing product.
                // If the first division loses significant bits and the second
                // would enlarge the result, divide in the opposite order.
                let first = value / large;
                if first.abs() < f64::MIN_POSITIVE && value != 0. && small < 1. {
                    (value / small) / large
                } else {
                    first / small
                }
            });
            (gram, &self.rhs / s)
        });
        let (gram, rhs) = match &standardized {
            Some((gram, rhs)) => {
                if !crate::finite_matrix(gram.view()) || rhs.iter().any(|x| !x.is_finite()) {
                    return Err("standardized ridge statistics overflow; rescale inputs");
                }
                (gram, rhs)
            }
            None => (&self.gram, &self.rhs),
        };
        self.solve_system(alpha, gram, rhs, scale.as_ref(), None)
    }

    fn solve_system(
        &self,
        alpha: f64,
        gram: &Matrix,
        rhs: &Vector,
        scale: Option<&Vector>,
        penalty: Option<&Matrix>,
    ) -> Result<LinearModel> {
        let p = self.mx.len();
        // For m identical centered features, the optimum splits their total
        // slope s equally. Solve for s with penalty alpha*s²/m. This avoids
        // relying on the difference of two Gram entries to resolve alpha.
        let mut columns: Vec<usize> = Vec::with_capacity(p);
        let mut counts = Vec::with_capacity(p);
        let mut group = Vec::with_capacity(p);
        for j in 0..p {
            let duplicate = columns.iter().position(|&i| {
                rhs[i] == rhs[j]
                    && gram[[i, i]] == gram[[j, j]]
                    && gram[[i, j]] == gram[[j, j]]
                    && gram.row(i) == gram.row(j)
                    // A large common penalty can round different training
                    // columns together. Only merge genuinely shared directions.
                    && penalty.is_none_or(|d| self.gram.row(i) == self.gram.row(j) && d.column(i) == d.column(j))
            });
            let index = duplicate.unwrap_or_else(|| {
                columns.push(j);
                counts.push(0);
                columns.len() - 1
            });
            counts[index] += 1usize;
            group.push(index);
        }
        let q = columns.len();
        let mut a = DMatrix::from_fn(q, q, |i, j| gram[[columns[i], columns[j]]]);
        for i in 0..q {
            a[(i, i)] += alpha / counts[i] as f64;
        }
        let factor = a
            .cholesky()
            .ok_or("ill-conditioned system; increase alpha")?;
        // A tiny positive pivot can be a rounding artifact even when
        // Cholesky succeeds. Compare against that feature's own scale.
        for (i, &j) in columns.iter().enumerate() {
            let pivot = factor.l_dirty()[(i, i)];
            if !pivot.is_finite() || pivot * pivot <= (q as f64 * f64::EPSILON) * gram[[j, j]] {
                return Err("ill-conditioned system; increase alpha");
            }
        }
        let b = DVector::from_iterator(q, columns.iter().map(|&j| rhs[j]));
        let w = factor.solve(&b);
        let mut coef = Vector::from_iter(group.into_iter().map(|i| w[i] / counts[i] as f64));
        if let Some(scale) = scale {
            coef /= scale;
        }
        let intercept = (self.my - self.mx.dot(&coef)) + (self.tail.y - self.tail.x.dot(&coef));
        if !intercept.is_finite() || coef.iter().any(|v| !v.is_finite()) {
            return Err("ridge solution overflow; rescale inputs");
        }
        Ok(LinearModel { intercept, coef })
    }
}

#[cfg(feature = "serde")]
impl serde::Serialize for RidgeStats {
    fn serialize<S: serde::Serializer>(&self, s: S) -> std::result::Result<S::Ok, S::Error> {
        #[derive(serde::Serialize)]
        #[serde(rename = "RidgeStats")]
        struct State<'a> {
            count: usize,
            mx: &'a Vector,
            my: f64,
            gram: &'a Matrix,
            rhs: &'a Vector,
            #[serde(skip_serializing_if = "Option::is_none")]
            tail: Option<&'a MeanCorrection>,
        }
        let include =
            !s.is_human_readable() || self.tail.y != 0. || self.tail.x.iter().any(|&x| x != 0.);
        State {
            count: self.count,
            mx: &self.mx,
            my: self.my,
            gram: &self.gram,
            rhs: &self.rhs,
            tail: include.then_some(&self.tail),
        }
        .serialize(s)
    }
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for RidgeStats {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Self, D::Error> {
        #[derive(serde::Deserialize)]
        struct State {
            count: usize,
            mx: Vector,
            my: f64,
            #[serde(deserialize_with = "crate::matrix_state::read")]
            gram: Matrix,
            rhs: Vector,
            #[serde(default)]
            tail: Option<MeanCorrection>,
        }
        let State {
            count,
            mx,
            my,
            gram,
            rhs,
            tail,
        } = State::deserialize(deserializer)?;
        let p = mx.len();
        let tail = tail.unwrap_or_else(|| MeanCorrection {
            x: Vector::zeros(p),
            y: 0.,
        });
        Self {
            count,
            mx,
            my,
            gram,
            rhs,
            tail,
        }
        .checked()
        .map_err(serde::de::Error::custom)
    }
}

#[cfg(feature = "serde")]
impl RidgeStats {
    /// Read a positional binary record saved through 0.14.0, with
    /// `#[serde(deserialize_with = "RidgeStats::deserialize_legacy")]`.
    /// Named JSON and CBOR fields already default the missing remainder to zero.
    pub fn deserialize_legacy<'de, D: serde::Deserializer<'de>>(
        d: D,
    ) -> std::result::Result<Self, D::Error> {
        #[derive(serde::Deserialize)]
        struct Legacy {
            count: usize,
            mx: Vector,
            my: f64,
            #[serde(deserialize_with = "crate::matrix_state::read")]
            gram: Matrix,
            rhs: Vector,
        }
        let Legacy {
            count,
            mx,
            my,
            gram,
            rhs,
        } = serde::Deserialize::deserialize(d)?;
        let tail = MeanCorrection {
            x: Vector::zeros(mx.len()),
            y: 0.,
        };
        Self {
            count,
            mx,
            my,
            gram,
            rhs,
            tail,
        }
        .checked()
        .map_err(serde::de::Error::custom)
    }

    fn checked(self) -> Result<Self> {
        let Self {
            count,
            mx,
            my,
            gram,
            rhs,
            tail,
        } = &self;
        let p = mx.len();
        if *count == 0
            || p == 0
            || rhs.len() != p
            || tail.x.len() != p
            || my + tail.y != *my
            || mx.iter().zip(&tail.x).any(|(&m, &r)| m + r != m)
            || gram.dim() != (p, p)
            || !my.is_finite()
            || mx.iter().chain(rhs).chain(gram).any(|v| !v.is_finite())
            || gram.diag().iter().any(|&v| v < 0.)
        {
            return Err("invalid ridge sufficient statistics");
        }
        Ok(self)
    }
}
