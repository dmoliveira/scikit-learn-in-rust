//! Center and scale sparse L2 search directions without transforming the data.
use super::{
    Features, Labels, LogisticModel, LogisticRegression, Matrix, Result, Training, Vector,
};
use crate::{csr::CsrMatrix, lbfgs::InitialInverse};

/// Initial inverse-Hessian approximation used in logistic L-BFGS.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum LogisticPreconditioner {
    /// The standard unscaled recursion used by [`LogisticRegression::fit`].
    #[default]
    Identity,
    /// Experimental implicit centering and diagonal scaling for binary
    /// CSR inputs with a free intercept and a strictly positive L2 penalty.
    CenteredDiagonal,
}

/// Diagnostics from [`LogisticRegression::fit_with_preconditioner`].
#[derive(Debug)]
pub struct LogisticFit {
    /// Ordinary fitted model in the input coordinates.
    pub model: LogisticModel,
    /// Actual choice after checking the input and penalty.
    pub preconditioner: LogisticPreconditioner,
    /// Objective and gradient calls including the initial point and rejected trials.
    pub evaluations: usize,
}

struct Centered {
    mean: Vec<f64>,
    scale_squared: Vec<f64>,
}

impl Centered {
    fn new(x: &CsrMatrix, weights: &Vector, alpha: f64) -> Option<Self> {
        let mass = weights.sum();
        let p = x.shape().1;
        let mut mean = vec![0.; p];
        let mut present = vec![0.; p];
        for (i, &weight) in weights.iter().enumerate() {
            if weight == 0. {
                continue;
            }
            for (j, value) in x.row(i) {
                mean[j] += weight * value;
                present[j] += weight;
            }
        }
        for v in &mut mean {
            *v /= mass;
        }
        // Include implicit zeros without visiting them. A second pass over
        // stored entries avoids subtracting two nearly equal raw moments.
        let mut scatter = present;
        for (s, &m) in scatter.iter_mut().zip(&mean) {
            *s = (mass - *s).max(0.) * m * m;
        }
        for (i, &weight) in weights.iter().enumerate() {
            if weight == 0. {
                continue;
            }
            for (j, value) in x.row(i) {
                let d = value - mean[j];
                scatter[j] += weight * d * d;
            }
        }
        // At zero logits the Bernoulli curvature is 1/4. Normalize relative
        // to a centered column with unit variance in the original L2 objective.
        for s in &mut scatter {
            *s = (0.25 * mass + alpha) / (0.25 * *s + alpha);
            if !s.is_finite() || *s <= 0. {
                return None;
            }
        }
        Some(Self {
            mean,
            scale_squared: scatter,
        })
    }
}

// For slopes w = D u and bias b = a - mean' w, B maps (u, a) to (w, b).
// Applying B B' as the initial inverse keeps steps, gradients, warm starts
// and convergence tests in public coordinates. No centered matrix is built.
impl InitialInverse for Centered {
    fn apply(&self, v: &mut [f64]) {
        let (bias, slopes) = v.split_last_mut().unwrap();
        let mut correction = 0.;
        for ((s, &m), &d2) in slopes.iter_mut().zip(&self.mean).zip(&self.scale_squared) {
            *s = (*s - m * *bias) * d2;
            correction += m * *s;
        }
        *bias -= correction;
    }

    fn quadratic(&self, v: &[f64]) -> f64 {
        let (&bias, slopes) = v.split_last().unwrap();
        let mut norm = bias * bias;
        for ((&s, &m), &d2) in slopes.iter().zip(&self.mean).zip(&self.scale_squared) {
            let g = s - m * bias;
            norm += g * d2 * g;
        }
        norm
    }
}

impl LogisticRegression {
    /// Like [`Self::fit_from`], with an explicit initial inverse Hessian
    /// and an objective evaluation count. Regularization, stopping and all
    /// public model values use the original features.
    ///
    /// `CenteredDiagonal` uses two extra passes over the stored entries
    /// and two vectors of feature width. This can cost more on a problem
    /// that already converges quickly. The report records `Identity` for
    /// dense data, multiclass targets, disabled intercepts, zero or mixed
    /// penalties, or unrepresentable scales. Invalid inputs still fail.
    ///
    /// ```
    /// use sklearn_rust::{array, csr::Features,
    ///     linear_model::{LogisticPreconditioner, LogisticRegression}};
    /// let x = Features::from(&array![[1., 0.], [0., 0.], [0., 1.], [0., 1.]]).to_csr()?;
    /// let fit = LogisticRegression::new().fit_with_preconditioner(
    ///     &x, &array![0, 0, 1, 1], None, 0., None, LogisticPreconditioner::CenteredDiagonal,
    /// )?;
    /// assert_eq!(fit.preconditioner, LogisticPreconditioner::CenteredDiagonal);
    /// assert!(fit.evaluations > fit.model.n_iter);
    /// # Ok::<_, sklearn_rust::Error>(())
    /// ```
    pub fn fit_with_preconditioner<'a>(
        &self,
        x: impl Into<Features<'a>>,
        y: &Labels,
        weights: Option<&Vector>,
        l1_ratio: f64,
        start: Option<(&Matrix, &Vector)>,
        requested: LogisticPreconditioner,
    ) -> Result<LogisticFit> {
        let objective = self.prepare(x.into(), y, weights)?;
        let init = objective.initial(start)?;
        let initial = match (requested, objective.x) {
            (LogisticPreconditioner::CenteredDiagonal, Features::Sparse(csr))
                if objective.outputs == 1
                    && self.fit_intercept
                    && self.alpha > 0.
                    && l1_ratio == 0. =>
            {
                Centered::new(csr, &objective.weights, self.alpha)
            }
            _ => None,
        };
        let (solution, evaluations) = objective.solve_with_inverse(
            Training {
                weights: &objective.weights,
                rows: None,
            },
            self.alpha,
            l1_ratio,
            init,
            self.max_iter,
            initial.as_ref().map(|h| h as &dyn InitialInverse),
        )?;
        Ok(LogisticFit {
            model: objective.model(solution, self.max_iter),
            preconditioner: if initial.is_some() {
                requested
            } else {
                LogisticPreconditioner::Identity
            },
            evaluations,
        })
    }
}
