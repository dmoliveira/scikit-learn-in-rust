//! Nonnegative matrix factorization. Store the two factors as
//! W and Hᵀ internally, so the same subproblem updates either side.
use crate::{Axis, Matrix, Result, Vector, check, csr::Features, mt19937::Mt19937};
use ndarray::{ArrayView2, ArrayViewMut2, Zip, s};

mod init;
mod loss;
mod online;
pub use online::{MiniBatchNMF, OnlineNmf};

type View<'a> = ArrayView2<'a, f64>;
type Mut<'a> = ArrayViewMut2<'a, f64>;

/// Starting factors. `Auto` uses mean-filled NNDSVD when the requested
/// rank fits both dimensions, and seeded random factors otherwise.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum NmfInit {
    #[default]
    Auto,
    Random,
    Nndsvd,
    Nndsvda,
    Nndsvdar,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum NmfSolver {
    #[default]
    CoordinateDescent,
    ShuffledCoordinateDescent,
    Multiplicative,
}

#[derive(Clone, Copy, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct NmfOptions {
    /// Infer from the custom dictionary, or use the input width.
    pub n_components: Option<usize>,
    pub init: NmfInit,
    /// 2 = squared error, 1 = generalized KL, 0 = Itakura–Saito.
    /// Nonpositive values require strictly positive observations.
    pub beta_loss: f64,
    pub max_iter: usize,
    pub tol: f64,
    pub alpha_w: f64,
    /// `None` uses `alpha_w`.
    pub alpha_h: Option<f64>,
    pub l1_ratio: f64,
    pub seed: u32,
}

impl Default for NmfOptions {
    fn default() -> Self {
        Self {
            n_components: None,
            init: NmfInit::Auto,
            beta_loss: 2.,
            max_iter: 200,
            tol: 1e-4,
            alpha_w: 0.,
            alpha_h: None,
            l1_ratio: 0.,
            seed: 0,
        }
    }
}

/// Approximate X by W H with nonnegative weights W and components H.
///
/// ```
/// use sklearn_rust::{array, decomposition::NMF};
/// let x = array![[1.,2.,0.],[0.,0.,3.],[2.,4.,0.]];
/// let (fit, w) = NMF::new(2).fit_transform(&x)?;
/// assert_eq!(fit.components().dim(), (2, 3));
/// assert_eq!(fit.inverse_transform(&w)?.dim(), x.dim());
/// # Ok::<_, sklearn_rust::Error>(())
/// ```
#[derive(Clone, Copy, Debug, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct NMF {
    pub options: NmfOptions,
    pub solver: NmfSolver,
}

#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct NmfModel {
    config: NMF,
    #[cfg_attr(feature = "serde", serde(with = "crate::matrix_state::layout"))]
    components: Matrix,
    pub n_iter: usize,
    pub converged: bool,
    /// Square root of twice the unpenalized beta divergence.
    pub reconstruction_err: f64,
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for NmfModel {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        use serde::de::Error;
        #[derive(serde::Deserialize)]
        #[serde(rename = "NmfModel", deny_unknown_fields)]
        struct State {
            config: NMF,
            #[serde(with = "crate::matrix_state::layout")]
            components: Matrix,
            n_iter: usize,
            converged: bool,
            reconstruction_err: f64,
        }
        let State {
            config,
            components,
            n_iter,
            converged,
            reconstruction_err,
        } = State::deserialize(d)?;
        config.options.validate().map_err(D::Error::custom)?;
        config
            .options
            .check_components(&components)
            .map_err(D::Error::custom)?;
        if (config.solver != NmfSolver::Multiplicative && config.options.beta_loss != 2.)
            || !(1..=config.options.max_iter).contains(&n_iter)
            || !reconstruction_err.is_finite()
            || reconstruction_err < 0.
        {
            return Err(D::Error::custom("invalid fitted NMF state"));
        }
        Ok(Self {
            config,
            components,
            n_iter,
            converged,
            reconstruction_err,
        })
    }
}

#[derive(Clone, Copy)]
struct Batch<'a> {
    x: Features<'a>,
    start: usize,
    len: usize,
}

impl<'a> Batch<'a> {
    fn new(x: Features<'a>, beta: f64) -> Result<Self> {
        x.validate(|&v| v >= 0. && (beta > 0. || v > 0.))?;
        let (len, p) = x.shape();
        if beta <= 0.
            && let Features::Sparse(a) = x
            && len.checked_mul(p) != Some(a.nnz())
        {
            return Err("nonpositive beta loss requires strictly positive input");
        }
        Ok(Self { x, start: 0, len })
    }

    fn width(self) -> usize {
        self.x.shape().1
    }

    fn visit(self, mut f: impl FnMut(usize, usize, f64)) {
        for i in 0..self.len {
            self.x.visit(self.start + i, |j, v| f(i, j, v));
        }
    }

    fn mean(self) -> Result<f64> {
        let mut sum = 0.;
        self.visit(|_, _, v| sum += v);
        if !sum.is_finite() {
            return Err("NMF input sum overflow");
        }
        Ok(sum / self.len as f64 / self.width() as f64)
    }

    fn product(self, transpose: bool, b: View<'_>) -> Matrix {
        if let Features::Dense(x) = self.x {
            let rows = x.slice(s![self.start..self.start + self.len, ..]);
            return if transpose {
                rows.t().dot(&b)
            } else {
                rows.dot(&b)
            };
        }
        let n = if transpose { self.width() } else { self.len };
        let mut out = Matrix::zeros((n, b.ncols()));
        self.visit(|i, j, v| {
            let (a, c) = if transpose { (j, i) } else { (i, j) };
            out.row_mut(a).scaled_add(v, &b.row(c));
        });
        out
    }
}

#[derive(Clone, Copy)]
struct Penalty {
    l1: f64,
    l2: f64,
}

impl NmfOptions {
    #[cfg(feature = "serde")]
    fn check_components(&self, h: &Matrix) -> Result<()> {
        let k = h.nrows();
        if h.is_empty()
            || self.n_components.is_some_and(|r| r != k)
            || k > (isize::MAX as usize / 8) / k
        {
            return Err("invalid NMF dictionary dimensions");
        }
        finite(h.view())
    }

    fn validate(&self) -> Result<()> {
        if self.n_components == Some(0)
            || self.max_iter == 0
            || !self.beta_loss.is_finite()
            || !(0.0..=1.).contains(&self.l1_ratio)
            || [self.tol, self.alpha_w, self.alpha_h.unwrap_or_default()]
                .iter()
                .any(|&v| !v.is_finite() || v < 0.)
        {
            return Err("invalid NMF rank, loss, regularization or stopping options");
        }
        Ok(())
    }

    fn penalty(&self, transpose: bool, size: usize) -> Penalty {
        let alpha = if transpose {
            self.alpha_h.unwrap_or(self.alpha_w)
        } else {
            self.alpha_w
        };
        let scale = size as f64 * alpha;
        Penalty {
            l1: scale * self.l1_ratio,
            l2: scale * (1. - self.l1_ratio),
        }
    }

    fn gamma(&self) -> f64 {
        1. / (2. - self.beta_loss).max(self.beta_loss - 1.).max(1.)
    }
}

// These products stay fixed throughout transform. In particular the
// KL denominator must never accumulate the L1 term across iterations.
enum Products {
    Squared { cross: Matrix, gram: Matrix },
    Kl(Vector),
    General,
}

struct Problem<'a> {
    data: Batch<'a>,
    other: View<'a>,
    transpose: bool,
    reg: Penalty,
    beta: f64,
    products: Products,
}

impl<'a> Problem<'a> {
    fn new(data: Batch<'a>, other: View<'a>, transpose: bool, cfg: &NmfOptions) -> Self {
        let beta = cfg.beta_loss;
        let products = if beta == 2. {
            Products::Squared {
                cross: data.product(transpose, other),
                gram: other.t().dot(&other),
            }
        } else if beta == 1. {
            let mut sums = other.sum_axis(Axis(0));
            if transpose {
                sums.mapv_inplace(|v| if v == 0. { 1. } else { v });
            }
            Products::Kl(sums)
        } else {
            Products::General
        };
        Self {
            data,
            other,
            transpose,
            beta,
            reg: cfg.penalty(transpose, other.nrows()),
            products,
        }
    }

    fn sweep(&self, mut a: Mut<'_>, order: &[usize]) -> Result<f64> {
        let Products::Squared { cross, gram } = &self.products else {
            return Err("coordinate descent requires squared loss");
        };
        let mut violation = 0.;
        for &j in order {
            let curvature = gram[[j, j]] + self.reg.l2;
            if !curvature.is_finite() {
                return Err("NMF curvature overflow");
            }
            for (i, mut row) in a.rows_mut().into_iter().enumerate() {
                let g = row.dot(&gram.row(j)) + self.reg.l2 * row[j] + self.reg.l1 - cross[[i, j]];
                if !g.is_finite() {
                    return Err("NMF gradient overflow");
                }
                // At the lower bound a positive gradient is already optimal.
                if row[j] > 0. || g < 0. {
                    violation += g.abs();
                    if curvature > 0. {
                        row[j] = (row[j] - g / curvature).max(0.);
                    } else if g > 0. {
                        row[j] = 0.;
                    }
                }
            }
        }
        Ok(violation)
    }

    fn multiply(&self, mut a: Mut<'_>, gamma: f64) -> Result<()> {
        let (num, den) = self.ratio(a.view());
        Zip::from(&mut a)
            .and(num.as_ref())
            .and(&den)
            .for_each(|v, &n, &d| {
                let ratio = n / d;
                *v *= if gamma == 1. {
                    ratio
                } else {
                    ratio.powf(gamma)
                };
                if (self.beta < 1. || self.transpose && self.beta == 1.) && *v < f64::EPSILON {
                    *v = 0.;
                }
            });
        finite(a.view())
    }
}

fn finite(a: View<'_>) -> Result<()> {
    if a.iter().all(|v| v.is_finite() && *v >= 0.) {
        Ok(())
    } else {
        Err("expected finite nonnegative NMF factors; check values and scaling")
    }
}

fn reconstruct(w: &Matrix, h: &Matrix) -> Result<Matrix> {
    check(w, h.nrows())?;
    let out = w.dot(h);
    check(&out, h.ncols())?;
    Ok(out)
}

enum Basis<'a> {
    Learning(&'a mut Matrix),
    Fixed(&'a Problem<'a>),
}

impl Basis<'_> {
    fn view(&self) -> View<'_> {
        match self {
            Self::Learning(ht) => ht.view(),
            Self::Fixed(problem) => problem.other,
        }
    }
}

impl NMF {
    pub fn new(k: usize) -> Self {
        Self {
            options: NmfOptions {
                n_components: Some(k),
                ..Default::default()
            },
            ..Default::default()
        }
    }

    pub fn fit<'a>(&self, x: impl Into<Features<'a>>) -> Result<NmfModel> {
        self.fit_transform(x).map(|(fit, _)| fit)
    }

    /// The training weights are the last alternating iterate. `transform`
    /// solves a different problem with the final dictionary held fixed.
    pub fn fit_transform<'a>(&self, x: impl Into<Features<'a>>) -> Result<(NmfModel, Matrix)> {
        self.fit_transform_with_init(x, None)
    }

    /// Optionally supply initial W (samples × rank) and H (rank × features).
    pub fn fit_transform_with_init<'a>(
        &self,
        x: impl Into<Features<'a>>,
        init: Option<(&Matrix, &Matrix)>,
    ) -> Result<(NmfModel, Matrix)> {
        let cfg = &self.options;
        cfg.validate()?;
        if self.solver != NmfSolver::Multiplicative && cfg.beta_loss != 2. {
            return Err("coordinate descent requires beta_loss = 2");
        }
        let data = Batch::new(x.into(), cfg.beta_loss)?;
        let (mut w, mut ht) = cfg.initialize(data, init)?;
        let (n_iter, converged) = self.solve(data, &mut w, Basis::Learning(&mut ht))?;
        let reconstruction_err = data.error(w.view(), ht.view(), cfg.beta_loss)?;
        Ok((
            NmfModel {
                config: *self,
                components: ht.reversed_axes(),
                n_iter,
                converged,
                reconstruction_err,
            },
            w,
        ))
    }

    fn solve(
        &self,
        data: Batch<'_>,
        w: &mut Matrix,
        mut basis: Basis<'_>,
    ) -> Result<(usize, bool)> {
        let cfg = &self.options;
        let mut rng = Mt19937::new(cfg.seed);
        let mut order: Vec<_> = (0..w.ncols()).collect();
        let mut step = |problem: &Problem<'_>, a: Mut<'_>| {
            if self.solver == NmfSolver::Multiplicative {
                problem.multiply(a, cfg.gamma())?;
                Ok(0.)
            } else {
                if self.solver == NmfSolver::ShuffledCoordinateDescent {
                    order = rng.permutation(order.len());
                }
                problem.sweep(a, &order)
            }
        };
        let mu = self.solver == NmfSolver::Multiplicative;
        let mut initial = if mu && cfg.tol > 0. {
            data.error(w.view(), basis.view(), cfg.beta_loss)?
        } else {
            0.
        };
        let mut previous = initial;
        // Learn H by alternating both subproblems. A fixed H can reuse
        // the same normal equations through every encoding iteration.
        for iter in 1..=cfg.max_iter {
            let violation = match &mut basis {
                Basis::Fixed(problem) => step(problem, w.view_mut())?,
                Basis::Learning(ht) => {
                    let first = step(&Problem::new(data, ht.view(), false, cfg), w.view_mut())?;
                    first + step(&Problem::new(data, w.view(), true, cfg), ht.view_mut())?
                }
            };
            if !mu {
                if iter == 1 {
                    initial = violation;
                }
                if violation <= initial * cfg.tol {
                    return Ok((iter, true));
                }
            } else if cfg.tol > 0. && iter % 10 == 0 {
                let error = data.error(w.view(), basis.view(), cfg.beta_loss)?;
                if previous - error < initial * cfg.tol || error == 0. {
                    return Ok((iter, true));
                }
                previous = error;
            }
        }
        Ok((cfg.max_iter, false))
    }
}

fn round_components(h: &mut Matrix) -> Result<()> {
    h.mapv_inplace(|v| f64::from(v as f32));
    finite(h.view())
}

impl NmfModel {
    /// Round the fitted dictionary to float32 for coding and reconstruction.
    /// Training diagnostics still describe the original float64 iterations.
    pub fn into_f32_components(mut self) -> Result<Self> {
        round_components(&mut self.components)?;
        Ok(self)
    }

    pub fn components(&self) -> &Matrix {
        &self.components
    }

    pub fn transform<'a>(&self, x: impl Into<Features<'a>>) -> Result<Matrix> {
        let data = Batch::new(x.into(), self.config.options.beta_loss)?;
        let (k, p) = self.components.dim();
        if p != data.width() {
            return Err("wrong NMF feature count");
        }
        let start = if self.config.solver == NmfSolver::Multiplicative {
            (data.mean()? / k as f64).sqrt()
        } else {
            0.
        };
        let mut w = Matrix::from_elem((data.len, k), start);
        let fixed = Problem::new(data, self.components.t(), false, &self.config.options);
        self.config.solve(data, &mut w, Basis::Fixed(&fixed))?;
        finite(w.view())?;
        Ok(w)
    }

    pub fn inverse_transform(&self, w: &Matrix) -> Result<Matrix> {
        reconstruct(w, &self.components)
    }
}
