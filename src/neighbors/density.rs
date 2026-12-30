//! Exact radial kernels on dense Euclidean rows.
use crate::{
    Axis, Matrix, Result, Vector, check, distance2,
    sample_weight::{self, Rules},
};
use ndarray::ArrayView1;
use rayon::prelude::*;
use std::f64::consts::{FRAC_PI_2, PI, TAU};

/// Bandwidth in feature units. The two rules use the training shape
/// `(n, d)` before weighting and do not standardize the features.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Bandwidth {
    /// A finite, strictly positive bandwidth.
    Fixed(f64),
    /// `n^(-1 / (d + 4))`.
    Scott,
    /// `(n * (d + 2) / 4)^(-1 / (d + 4))`.
    Silverman,
}

impl Bandwidth {
    fn resolve(self, (n, d): (usize, usize)) -> Result<f64> {
        let (n, d) = (n as f64, d as f64);
        let power = -1. / (d + 4.);
        match self {
            Self::Fixed(h) if h.is_finite() && h > 0. => Ok(h),
            Self::Fixed(_) => Err("invalid bandwidth"),
            Self::Scott => Ok(n.powf(power)),
            Self::Silverman => Ok((n * (d + 2.) / 4.).powf(power)),
        }
    }
}

/// Shape at Euclidean distance `r` measured in bandwidths, before
/// normalization. The four compact kernels vanish at and beyond `r = 1`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum DensityKernel {
    /// `exp(-r² / 2)`.
    #[default]
    Gaussian,
    /// `exp(-r)`.
    Exponential,
    /// Constant inside the ball.
    TopHat,
    /// `1 - r²` inside the ball.
    Epanechnikov,
    /// `1 - r` inside the ball.
    Linear,
    /// `cos(πr / 2)` inside the ball.
    Cosine,
}

impl DensityKernel {
    #[cfg(feature = "serde")]
    fn is_gaussian(&self) -> bool {
        *self == Self::Gaussian
    }

    fn log_volume(self, d: f64, h: f64) -> f64 {
        if self == Self::Gaussian {
            return d * (h.ln() + 0.5 * TAU.ln());
        }
        let ball = d * (h.ln() + 0.5 * PI.ln()) - libm::lgamma(1. + d / 2.);
        // Relative to the ball, integrate d * r^(d-1) times the shape.
        ball + match self {
            Self::TopHat => 0.,
            Self::Epanechnikov => -(1. + d / 2.).ln(),
            Self::Linear => -d.ln_1p(),
            Self::Exponential => libm::lgamma(d + 1.),
            Self::Cosine => {
                // Expand sin(π(1-r)/2) about the rim and integrate each
                // power with the beta integral. Even in one dimension the
                // first omitted term after 12 iterations is below 1e-21.
                let mut term = FRAC_PI_2 / (d + 1.);
                let mut integral = term;
                for k in 1..=12 {
                    let j = d + f64::from(2 * k);
                    term *= -FRAC_PI_2.powi(2) / (j * (j + 1.));
                    integral += term;
                }
                integral.ln()
            }
            Self::Gaussian => unreachable!(),
        }
    }

    fn log_shape(self, a: ArrayView1<'_, f64>, b: ArrayView1<'_, f64>, h: f64) -> f64 {
        let squared = distance2(a, b);
        // Raw squares can overflow or erase a gap of exactly one bandwidth.
        // Scale the endpoints separately only if subtraction itself overflows.
        let gaps = || {
            a.iter().zip(b).map(|(&a, &b)| {
                let gap = a - b;
                if gap.is_finite() {
                    gap / h
                } else {
                    a / h - b / h
                }
            })
        };
        if self == Self::Gaussian {
            return if squared.is_normal() {
                -0.5 * squared / h / h
            } else {
                // Halve before the final product to retain finite tails.
                gaps().map(|z| -0.5 * z * z).sum()
            };
        }
        let r = if squared.is_normal() {
            squared.sqrt() / h
        } else {
            gaps().fold(0., f64::hypot)
        };
        match self {
            Self::Exponential => -r,
            _ if r >= 1. => f64::NEG_INFINITY,
            Self::TopHat => 0.,
            Self::Epanechnikov => (-r).ln_1p() + r.ln_1p(),
            Self::Linear => (-r).ln_1p(),
            Self::Cosine => (FRAC_PI_2 * (1. - r)).sin().ln(),
            Self::Gaussian => unreachable!(),
        }
    }
}

/// An exact Euclidean kernel density estimate with one kernel per training row.
#[derive(Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct KernelDensity {
    train: Matrix,
    bandwidth: f64,
    #[cfg_attr(
        feature = "serde",
        serde(skip_serializing_if = "DensityKernel::is_gaussian")
    )]
    kernel: DensityKernel,
    #[cfg_attr(feature = "serde", serde(skip_serializing_if = "Option::is_none"))]
    weights: Option<Vector>,
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for KernelDensity {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        #[derive(serde::Deserialize)]
        #[serde(rename = "KernelDensity", deny_unknown_fields)]
        struct State {
            train: Matrix,
            bandwidth: f64,
            #[serde(default)]
            kernel: DensityKernel,
            weights: Option<Vector>,
        }
        let s = State::deserialize(d)?;
        Self::fit_owned_with_kernel(s.train, Bandwidth::Fixed(s.bandwidth), s.kernel, s.weights)
            .map_err(serde::de::Error::custom)
    }
}

impl KernelDensity {
    /// Fit a Gaussian with equal mass at every row.
    pub fn fit(x: &Matrix, bandwidth: f64) -> Result<Self> {
        Self::fit_owned(x.clone(), bandwidth)
    }

    /// Take ownership of the rows for an equally weighted Gaussian fit.
    pub fn fit_owned(x: Matrix, bandwidth: f64) -> Result<Self> {
        Self::fit_owned_with_kernel(
            x,
            Bandwidth::Fixed(bandwidth),
            DensityKernel::Gaussian,
            None,
        )
    }

    /// Fit a radial kernel with optional finite, nonnegative sample weights.
    /// At least one weight must be positive. At fixed bandwidth an integer
    /// weight has the same effect as repeating that row.
    ///
    /// ```
    /// use sklearn_rust::{array, neighbors::{Bandwidth, DensityKernel, KernelDensity}};
    /// let kde = KernelDensity::fit_with_kernel(
    ///     &array![[0.], [2.]], Bandwidth::Fixed(1.), DensityKernel::TopHat, Some(&array![1., 3.])
    /// )?;
    /// let log = kde.score_samples(&array![[0.], [1.], [2.]])?;
    /// assert!((log[0].exp() - 0.125).abs() < 1e-14);
    /// assert_eq!(log[1], f64::NEG_INFINITY);
    /// assert!((log[2].exp() - 0.375).abs() < 1e-14);
    /// # Ok::<(), sklearn_rust::Error>(())
    /// ```
    pub fn fit_with_kernel(
        x: &Matrix,
        bandwidth: Bandwidth,
        kernel: DensityKernel,
        sample_weight: Option<&Vector>,
    ) -> Result<Self> {
        Self::fit_owned_with_kernel(x.clone(), bandwidth, kernel, sample_weight.cloned())
    }

    /// Take ownership of the rows and weights. See [`Self::fit_with_kernel`].
    pub fn fit_owned_with_kernel(
        train: Matrix,
        bandwidth: Bandwidth,
        kernel: DensityKernel,
        weights: Option<Vector>,
    ) -> Result<Self> {
        check(&train, train.ncols())?;
        let bandwidth = bandwidth.resolve(train.dim())?;
        sample_weight::check(weights.as_ref(), train.nrows(), Rules::POSITIVE)?;
        Ok(Self {
            train,
            bandwidth,
            kernel,
            weights,
        })
    }

    /// Resolved bandwidth in feature units.
    pub fn bandwidth(&self) -> f64 {
        self.bandwidth
    }

    pub fn kernel(&self) -> DensityKernel {
        self.kernel
    }

    /// Log density of each query. Outside all positive-weight supports
    /// the density is zero, so the log density is negative infinity.
    pub fn score_samples(&self, x: &Matrix) -> Result<Vector> {
        check(x, self.train.ncols())?;
        // Divide by the largest weight before summing. A smaller weight
        // may underflow in that ratio and still be the only local support.
        let (logs, mass) = match &self.weights {
            None => (None, self.train.nrows() as f64),
            Some(w) => {
                let peak = w.iter().copied().fold(0., f64::max);
                let mut mass = 0.;
                let logs = w.mapv(|weight| {
                    let ratio = weight / peak;
                    mass += ratio;
                    if ratio.is_normal() {
                        ratio.ln()
                    } else {
                        weight.ln() - peak.ln()
                    }
                });
                (Some(logs), mass)
            }
        };
        let log_norm = mass.ln() + self.kernel.log_volume(x.ncols() as f64, self.bandwidth);
        let values: Vec<_> = x
            .axis_iter(Axis(0))
            .into_par_iter()
            .map(|query| {
                let mut max = f64::NEG_INFINITY;
                let mut sum = 0.;
                for (i, row) in self.train.rows().into_iter().enumerate() {
                    let weight = logs.as_ref().map_or(0., |w| w[i]);
                    if weight == f64::NEG_INFINITY {
                        continue;
                    }
                    let log = weight + self.kernel.log_shape(query, row, self.bandwidth);
                    if log > max {
                        sum = sum * (max - log).exp() + 1.;
                        max = log;
                    } else if log.is_finite() {
                        sum += (log - max).exp();
                    }
                }
                max + sum.ln() - log_norm
            })
            .collect();
        Ok(Vector::from_vec(values))
    }

    /// Total log likelihood of all query rows.
    pub fn score(&self, x: &Matrix) -> Result<f64> {
        Ok(self.score_samples(x)?.sum())
    }
}
