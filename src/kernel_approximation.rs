//! Explicit feature maps for radial, histogram and polynomial kernels.
pub use crate::metrics::pairwise::Kernel;
use crate::{
    Array2, Axis, Matrix, Result, Vector, check,
    csr::{CsrMatrix, Features},
    mt19937::Mt19937,
    reduction::{FoldSum, Products, roundoff, row_mass},
};
use crate::{covariance::symmetric_eigen, metrics::pairwise::Basis};
use rayon::prelude::*;
use rustfft::{FftPlanner, num_complex::Complex};
use std::f64::consts::{LN_2, PI, SQRT_2, TAU};

#[cfg(feature = "serde")]
mod checkpoint;

#[cfg(feature = "full")]
pub use ferrolearn_kernel as backend;

fn output_matrix(rows: usize, width: usize) -> Result<Matrix> {
    let err = "feature map too large";
    let count = rows.checked_mul(width).ok_or(err)?;
    let mut cells = Vec::new();
    cells.try_reserve_exact(count).map_err(|_| err)?;
    cells.resize(count, 0.);
    Matrix::from_shape_vec((rows, width), cells).map_err(|_| err)
}

/// Sample kernel landmarks without replacement, then whiten their Gram matrix.
pub struct Nystroem {
    pub kernel: Kernel,
    pub components: usize,
    pub seed: u32,
}

#[derive(Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct LandmarkMap {
    pub component_indices: Vec<usize>,
    #[cfg_attr(feature = "serde", serde(with = "crate::matrix_state::layout"))]
    pub normalization: Matrix,
    kernel: Kernel,
    basis: Basis,
    // Landmark IDs refer to the original sample, not to rows of `basis`.
    #[cfg(feature = "serde")]
    n_samples: usize,
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for LandmarkMap {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        use serde::de::Error;
        #[derive(serde::Deserialize)]
        #[serde(rename = "LandmarkMap", deny_unknown_fields)]
        struct State {
            component_indices: Vec<usize>,
            #[serde(with = "crate::matrix_state::layout")]
            normalization: Matrix,
            kernel: Kernel,
            basis: Basis,
            n_samples: usize,
        }
        let State {
            component_indices,
            normalization,
            kernel,
            basis,
            n_samples,
        } = State::deserialize(d)?;
        let (k, _) = basis.checked_shape(kernel).map_err(D::Error::custom)?;
        if kernel == Kernel::Precomputed
            || normalization.dim() != (k, k)
            || component_indices.len() != k
            || n_samples > isize::MAX as usize / size_of::<usize>()
        {
            return Err(D::Error::custom("invalid landmark dimensions"));
        }
        check(&normalization, k).map_err(D::Error::custom)?;
        // Bound scratch space by the saved landmarks, even for a huge sample.
        let mut seen = std::collections::HashSet::with_capacity(k);
        for &id in &component_indices {
            if id >= n_samples || !seen.insert(id) {
                return Err(D::Error::custom("invalid or repeated landmark index"));
            }
        }
        Ok(Self {
            component_indices,
            normalization,
            kernel,
            basis,
            n_samples,
        })
    }
}

impl Nystroem {
    pub fn fit<'a>(&self, x: impl Into<Features<'a>>) -> Result<LandmarkMap> {
        let x = x.into();
        self.kernel.validate(x)?;
        if self.components == 0 || matches!(self.kernel, Kernel::Precomputed) {
            return Err("expected positive landmark count and a feature kernel");
        }
        let mut ids = Mt19937::new(self.seed).permutation(x.shape().0);
        ids.truncate(self.components);
        let basis = Basis::select(x, Some(&ids))?;
        let rows = basis.view().unwrap();
        let k = self.kernel.matrix(rows, rows)?;
        // For a symmetric Gram matrix the SVD whitening factor equals
        // V diag(sign(lambda) / sqrt(abs(lambda))) Vᵀ.
        let (values, v) = symmetric_eigen(&k)?;
        let scale = values.mapv(|a| {
            if a < -1e-12 {
                -1. / (-a).sqrt()
            } else {
                a.max(1e-12).sqrt().recip()
            }
        });
        let normalization = (&v * &scale).dot(&v.t());
        Ok(LandmarkMap {
            component_indices: ids,
            normalization,
            kernel: self.kernel,
            basis,
            #[cfg(feature = "serde")]
            n_samples: x.shape().0,
        })
    }
}

impl LandmarkMap {
    pub fn components(&self) -> Features<'_> {
        self.basis.view().unwrap()
    }
    pub fn transform<'a>(&self, x: impl Into<Features<'a>>) -> Result<Matrix> {
        self.kernel
            .project(x.into(), &self.basis, &self.normalization)
    }
}

#[derive(Clone, Copy)]
pub struct AdditiveChi2Sampler {
    pub steps: usize,
    pub interval: f64,
}
impl AdditiveChi2Sampler {
    pub fn validate<'a>(&self, x: impl Into<Features<'a>>) -> Result<usize> {
        let x = x.into();
        x.validate(|v| *v >= 0.)?;
        let p = x.shape().1;
        if self.steps == 0 || !self.interval.is_finite() || self.interval <= 0. || p == 0 {
            return Err("require nonnegative input, positive steps and interval");
        }
        self.steps
            .checked_mul(2)
            .and_then(|s| (s - 1).checked_mul(p))
            .ok_or("too many features")
    }

    fn term(&self, v: f64, band: usize) -> f64 {
        let t = self.interval;
        if v == 0. {
            return 0.;
        }
        let root = || t.sqrt() * v.sqrt();
        if band == 0 {
            let square = v * t;
            return if square.is_normal() {
                square.sqrt()
            } else {
                root()
            };
        }
        let freq = t * band.div_ceil(2) as f64;
        // Beyond here 2 sqrt(freq * MAX) exp(-π freq / 2) rounds
        // to zero. Even the phase need not fit in a double.
        if freq >= 1024. {
            return 0.;
        }
        let arg = freq * v.ln();
        let z = PI * freq;
        let amplitude = if z > 700. {
            // cosh(z) = exp(z) * (1 + exp(-2z)) / 2. The correction
            // rounds away here. Apply the decay in two stages.
            let decay = (-0.25 * z).exp();
            (2. * root() * decay) * decay
        } else {
            let denom = z.cosh();
            let square = 2. * t * v / denom;
            if square.is_normal() {
                square.sqrt()
            } else {
                root() * (2. / denom).sqrt()
            }
        };
        amplitude * if band % 2 == 1 { arg.cos() } else { arg.sin() }
    }

    pub fn transform(&self, x: &Matrix) -> Result<Matrix> {
        let width = self.validate(x)?;
        let mut out = output_matrix(x.nrows(), width)?;
        for (mut row, input) in out.rows_mut().into_iter().zip(x.rows()) {
            for (band, mut block) in row.axis_chunks_iter_mut(Axis(0), x.ncols()).enumerate() {
                block.zip_mut_with(&input, |dst, &v| *dst = self.term(v, band));
            }
        }
        Ok(out)
    }

    pub fn transform_sparse(&self, x: &CsrMatrix) -> Result<CsrMatrix> {
        let (n, p) = x.shape();
        let width = self.validate(x)?;
        let bands = width / p;
        if x.nnz() > isize::MAX as usize / size_of::<f64>() / bands {
            return Err("too many stored histogram features");
        }
        let (mut ptr, mut indices, mut data) = (vec![0], Vec::new(), Vec::new());
        for i in 0..n {
            if x.row(i).next().is_none() {
                ptr.push(indices.len());
                continue;
            }
            for band in 0..bands {
                for (j, v) in x.row(i) {
                    let value = self.term(v, band);
                    if value != 0. {
                        indices.push(band * p + j);
                        data.push(value);
                    }
                }
            }
            ptr.push(indices.len());
        }
        CsrMatrix::new((n, width), ptr, indices, data)
    }
}

/// Random Fourier features. `None` estimates gamma as 1 / (p * Var(X)).
pub struct RBFSampler {
    pub gamma: Option<f64>,
    pub components: usize,
    pub seed: u32,
}

impl Default for RBFSampler {
    fn default() -> Self {
        Self {
            gamma: Some(1.),
            components: 100,
            seed: 0,
        }
    }
}

#[derive(Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct RandomFeatures {
    pub weights: Matrix,
    pub offsets: Vector,
    /// Rounded parameter. An inferred gamma can round to zero while
    /// the sampled frequencies are still representable.
    pub gamma: Option<f64>,
    skew: Option<f64>,
}

fn shifted_log(value: f64, skew: f64) -> f64 {
    let sum = value + skew;
    if sum.is_finite() {
        sum.ln()
    } else {
        // The domain check excludes negative overflow.
        (0.5 * value + 0.5 * skew).ln() + LN_2
    }
}

impl RandomFeatures {
    fn sample(
        p: usize,
        m: usize,
        seed: u32,
        radial: Option<(f64, f64)>,
        skew: Option<f64>,
    ) -> Result<Self> {
        if m == 0 || p == 0 || p > isize::MAX as usize / size_of::<f64>() / m {
            return Err("invalid random feature count");
        }
        let mut rng = Mt19937::new(seed);
        let weights = Matrix::from_shape_fn((p, m), |_| match radial {
            Some((_, scale)) => scale * rng.normal(),
            None => (rng.uniform() * PI / 2.).tan().ln() / PI,
        });
        let offsets = Vector::from_shape_fn(m, |_| rng.uniform() * TAU);
        check(&weights, m)?;
        Ok(Self {
            weights,
            offsets,
            gamma: radial.map(|(g, _)| g),
            skew,
        })
    }

    pub fn transform<'a>(&self, x: impl Into<Features<'a>>) -> Result<Matrix> {
        let x = x.into();
        let (n, p) = x.shape();
        let m = self.offsets.len();
        if m == 0 || self.weights.dim() != (p, m) {
            return Err("feature count mismatch");
        }
        x.validate(|&v| self.skew.is_none_or(|s| v + s > 0.))?;
        let mut out = output_matrix(n, m)?;
        let scale = (2. / m as f64).sqrt();
        // A log feature map also has a nonzero contribution from implicit zeros.
        let baseline = match (self.skew, x) {
            (Some(s), Features::Sparse(_)) if s > 0. => {
                &self.offsets + self.weights.sum_axis(Axis(0)) * s.ln()
            }
            (Some(_), Features::Sparse(_)) => return Err("sparse inputs require positive skew"),
            _ => self.offsets.clone(),
        };
        out.axis_chunks_iter_mut(Axis(0), 512)
            .into_par_iter()
            .enumerate()
            .for_each(|(b, mut block)| {
                let start = b * 512;
                match x {
                    Features::Dense(a) => {
                        let rows = a.slice(ndarray::s![start..start + block.nrows(), ..]);
                        if let Some(s) = self.skew {
                            block.assign(&rows.mapv(|v| shifted_log(v, s)).dot(&self.weights));
                        } else {
                            ndarray::linalg::general_mat_mul(
                                1.,
                                &rows,
                                &self.weights,
                                0.,
                                &mut block,
                            );
                        }
                    }
                    Features::Sparse(a) => {
                        for (i, mut row) in block.rows_mut().into_iter().enumerate() {
                            for (j, v) in a.row(start + i) {
                                let value = self.skew.map_or(v, |s| shifted_log(v, s) - s.ln());
                                row.scaled_add(value, &self.weights.row(j));
                            }
                        }
                    }
                }
                block += &baseline;
                block.mapv_inplace(|v| scale * v.cos());
            });
        check(&out, m).map_err(|_| "nonfinite random feature projection")?;
        Ok(out)
    }
}

// Compute n / Σ(x - mean)² and its frequency scale separately. Squaring
// in the original units can overflow even when gamma itself is normal.
fn radial_scale<I: Iterator<Item = f64>>(
    n: usize,
    p: usize,
    implicit: usize,
    stored: impl Fn() -> I,
) -> (f64, f64) {
    let peak = stored().map(f64::abs).fold(0., f64::max);
    // Clear the fraction for an exact power-of-two change of units.
    let unit = f64::from_bits(peak.to_bits() & (0x7ff << 52)).max(f64::MIN_POSITIVE);
    let origin = if implicit == 0 {
        stored().next().unwrap() / unit
    } else {
        0.
    };
    let shifted = || stored().map(|v| v / unit - origin);
    let mut sum = FoldSum::ZERO;
    shifted().for_each(|v| sum.add(v));
    let mean = sum.divided_by(n as f64 * p as f64);
    let zeros = implicit as f64 * mean.powi(2);
    let squares = row_mass(shifted().map(|v| (v - mean).powi(2)).chain([zeros]));
    if squares == 0. {
        return (1., SQRT_2);
    }
    let scaled = n as f64 / squares;
    (scaled / unit / unit, (2. * scaled).sqrt() / unit)
}

impl RBFSampler {
    pub fn fit<'a>(&self, x: impl Into<Features<'a>>) -> Result<RandomFeatures> {
        let x = x.into();
        x.validate(|_| true)?;
        let (n, p) = x.shape();
        let (gamma, scale) = match self.gamma {
            Some(g) if g > f64::MAX / 2. => (g, g.sqrt() * SQRT_2),
            Some(g) => (g, (2. * g).sqrt()),
            None => match x {
                Features::Dense(a) => radial_scale(n, p, 0, || a.iter().copied()),
                Features::Sparse(a) => {
                    let absent = n.checked_mul(p).ok_or("too many observations")? - a.nnz();
                    radial_scale(n, p, absent, || a.entries().map(|(_, v)| v))
                }
            },
        };
        if !gamma.is_finite() || gamma < 0. {
            return Err("gamma must be finite and nonnegative");
        }
        RandomFeatures::sample(p, self.components, self.seed, Some((gamma, scale)), None)
    }
}

pub struct SkewedChi2Sampler {
    pub skew: f64,
    pub components: usize,
    pub seed: u64,
}
impl SkewedChi2Sampler {
    pub fn fit<'a>(&self, x: impl Into<Features<'a>>) -> Result<RandomFeatures> {
        let x = x.into();
        x.validate(|_| true)?;
        if !self.skew.is_finite() {
            return Err("skew must be finite");
        }
        RandomFeatures::sample(
            x.shape().1,
            self.components,
            self.seed.try_into().map_err(|_| "expected 32-bit seed")?,
            None,
            Some(self.skew),
        )
    }
    pub fn transform(&self, x: &Matrix) -> Result<Matrix> {
        self.fit(x)?.transform(x)
    }
}

/// TensorSketch for (gamma * x·y + coef0)^degree, via circular convolution.
pub struct PolynomialCountSketch {
    pub degree: usize,
    pub gamma: f64,
    pub coef0: f64,
    pub components: usize,
    pub seed: u64,
}

// Each factor includes a hash of the constant coordinate only for nonzero
// bias. The FFT buffers use complex entries, independently of the input width.
fn sketch_shape(p: usize, degree: usize, components: usize, bias: f64) -> Result<(usize, usize)> {
    let width = p
        .checked_add(usize::from(bias != 0.))
        .ok_or("sketch width overflow")?;
    if p == 0
        || degree == 0
        || components == 0
        || components > isize::MAX as usize / size_of::<Complex<f64>>()
        || width > isize::MAX as usize / size_of::<f64>() / degree
    {
        return Err("invalid sketch dimensions");
    }
    Ok((degree, width))
}

impl PolynomialCountSketch {
    pub fn fit<'a>(&self, x: impl Into<Features<'a>>) -> Result<TensorSketch> {
        let x = x.into();
        x.validate(|_| true)?;
        let m = self.components;
        if !self.gamma.is_finite() || self.gamma < 0. || !self.coef0.is_finite() || self.coef0 < 0.
        {
            return Err("invalid polynomial sketch parameters");
        }
        let mut rng = Mt19937::new(self.seed.try_into().map_err(|_| "expected 32-bit seed")?);
        let p = x.shape().1;
        let dim = sketch_shape(p, self.degree, m, self.coef0)?;
        let indices = Array2::from_shape_fn(dim, |_| rng.interval(m - 1));
        let signs = Matrix::from_shape_fn(dim, |_| if rng.interval(1) == 0 { -1. } else { 1. });
        Ok(TensorSketch {
            indices,
            signs,
            components: m,
            p,
            scale: self.gamma.sqrt(),
            bias: self.coef0.sqrt(),
        })
    }
    pub fn transform(&self, x: &Matrix) -> Result<Matrix> {
        self.fit(x)?.transform(x)
    }
}

#[derive(Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct TensorSketch {
    pub indices: Array2<usize>,
    pub signs: Matrix,
    components: usize,
    p: usize,
    scale: f64,
    bias: f64,
}

impl TensorSketch {
    /// Number of output buckets, including those with no assigned features.
    pub fn components(&self) -> usize {
        self.components
    }

    // Hashes and signs are public and can also be edited after loading.
    fn validate(&self) -> Result<()> {
        let shape = sketch_shape(self.p, self.indices.nrows(), self.components, self.bias)?;
        if !self.scale.is_finite()
            || self.scale < 0.
            || !self.bias.is_finite()
            || self.bias < 0.
            || self.indices.dim() != shape
            || self.signs.dim() != shape
            || self.indices.iter().any(|&bucket| bucket >= self.components)
            || self.signs.iter().any(|s| s.abs() != 1.)
        {
            return Err("invalid polynomial sketch");
        }
        Ok(())
    }

    fn factor(&self, x: Features<'_>, row: usize, d: usize, tmp: &mut [Complex<f64>]) {
        let idx = self.indices.row(d);
        let sign = self.signs.row(d);
        // The imaginary lane is free until the FFT. Accumulate signed
        // collisions there before applying the common feature scale.
        tmp.fill(Complex::default());
        x.visit(row, |j, v| {
            let cell = &mut tmp[idx[j]];
            let term = v * sign[j];
            let next = cell.re + term;
            cell.im += roundoff(cell.re, term, next);
            cell.re = next;
        });
        let bias = (self.bias != 0.).then(|| (idx[self.p], self.bias * sign[self.p]));
        for (k, cell) in tmp.iter_mut().enumerate() {
            let extra = bias.filter(|&(j, _)| j == k).map_or(0., |(_, v)| v);
            let mut value = cell.re.mul_add(self.scale, extra) + cell.im * self.scale;
            if !value.is_finite() {
                // Even the unscaled sum can overflow before cancellation.
                let mut exact = Products::ZERO;
                x.visit(row, |j, v| {
                    if idx[j] == k {
                        exact.add(v, self.scale * sign[j]);
                    }
                });
                exact.add(extra, 1.);
                value = exact.rounded();
            }
            *cell = Complex::new(value, 0.);
        }
    }

    pub fn transform<'a>(&self, x: impl Into<Features<'a>>) -> Result<Matrix> {
        let x = x.into();
        x.validate(|_| true)?;
        if x.shape().1 != self.p {
            return Err("feature count mismatch");
        }
        self.validate()?;
        let m = self.components;
        let mut output = output_matrix(x.shape().0, m)?;
        if self.indices.nrows() == 1 {
            // Already the desired signed bucket vector. An FFT round trip
            // can erase a small isolated bucket next to a large one.
            let mut tmp = vec![Complex::default(); m];
            for (i, mut row) in output.rows_mut().into_iter().enumerate() {
                self.factor(x, i, 0, &mut tmp);
                for (v, cell) in row.iter_mut().zip(&tmp) {
                    *v = cell.re;
                }
            }
            check(&output, m)?;
            return Ok(output);
        }
        let mut planner = FftPlanner::new();
        let fft = planner.plan_fft_forward(m);
        let inv = planner.plan_fft_inverse(m);
        let scratch = fft
            .get_inplace_scratch_len()
            .max(inv.get_inplace_scratch_len());
        output
            .axis_iter_mut(Axis(0))
            .into_par_iter()
            .with_min_len(32)
            .enumerate()
            .for_each_init(
                || {
                    (
                        vec![Complex::default(); m],
                        vec![Complex::default(); m],
                        vec![Complex::default(); scratch],
                    )
                },
                |(tmp, product, scratch), (i, mut out)| {
                    product.fill(Complex::new(1., 0.));
                    for d in 0..self.indices.nrows() {
                        self.factor(x, i, d, tmp);
                        fft.process_with_scratch(tmp, scratch);
                        for (p, t) in product.iter_mut().zip(tmp.iter()) {
                            *p *= t;
                        }
                    }
                    // The inverse transform is unnormalized. Avoid
                    // overflowing a finite bucket in the last butterfly.
                    let limit = f64::MAX / m as f64;
                    let large = product.iter().any(|z| z.re.abs().max(z.im.abs()) > limit);
                    if large {
                        for z in product.iter_mut() {
                            *z /= m as f64;
                        }
                    }
                    inv.process_with_scratch(product, scratch);
                    for (v, p) in out.iter_mut().zip(product.iter()) {
                        *v = if large { p.re } else { p.re / m as f64 };
                    }
                },
            );
        check(&output, m)?;
        Ok(output)
    }
}
