use super::{mean, polar, project};
use crate::{
    Axis, Error, Matrix, Result, Vector, check, covariance::symmetric_eigen, csr::Features,
    decomposition::decompose, mt19937::Mt19937,
};
use nalgebra::DMatrix;
use ndarray::{linalg::general_mat_mul, s};
use std::{borrow::Cow, convert::identity};

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum IcaAlgorithm {
    /// Estimate all sources simultaneously using symmetric decorrelation.
    Parallel,
    /// Extract one source at a time, projecting off the previous directions.
    Deflation,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum IcaContrast {
    /// Scale of the hyperbolic tangent, in [1, 2].
    LogCosh(f64),
    Exp,
    Cube,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum IcaWhiten {
    UnitVariance,
    ArbitraryVariance,
    /// Input must already be centered and white. Retain every feature.
    None,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum IcaSolver {
    Svd,
    /// Diagonalize the feature Gram matrix on tall data. Use thin SVD
    /// for wide matrices to avoid a quadratic allocation in feature count.
    Eigh,
}

/// Fixed-point independent component analysis for dense observations.
/// Sources are identifiable only up to sign and permutation.
#[derive(Clone, Copy, Debug)]
pub struct FastICA {
    /// `None` retains the numerical rank of the centered observations.
    pub n_components: Option<usize>,
    pub algorithm: IcaAlgorithm,
    pub contrast: IcaContrast,
    pub whiten: IcaWhiten,
    pub solver: IcaSolver,
    pub seed: u32,
    pub max_iter: usize,
    pub tol: f64,
}

struct Prepared<'a> {
    center: Vector,
    maps: Option<(Matrix, Matrix)>,
    data: Cow<'a, Matrix>,
    init: Matrix,
}

impl Default for FastICA {
    fn default() -> Self {
        Self {
            n_components: None,
            algorithm: IcaAlgorithm::Parallel,
            contrast: IcaContrast::LogCosh(1.),
            whiten: IcaWhiten::UnitVariance,
            solver: IcaSolver::Svd,
            seed: 0,
            max_iter: 200,
            tol: 1e-4,
        }
    }
}

#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct IndependentSources {
    #[cfg_attr(feature = "serde", serde(with = "crate::matrix_state::layout"))]
    components: Matrix,
    #[cfg_attr(feature = "serde", serde(with = "crate::matrix_state::layout"))]
    mixing: Matrix,
    mean: Vector,
    whitening: Option<Matrix>,
    pub n_iter: usize,
    pub converged: bool,
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for IndependentSources {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        use serde::de::Error;
        #[derive(serde::Deserialize)]
        #[serde(rename = "IndependentSources", deny_unknown_fields)]
        struct State {
            #[serde(with = "crate::matrix_state::layout")]
            components: Matrix,
            #[serde(with = "crate::matrix_state::layout")]
            mixing: Matrix,
            mean: Vector,
            whitening: Option<Matrix>,
            n_iter: usize,
            converged: bool,
        }
        let s = State::deserialize(d)?;
        let (k, p) = s.components.dim();
        check(&s.components, p).map_err(D::Error::custom)?;
        check(&s.mixing, k).map_err(D::Error::custom)?;
        if k > p
            || s.mixing.nrows() != p
            || s.mean.len() != p
            || s.n_iter == 0
            || s.mean.iter().any(|v| !v.is_finite())
        {
            return Err(D::Error::custom("invalid independent component dimensions"));
        }
        if let Some(white) = &s.whitening {
            if white.dim() != (k, p)
                || white.iter().any(|v| !v.is_finite())
                || white
                    .rows()
                    .into_iter()
                    .any(|row| row.iter().all(|&v| v == 0.))
            {
                return Err(D::Error::custom("invalid ICA whitening map"));
            }
        } else if k != p || s.mean.iter().any(|&v| v != 0.) || s.components.t() != s.mixing {
            return Err(D::Error::custom("invalid prewhitened ICA map"));
        }
        Ok(Self {
            components: s.components,
            mixing: s.mixing,
            mean: s.mean,
            whitening: s.whitening,
            n_iter: s.n_iter,
            converged: s.converged,
        })
    }
}

impl IndependentSources {
    /// Round the center, whitening, separation and mixing maps to float32.
    /// Keep float64 accumulation for subsequent projections and reconstructions.
    pub fn into_f32_maps(mut self) -> Result<Self> {
        for value in self
            .components
            .iter_mut()
            .chain(&mut self.mixing)
            .chain(&mut self.mean)
            .chain(self.whitening.iter_mut().flatten())
        {
            *value = f64::from(*value as f32);
            if !value.is_finite() {
                return Err("ICA parameters exceed float32 range");
            }
        }
        if self.whitening.as_ref().is_some_and(|white| {
            white
                .rows()
                .into_iter()
                .any(|row| row.iter().all(|&v| v == 0.))
        }) {
            return Err("ICA whitening direction vanished in float32");
        }
        Ok(self)
    }

    pub fn components(&self) -> &Matrix {
        &self.components
    }
    pub fn mixing(&self) -> &Matrix {
        &self.mixing
    }
    pub fn mean(&self) -> &Vector {
        &self.mean
    }
    pub fn whitening(&self) -> Option<&Matrix> {
        self.whitening.as_ref()
    }

    pub fn transform<'a>(&self, x: impl Into<Features<'a>>) -> Result<Matrix> {
        project(x.into(), &self.mean, &self.components)
    }
    pub fn inverse_transform(&self, sources: &Matrix) -> Result<Matrix> {
        check(sources, self.components.nrows())?;
        let x = sources.dot(&self.mixing.t()) + &self.mean;
        check(&x, self.mean.len())?;
        Ok(x)
    }
}

impl IcaContrast {
    // g and g' for the negentropy approximation.
    fn evaluate(self, t: f64) -> (f64, f64) {
        match self {
            Self::LogCosh(a) => {
                let g = (a * t).tanh();
                (g, a * (1. - g * g))
            }
            Self::Exp => {
                let e = (-0.5 * t * t).exp();
                (t * e, (1. - t * t) * e)
            }
            Self::Cube => (t * t * t, 3. * t * t),
        }
    }
}

impl FastICA {
    pub fn new(k: usize) -> Self {
        Self {
            n_components: Some(k),
            ..Self::default()
        }
    }

    fn axes(&self, x: &Matrix, center: &Vector) -> Result<Matrix> {
        let (n, p) = x.dim();
        let eigen = self.solver == IcaSolver::Eigh && n >= p;
        let (d, vt) = if eigen {
            let centered = x - center;
            let (s, v) = symmetric_eigen(&centered.t().dot(&centered))?;
            (s.mapv(|a| a.max(0.).sqrt()), v.reversed_axes())
        } else {
            let (s, v) = decompose(DMatrix::from_fn(n, p, |i, j| x[[i, j]] - center[j]))?;
            (s, Matrix::from_shape_fn(v.shape(), |(i, j)| v[(i, j)]))
        };
        let cutoff = n.max(p) as f64 * f64::EPSILON;
        let rank = d
            .iter()
            .take_while(|&&v| v > d[0] * if eigen { cutoff.sqrt() } else { cutoff })
            .count()
            .min(n - 1);
        let k = self.n_components.unwrap_or(rank);
        if k == 0 || k > rank {
            return Err("ICA requires positive component count within the centered rank");
        }
        // Choose a consistent orientation across whitening solvers.
        let mut axes = vt.slice_move(s![..k, ..]);
        for mut row in axes.rows_mut() {
            if row[0] < 0. {
                row *= -1.;
            }
        }
        Ok(axes)
    }

    pub fn fit(&self, x: &Matrix) -> Result<IndependentSources> {
        self.fit_with_init(x, None)
    }

    pub fn fit_with_init(&self, x: &Matrix, init: Option<&Matrix>) -> Result<IndependentSources> {
        if matches!(self.contrast, IcaContrast::LogCosh(a) if !(1.0..=2.).contains(&a)) {
            return Err("expected logcosh alpha in [1, 2]");
        }
        self.fit_steps(x, init, |data, w| self.step(data, w), identity)
    }

    /// Replace the built-in contrast with a function of all projected samples.
    /// Each row is one direction (one row total for deflation). Return the
    /// elementwise values and one mean derivative per row. `invalid` converts
    /// validation and solver failures to the callback's error type.
    pub fn fit_with_contrast<E>(
        &self,
        x: &Matrix,
        init: Option<&Matrix>,
        mut contrast: impl FnMut(Matrix) -> std::result::Result<(Matrix, Vector), E>,
        invalid: fn(Error) -> E,
    ) -> std::result::Result<IndependentSources, E> {
        let step = |data: &Matrix, w: &Matrix| {
            let (g, derivative) = contrast(w.dot(&data.t()))?;
            if g.dim() != (w.nrows(), data.nrows())
                || derivative.len() != w.nrows()
                || g.iter().chain(&derivative).any(|v| !v.is_finite())
            {
                return Err(invalid("invalid ICA contrast values or mean derivatives"));
            }
            let mut next = g.dot(data) / data.nrows() as f64;
            for ((mut dst, src), d) in next.rows_mut().into_iter().zip(w.rows()).zip(derivative) {
                dst.scaled_add(-d, &src);
            }
            check(&next, w.ncols()).map_err(invalid)?;
            Ok(next)
        };
        self.fit_steps(x, init, step, invalid)
    }

    fn prepare<'a>(&self, x: &'a Matrix, init: Option<&Matrix>) -> Result<Prepared<'a>> {
        let (n, p) = x.dim();
        if n < 2 || self.max_iter == 0 || !self.tol.is_finite() || self.tol < 0. {
            return Err("invalid FastICA sample count or stopping options");
        }
        let (center, maps, data) = if self.whiten == IcaWhiten::None {
            check(x, p)?;
            if n < p || self.n_components.is_some_and(|k| k != p) {
                return Err("prewhitened ICA requires all features and at least as many samples");
            }
            (Vector::zeros(p), None, Cow::Borrowed(x))
        } else {
            let center = mean(x)?;
            let axes = self.axes(x, &center)?;
            let mut data = project(x.into(), &center, &axes)?;
            // K = D⁻¹ Vᵀ and K⁺ = V D. Measure D directly on the projected
            // columns: deflating a null direction can perturb the reported
            // singular values even when the directions are accurate.
            let d = data.map_axis(Axis(0), |col| col.dot(&col).sqrt());
            if d.iter().any(|v| *v == 0. || !v.is_finite()) {
                return Err("degenerate ICA projection; rescale features");
            }
            data /= &(&d / (n as f64).sqrt());
            let whitening = &axes / &d.view().insert_axis(Axis(1));
            let mixing = &axes.t() * &d;
            (center, Some((whitening, mixing)), Cow::Owned(data))
        };
        let k = data.ncols();
        let w = if let Some(w) = init {
            check(w, k)?;
            if w.nrows() != k || w.rows().into_iter().any(|row| row.dot(&row) == 0.) {
                return Err("expected a square ICA initialization with nonzero rows");
            }
            w.clone()
        } else {
            let mut rng = Mt19937::new(self.seed);
            Matrix::from_shape_fn((k, k), |_| rng.normal())
        };
        Ok(Prepared {
            center,
            maps,
            data,
            init: w,
        })
    }

    fn fit_steps<E>(
        &self,
        x: &Matrix,
        init: Option<&Matrix>,
        mut step: impl FnMut(&Matrix, &Matrix) -> std::result::Result<Matrix, E>,
        invalid: fn(Error) -> E,
    ) -> std::result::Result<IndependentSources, E> {
        let Prepared {
            center,
            maps,
            data,
            init,
        } = self.prepare(x, init).map_err(invalid)?;
        let update = |w: &Matrix| step(&data, w);
        let (w, n_iter, converged) = match self.algorithm {
            IcaAlgorithm::Parallel => self.parallel(init, update, invalid)?,
            IcaAlgorithm::Deflation => self.deflation(init, update, invalid)?,
        };
        let (whitening, components, mixing) = if let Some((white, unwhite)) = maps {
            let scale = if self.whiten == IcaWhiten::UnitVariance {
                (x.nrows() as f64).sqrt()
            } else {
                1.
            };
            let components = w.dot(&white) * scale;
            let mixing = unwhite.dot(&w.t()) / scale;
            (Some(white), components, mixing)
        } else {
            (None, w.clone(), w.reversed_axes())
        };
        check(&components, x.ncols()).map_err(invalid)?;
        check(&mixing, data.ncols()).map_err(invalid)?;
        Ok(IndependentSources {
            components,
            mixing,
            mean: center,
            whitening,
            n_iter,
            converged,
        })
    }

    // Sum E[g(w·x) x] − E[g'(w·x)] w in blocks. Avoid forming a second
    // samples-by-components matrix at each iteration.
    fn step(&self, x: &Matrix, w: &Matrix) -> Result<Matrix> {
        let mut next = Matrix::zeros(w.dim());
        let mut derivative = Vector::zeros(w.nrows());
        for rows in x.axis_chunks_iter(Axis(0), (65536 / w.nrows()).max(1)) {
            let mut g = rows.dot(&w.t());
            for mut row in g.rows_mut() {
                for (v, sum) in row.iter_mut().zip(&mut derivative) {
                    let (value, slope) = self.contrast.evaluate(*v);
                    *v = value;
                    *sum += slope;
                }
            }
            general_mat_mul(1., &g.t(), &rows, 1., &mut next);
        }
        for ((mut dst, src), d) in next.rows_mut().into_iter().zip(w.rows()).zip(derivative) {
            dst.scaled_add(-d, &src);
        }
        next /= x.nrows() as f64;
        check(&next, w.ncols())?;
        Ok(next)
    }

    fn parallel<E>(
        &self,
        init: Matrix,
        mut update: impl FnMut(&Matrix) -> std::result::Result<Matrix, E>,
        invalid: fn(Error) -> E,
    ) -> std::result::Result<(Matrix, usize, bool), E> {
        let mut w = polar(&init).map_err(invalid)?.0;
        for i in 1..=self.max_iter {
            let (next, norm) = polar(&update(&w)?).map_err(invalid)?;
            if norm == 0. {
                return Err(invalid("no independent ICA direction"));
            }
            let done = next
                .rows()
                .into_iter()
                .zip(w.rows())
                .all(|(a, b)| (a.dot(&b).abs() - 1.).abs() < self.tol);
            w = next;
            if done {
                return Ok((w, i, true));
            }
        }
        Ok((w, self.max_iter, false))
    }

    fn deflation<E>(
        &self,
        mut directions: Matrix,
        mut update: impl FnMut(&Matrix) -> std::result::Result<Matrix, E>,
        invalid: fn(Error) -> E,
    ) -> std::result::Result<(Matrix, usize, bool), E> {
        let mut iterations = 0;
        let mut converged = true;
        for j in 0..directions.nrows() {
            let mut w = directions.slice(s![j..j + 1, ..]).to_owned();
            normalize(&mut w).map_err(invalid)?;
            let mut done = false;
            for i in 1..=self.max_iter {
                let mut next = update(&w)?;
                for _ in 0..2 {
                    for prev in directions.rows().into_iter().take(j) {
                        let proj = next.row(0).dot(&prev);
                        next.row_mut(0).scaled_add(-proj, &prev);
                    }
                }
                normalize(&mut next).map_err(invalid)?;
                done = (w.row(0).dot(&next.row(0)).abs() - 1.).abs() < self.tol;
                w = next;
                iterations = iterations.max(i);
                if done {
                    break;
                }
            }
            directions.row_mut(j).assign(&w.row(0));
            converged &= done;
        }
        Ok((directions, iterations, converged))
    }
}

fn normalize(row: &mut Matrix) -> Result<()> {
    let norm = row.row(0).dot(&row.row(0)).sqrt();
    if !norm.is_finite() || norm == 0. {
        return Err("degenerate ICA direction");
    }
    *row /= norm;
    Ok(())
}
