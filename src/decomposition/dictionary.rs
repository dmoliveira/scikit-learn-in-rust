//! Alternate sparse L1 coding with unit-ball dictionary updates.
use super::{CodingAlgorithm, SparseCoding};
use crate::{Axis, Matrix, Result, check, mt19937::Mt19937};
use nalgebra::DMatrix;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum DictionaryMethod {
    #[default]
    Lars,
    CoordinateDescent,
}

impl DictionaryMethod {
    pub(super) fn lasso(self) -> CodingAlgorithm {
        match self {
            Self::Lars => CodingAlgorithm::LassoLars,
            Self::CoordinateDescent => CodingAlgorithm::LassoCd,
        }
    }
}

/// Learn atoms D and training coefficients Z by minimizing
/// `0.5 ||X − ZD||² + alpha ||Z||₁` with each atom's norm at most one.
/// The transform settings can use a different algorithm for new rows.
///
/// ```
/// use sklearn_rust::{array, decomposition::DictionaryLearning};
/// let x = array![[2.,1.,0.],[0.,1.,2.],[-2.,-1.,0.],[0.,-1.,-2.]];
/// let fit = DictionaryLearning::new(2).fit(&x)?;
/// let z = fit.transform(&array![[1.,1.,1.]])?;
/// assert_eq!(fit.inverse_transform(&z)?.dim(), (1,3));
/// # Ok::<_, sklearn_rust::Error>(())
/// ```
#[derive(Clone, Copy, Debug)]
pub struct DictionaryLearning {
    pub n_components: Option<usize>,
    pub alpha: f64,
    pub max_iter: usize,
    pub tol: f64,
    pub method: DictionaryMethod,
    pub positive_dict: bool,
    /// `positive` and `max_iter` also apply to training codes.
    pub coding: SparseCoding,
    pub seed: u32,
}

impl Default for DictionaryLearning {
    fn default() -> Self {
        Self {
            n_components: None,
            alpha: 1.,
            max_iter: 1000,
            tol: 1e-8,
            method: DictionaryMethod::Lars,
            positive_dict: false,
            coding: SparseCoding::default(),
            seed: 0,
        }
    }
}

#[derive(Debug)]
pub struct LearnedDictionary {
    components: Matrix,
    coding: SparseCoding,
    pub errors: Vec<f64>,
}

pub(super) fn round_atoms(atoms: &mut Matrix) -> Result<()> {
    atoms.mapv_inplace(|v| f64::from(v as f32));
    check(atoms, atoms.ncols())
}

impl LearnedDictionary {
    /// Round the learned atoms to float32. Coding and reconstruction still
    /// accumulate in float64. Training errors describe the original fit.
    pub fn into_f32_atoms(mut self) -> Result<Self> {
        round_atoms(&mut self.components)?;
        Ok(self)
    }

    pub fn components(&self) -> &Matrix {
        &self.components
    }
    pub fn n_iter(&self) -> usize {
        self.errors.len()
    }
    pub fn transform(&self, x: &Matrix) -> Result<Matrix> {
        self.coding.transform(x, &self.components)
    }
    pub fn inverse_transform(&self, z: &Matrix) -> Result<Matrix> {
        self.coding.inverse_transform(z, &self.components)
    }
}

fn initialize(x: &Matrix, k: usize) -> Result<(Matrix, Matrix)> {
    let (n, p) = x.dim();
    let svd = DMatrix::from_fn(n, p, |i, j| x[[i, j]])
        .try_svd(true, true, 5. * f64::EPSILON, 10000)
        .ok_or("dictionary SVD failed")?;
    let (u, vt) = (svd.u.unwrap(), svd.v_t.unwrap());
    let mut code = Matrix::zeros((n, k));
    let mut dict = Matrix::zeros((k, p));
    for j in 0..k.min(n).min(p) {
        let sign = if u[(u.column(j).iamax(), j)] < 0. {
            -1.
        } else {
            1.
        };
        for i in 0..n {
            code[[i, j]] = sign * u[(i, j)];
        }
        for t in 0..p {
            dict[[j, t]] = sign * svd.singular_values[j] * vt[(j, t)];
        }
    }
    check(&code, k)?;
    check(&dict, p)?;
    Ok((code, dict))
}

pub(super) fn resample_atom(x: &Matrix, dict: &mut Matrix, j: usize, rng: &mut Mt19937) {
    let sample = x.row(rng.interval(x.nrows() - 1));
    let std = sample.std(0.);
    let noise = 0.01 * if std == 0. { 1. } else { std };
    for (v, &a) in dict.row_mut(j).iter_mut().zip(sample) {
        *v = a + noise * rng.normal();
    }
}

// Minimize one atom's quadratic while holding the other rows fixed.
// Replace unused atoms deterministically to let them participate again.
fn update(
    x: &Matrix,
    code: &mut Matrix,
    dict: &mut Matrix,
    positive: bool,
    rng: &mut Mt19937,
) -> Result<()> {
    // For overcomplete codes with fewer rows than atoms, maintain the
    // residual rather than allocating a potentially enormous k × k Gram.
    let small = code.ncols() <= code.nrows();
    let stats = small.then(|| (code.t().dot(code), code.t().dot(x)));
    let mut residual = (!small).then(|| x - &code.dot(dict));
    for j in 0..dict.nrows() {
        let weights = code.column(j);
        let norm = weights.dot(&weights);
        let old = residual.as_ref().map(|_| dict.row(j).to_owned());
        if norm > 1e-6 {
            let step = if let Some((gram, cross)) = &stats {
                &cross.row(j) - &gram.row(j).dot(dict)
            } else {
                weights.dot(residual.as_ref().unwrap())
            };
            dict.row_mut(j).scaled_add(1. / norm, &step);
        } else {
            resample_atom(x, dict, j, rng);
        }
        let mut atom = dict.row_mut(j);
        if atom.iter().any(|v| !v.is_finite()) {
            return Err("nonfinite dictionary update");
        }
        if positive {
            atom.mapv_inplace(|v| v.max(0.));
        }
        let length = atom.dot(&atom).sqrt();
        if !length.is_finite() {
            return Err("nonfinite dictionary update");
        }
        atom /= length.max(1.);
        if let (Some(r), Some(mut delta)) = (&mut residual, old) {
            if norm > 1e-6 {
                delta -= &atom;
            }
            for (mut row, &w) in r.rows_mut().into_iter().zip(weights) {
                if w != 0. {
                    row.scaled_add(w, &delta);
                }
            }
        }
        if norm <= 1e-6 {
            code.column_mut(j).fill(0.);
        }
    }
    Ok(())
}

pub(super) fn objective(x: &Matrix, z: &Matrix, d: &Matrix, alpha: f64) -> Result<f64> {
    let rows = (131072 / x.ncols()).max(1);
    let mut value = alpha * z.iter().map(|v| v.abs()).sum::<f64>();
    for (target, code) in x
        .axis_chunks_iter(Axis(0), rows)
        .zip(z.axis_chunks_iter(Axis(0), rows))
    {
        let residual = code.dot(d) - target;
        value += 0.5 * residual.iter().map(|v| v * v).sum::<f64>();
    }
    if !value.is_finite() {
        return Err("dictionary objective overflow");
    }
    Ok(value)
}

impl DictionaryLearning {
    pub fn new(k: usize) -> Self {
        Self {
            n_components: Some(k),
            ..Default::default()
        }
    }

    pub fn fit(&self, x: &Matrix) -> Result<LearnedDictionary> {
        self.fit_transform(x).map(|(fit, _)| fit)
    }

    /// Returns training codes before any optional sign split. These
    /// generally differ from `transform` with the final dictionary.
    pub fn fit_transform(&self, x: &Matrix) -> Result<(LearnedDictionary, Matrix)> {
        self.fit_transform_with_init(x, None)
    }

    pub fn fit_transform_with_init(
        &self,
        x: &Matrix,
        init: Option<(&Matrix, &Matrix)>,
    ) -> Result<(LearnedDictionary, Matrix)> {
        let (n, p) = x.dim();
        check(x, p)?;
        let k = self.n_components.unwrap_or(p);
        if k == 0
            || k > (isize::MAX as usize / 8) / n.max(p).max(k)
            || !self.alpha.is_finite()
            || self.alpha < 0.
            || !self.tol.is_finite()
            || self.tol < 0.
            || self.coding.max_iter == 0
            || self.coding.positive && self.method == DictionaryMethod::Lars
        {
            return Err("invalid dictionary dimensions or solver settings");
        }
        let (mut z, mut d) = if let Some((z, d)) = init {
            check(z, k)?;
            check(d, p)?;
            if z.nrows() != n || d.nrows() != k {
                return Err("incorrect initial code or dictionary dimensions");
            }
            (z.clone(), d.clone())
        } else {
            initialize(x, k)?
        };
        let training = SparseCoding {
            algorithm: self.method.lasso(),
            alpha: Some(self.alpha),
            split_sign: false,
            ..self.coding
        };
        let mut rng = Mt19937::new(self.seed);
        let mut errors = vec![];
        for _ in 0..self.max_iter {
            training.encode(x, &d, &mut z)?;
            update(x, &mut z, &mut d, self.positive_dict, &mut rng)?;
            let value = objective(x, &z, &d, self.alpha)?;
            let stop = errors
                .last()
                .is_some_and(|prev: &f64| *prev - value < self.tol * value);
            errors.push(value);
            if stop || value == 0. {
                break;
            }
        }
        let mut coding = self.coding;
        coding.alpha.get_or_insert(self.alpha);
        Ok((
            LearnedDictionary {
                components: d,
                coding,
                errors,
            },
            z,
        ))
    }
}
