//! Gaussian discriminants with a shared (linear) or class-specific (quadratic) covariance.
use crate::{
    Axis, Labels, Matrix, Result, Vector, argmax, check, classes,
    covariance::{CovarianceStats, Shrinkage, symmetric_eigen},
    decomposition::decompose,
    logit,
    preprocessing::StandardScaler,
};
use nalgebra::DMatrix;
use ndarray::s;
use rayon::prelude::*;

#[cfg(feature = "serde")]
mod checkpoint;

#[cfg(feature = "full")]
pub mod backend {
    pub use ferrolearn_linear::{
        LDA as LinearDiscriminantAnalysis, QDA as QuadraticDiscriminantAnalysis,
    };
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Solver {
    #[default]
    Svd,
    LeastSquares,
    Eigen,
}

#[derive(Clone, Copy, Debug)]
pub enum Regularization {
    /// Standardize within each group, fit Ledoit-Wolf, then undo the scaling.
    Auto,
    Covariance(Shrinkage),
}

#[derive(Clone, Debug)]
pub struct LinearDiscriminantAnalysis {
    pub solver: Solver,
    pub priors: Option<Vector>,
    pub shrinkage: Option<Regularization>,
    pub n_components: Option<usize>,
    pub store_covariance: bool,
    pub tol: f64,
}

impl Default for LinearDiscriminantAnalysis {
    fn default() -> Self {
        Self {
            solver: Solver::Svd,
            priors: None,
            shrinkage: None,
            n_components: None,
            store_covariance: false,
            tol: 1e-4,
        }
    }
}

#[derive(Clone, Debug)]
pub struct QuadraticDiscriminantAnalysis {
    pub solver: Solver,
    pub priors: Option<Vector>,
    pub shrinkage: Option<Regularization>,
    pub reg_param: f64,
    pub store_covariance: bool,
    pub tol: f64,
}

impl Default for QuadraticDiscriminantAnalysis {
    fn default() -> Self {
        Self {
            solver: Solver::Svd,
            priors: None,
            shrinkage: None,
            reg_param: 0.,
            store_covariance: false,
            tol: 1e-4,
        }
    }
}

#[derive(Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(deny_unknown_fields))]
pub struct LinearRule {
    #[cfg_attr(feature = "serde", serde(with = "crate::matrix_state::layout"))]
    pub coef: Matrix,
    #[cfg_attr(feature = "serde", serde(with = "crate::float_bits::vector"))]
    pub intercept: Vector,
    #[cfg_attr(
        feature = "serde",
        serde(deserialize_with = "crate::matrix_state::optional")
    )]
    pub covariance: Option<Matrix>,
    #[cfg_attr(
        feature = "serde",
        serde(deserialize_with = "crate::matrix_state::optional")
    )]
    pub scalings: Option<Matrix>,
    pub explained_variance_ratio: Option<Vector>,
    pub xbar: Option<Vector>,
    n_components: usize,
}

#[derive(Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(deny_unknown_fields))]
pub struct Ellipsoid {
    #[cfg_attr(feature = "serde", serde(with = "crate::matrix_state::layout"))]
    pub rotation: Matrix,
    pub scaling: Vector,
    #[cfg_attr(
        feature = "serde",
        serde(deserialize_with = "crate::matrix_state::optional")
    )]
    pub covariance: Option<Matrix>,
    logdet: f64,
}

#[derive(Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Rule {
    Linear(Box<LinearRule>),
    Quadratic(Vec<Ellipsoid>),
}

#[derive(Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct Discriminant {
    pub classes: Vec<usize>,
    pub priors: Vector,
    pub means: Matrix,
    pub rule: Rule,
}

struct Groups {
    classes: Vec<usize>,
    rows: Vec<Vec<usize>>,
    priors: Vector,
    means: Matrix,
}

impl Groups {
    fn new(x: &Matrix, y: &Labels, priors: Option<&Vector>, tol: f64) -> Result<Self> {
        let classes = classes(x, y)?;
        let k = classes.len();
        if k < 2 || k == x.nrows() || !tol.is_finite() || tol < 0. {
            return Err("need at least two classes, more rows than classes and nonnegative tol");
        }
        let mut rows = vec![Vec::new(); k];
        let mut means = Matrix::zeros((k, x.ncols()));
        for (i, c) in y.iter().enumerate() {
            let j = classes.binary_search(c).unwrap();
            rows[j].push(i);
            means.row_mut(j).scaled_add(1., &x.row(i));
        }
        for (j, mut row) in means.rows_mut().into_iter().enumerate() {
            row /= rows[j].len() as f64;
        }
        check(&means, x.ncols())?;
        let priors = if let Some(v) = priors {
            let total = v.sum();
            if v.len() != k || !total.is_finite() || total <= 0. || v.iter().any(|&a| a < 0.) {
                return Err("expected one nonnegative prior per class and positive total mass");
            }
            v / total
        } else {
            Vector::from_iter(rows.iter().map(|r| r.len() as f64 / x.nrows() as f64))
        };
        Ok(Self {
            classes,
            rows,
            priors,
            means,
        })
    }
    fn pooled(&self, x: &Matrix, reg: Option<Regularization>) -> Result<Matrix> {
        let mut pooled = Matrix::zeros((x.ncols(), x.ncols()));
        for (i, ids) in self.rows.iter().enumerate() {
            pooled.scaled_add(
                self.priors[i],
                &estimate_covariance(&x.select(Axis(0), ids), reg)?,
            );
        }
        Ok(pooled)
    }
    fn finish(self, rule: Rule) -> Discriminant {
        Discriminant {
            classes: self.classes,
            priors: self.priors,
            means: self.means,
            rule,
        }
    }
}

fn estimate_covariance(x: &Matrix, reg: Option<Regularization>) -> Result<Matrix> {
    let estimate = |a: &Matrix, method| {
        CovarianceStats::from_batch(a, false)?
            .estimate(method, false)
            .map(|m| m.covariance().clone())
    };
    match reg {
        None => estimate(x, Shrinkage::Fixed(0.)),
        Some(Regularization::Covariance(method)) => estimate(x, method),
        Some(Regularization::Auto) => {
            let scaler = StandardScaler::fit(x)?;
            let scale = scaler.scale();
            let mut cov = estimate(&scaler.transform(x)?, Shrinkage::LedoitWolf)?;
            cov *= &scale;
            for (mut row, &factor) in cov.rows_mut().into_iter().zip(&scale) {
                row *= factor;
            }
            Ok(cov)
        }
    }
}

fn right_svd(a: DMatrix<f64>) -> Result<(Vector, Matrix)> {
    let (s, vt) = decompose(a)?;
    Ok((
        s,
        Matrix::from_shape_fn((vt.ncols(), vt.nrows()), |(i, j)| vt[(j, i)]),
    ))
}

fn ratios(values: &Vector, count: usize) -> Vector {
    let sum = values.sum();
    if sum == 0. {
        return Vector::zeros(count);
    }
    let mut ratios = (values / sum).to_vec();
    ratios.sort_by(|a, b| b.total_cmp(a));
    ratios.truncate(count);
    Vector::from_vec(ratios)
}

impl LinearDiscriminantAnalysis {
    pub fn new() -> Self {
        Self::default()
    }

    // Whiten within-class residuals, then diagonalize weighted class means
    // in the reduced space. Neither step requires forming a p-by-p covariance.
    fn svd(
        &self,
        x: &Matrix,
        g: &Groups,
        centered: &Matrix,
        count: usize,
    ) -> Result<(Matrix, Vector)> {
        let (n, p) = x.dim();
        let mut residual = DMatrix::zeros(n, p);
        for (c, ids) in g.rows.iter().enumerate() {
            for &i in ids {
                for j in 0..p {
                    residual[(i, j)] = x[[i, j]] - g.means[[c, j]];
                }
            }
        }
        let mut scale = Vector::ones(p);
        for (j, mut col) in residual.column_iter_mut().enumerate() {
            let norm = col.norm();
            if norm > 0. {
                scale[j] = norm / (n as f64).sqrt();
                col /= norm;
            }
        }
        let (s, v) = right_svd(residual)?;
        let r = s.iter().take_while(|&&a| a > self.tol).count();
        if r == 0 {
            return Ok((Matrix::zeros((p, 0)), Vector::zeros(count)));
        }
        let white = Matrix::from_shape_fn((p, r), |(i, j)| v[[i, j]] / scale[i] / s[j]);
        let means = centered.dot(&white);
        let k = g.classes.len();
        let weighted = DMatrix::from_fn(k, r, |i, j| {
            means[[i, j]] * (g.priors[i] * n as f64 / (k - 1) as f64).sqrt()
        });
        let (s, v) = right_svd(weighted)?;
        let r = s.iter().take_while(|&&a| a > self.tol * s[0]).count();
        let projection = white.dot(&v.slice(s![.., ..r]));
        Ok((projection, ratios(&s.mapv(|a| a * a), count)))
    }

    pub fn fit(&self, x: &Matrix, y: &Labels) -> Result<Discriminant> {
        let g = Groups::new(x, y, self.priors.as_ref(), self.tol)?;
        let max = x.ncols().min(g.classes.len() - 1);
        let count = self.n_components.unwrap_or(max);
        if count == 0 || count > max {
            return Err("n_components must be in 1..=min(features, classes - 1)");
        }
        if self.solver == Solver::Svd && self.shrinkage.is_some() {
            return Err("shrinkage requires eigen or least squares");
        }
        let covariance = (self.store_covariance || self.solver != Solver::Svd)
            .then(|| g.pooled(x, self.shrinkage))
            .transpose()?;
        let xbar = (self.solver == Solver::Svd).then(|| g.priors.dot(&g.means));
        let mut means = g.means.clone();
        if let Some(center) = &xbar {
            means -= center;
        }
        let (basis, variance) = match self.solver {
            Solver::Svd => self.svd(x, &g, &means, count)?,
            Solver::Eigen | Solver::LeastSquares => {
                let within = covariance.as_ref().unwrap();
                let (s, v) = symmetric_eigen(within)?;
                let r = s
                    .iter()
                    .take_while(|&&a| a > s[0] * x.ncols() as f64 * f64::EPSILON)
                    .count();
                let white = Matrix::from_shape_fn((x.ncols(), r), |(i, j)| v[[i, j]] / s[j].sqrt());
                if self.solver == Solver::LeastSquares {
                    (white, Vector::zeros(0))
                } else {
                    if r != x.ncols() {
                        return Err("within covariance is singular; increase shrinkage");
                    }
                    let between = estimate_covariance(x, self.shrinkage)? - within;
                    let (values, axes) = symmetric_eigen(&white.t().dot(&between).dot(&white))?;
                    (white.dot(&axes), ratios(&values, count))
                }
            }
        };
        let projected = means.dot(&basis);
        let mut coef = projected.dot(&basis.t());
        let mut intercept =
            g.priors.mapv(f64::ln) - projected.map_axis(Axis(1), |r| 0.5 * r.dot(&r));
        if let Some(center) = &xbar {
            intercept -= &coef.dot(center);
        }
        if g.classes.len() == 2 {
            coef = (&coef.row(1) - &coef.row(0)).insert_axis(Axis(0));
            intercept = Vector::from_elem(1, intercept[1] - intercept[0]);
        }
        let project = self.solver != Solver::LeastSquares;
        Ok(g.finish(Rule::Linear(Box::new(LinearRule {
            coef,
            intercept,
            covariance,
            scalings: project.then_some(basis),
            explained_variance_ratio: project.then_some(variance),
            xbar,
            n_components: count,
        }))))
    }
}

impl QuadraticDiscriminantAnalysis {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn fit(&self, x: &Matrix, y: &Labels) -> Result<Discriminant> {
        let g = Groups::new(x, y, self.priors.as_ref(), self.tol)?;
        if !(0.0..=1.).contains(&self.reg_param)
            || self.solver == Solver::LeastSquares
            || (self.solver == Solver::Svd && self.shrinkage.is_some())
        {
            return Err("expected SVD with reg_param in [0,1] or eigen with shrinkage");
        }
        let mut shapes = Vec::with_capacity(g.classes.len());
        for (i, ids) in g.rows.iter().enumerate() {
            let (n, p) = (ids.len(), x.ncols());
            if n < 2 {
                return Err("each class needs at least two observations");
            }
            let (scaling, rotation, covariance) = if self.solver == Solver::Svd {
                let a = DMatrix::from_fn(n, p, |r, c| x[[ids[r], c]] - g.means[[i, c]]);
                let (s, v) = right_svd(a)?;
                let values = s.mapv(|a| (1. - self.reg_param) * a * a / n as f64 + self.reg_param);
                let cov = self.store_covariance.then(|| (&v * &values).dot(&v.t()));
                (values, v, cov)
            } else {
                let cov = estimate_covariance(&x.select(Axis(0), ids), self.shrinkage)?;
                let (s, v) = symmetric_eigen(&cov)?;
                (s, v, self.store_covariance.then_some(cov))
            };
            if scaling.len() < p || scaling.iter().any(|&a| a <= self.tol || !a.is_finite()) {
                return Err("class covariance is not full rank; increase regularization");
            }
            let logdet = scaling.iter().map(|a| a.ln()).sum();
            shapes.push(Ellipsoid {
                scaling,
                rotation,
                covariance,
                logdet,
            });
        }
        Ok(g.finish(Rule::Quadratic(shapes)))
    }
}

impl Discriminant {
    pub fn transform(&self, x: &Matrix) -> Result<Matrix> {
        check(x, self.means.ncols())?;
        let Rule::Linear(rule) = &self.rule else {
            return Err("QDA has no linear transform");
        };
        let axes = rule
            .scalings
            .as_ref()
            .ok_or("least squares has no discriminant transform")?;
        let axes = axes.slice(s![.., ..rule.n_components.min(axes.ncols())]);
        let mut z = x.dot(&axes);
        if let Some(center) = &rule.xbar {
            z -= &center.dot(&axes);
        }
        Ok(z)
    }
    /// Binary scores are log odds in one column, multiclass scores are
    /// unnormalized log posteriors with one column per class.
    pub fn decision_function(&self, x: &Matrix) -> Result<Matrix> {
        check(x, self.means.ncols())?;
        match &self.rule {
            Rule::Linear(rule) => Ok(x.dot(&rule.coef.t()) + &rule.intercept),
            Rule::Quadratic(shapes) => {
                let mut out = Matrix::zeros((x.nrows(), shapes.len()));
                out.axis_chunks_iter_mut(Axis(0), 512)
                    .into_par_iter()
                    .enumerate()
                    .for_each(|(b, mut scores)| {
                        let chunk = x.slice(s![b * 512..b * 512 + scores.nrows(), ..]);
                        for (c, shape) in shapes.iter().enumerate() {
                            let z = (&chunk - &self.means.row(c)).dot(&shape.rotation);
                            let bias = self.priors[c].ln() - 0.5 * shape.logdet;
                            for (v, row) in scores.column_mut(c).iter_mut().zip(z.rows()) {
                                let d: f64 =
                                    row.iter().zip(&shape.scaling).map(|(u, s)| u * u / s).sum();
                                *v = bias - 0.5 * d;
                            }
                        }
                    });
                if shapes.len() == 2 {
                    Ok((&out.column(1) - &out.column(0)).insert_axis(Axis(1)))
                } else {
                    Ok(out)
                }
            }
        }
    }
    pub fn predict_log_proba(&self, x: &Matrix) -> Result<Matrix> {
        Ok(logit::log_probabilities(self.decision_function(x)?))
    }
    pub fn predict_proba(&self, x: &Matrix) -> Result<Matrix> {
        Ok(self.predict_log_proba(x)?.mapv_into(f64::exp))
    }
    pub fn predict(&self, x: &Matrix) -> Result<Labels> {
        Ok(self.decision_function(x)?.map_axis(Axis(1), |row| {
            self.classes[if row.len() == 1 {
                usize::from(row[0] > 0.)
            } else {
                argmax(row)
            }]
        }))
    }
}
