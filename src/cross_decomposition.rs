//! Paired projections of two observed blocks with the same sample order.
//! The deflation solvers retain factors, so prediction never needs a
//! features × targets coefficient matrix.
//! With `serde`, [`PlsModel`] and [`CrossSvd`] preserve both projections
//! without rerunning a decomposition or reconstructing the training data.
use crate::{
    Axis, Matrix, Result, Vector, check,
    metrics::native::{RegressionMetric, RegressionStats},
};
use nalgebra::DMatrix;
use ndarray::ArrayViewMut1;

#[cfg(feature = "serde")]
mod checkpoint;

#[cfg(feature = "full")]
pub use ferrolearn_decomp as backend;

#[derive(Clone, Copy, Debug)]
pub struct PlsOptions {
    pub n_components: usize,
    /// Divide each centered column by its training sample deviation.
    /// Both blocks are always centered.
    pub scale: bool,
    pub max_iter: usize,
    /// Squared change of consecutive left weights.
    pub tol: f64,
}

impl Default for PlsOptions {
    fn default() -> Self {
        Self {
            n_components: 2,
            scale: true,
            max_iter: 500,
            tol: 1e-6,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PlsAlgorithm {
    #[default]
    Nipals,
    Svd,
}

/// Predict one or more continuous targets from latent predictor scores.
#[derive(Clone, Copy, Debug, Default)]
pub struct PLSRegression {
    pub options: PlsOptions,
}

/// Extract correlated scores by alternating least squares (mode B).
#[derive(Clone, Copy, Debug, Default)]
pub struct CCA {
    pub options: PlsOptions,
}

/// Deflate each block using its own score after finding a covariance pair.
#[derive(Clone, Copy, Debug, Default)]
pub struct PLSCanonical {
    pub options: PlsOptions,
    pub algorithm: PlsAlgorithm,
}

/// One SVD of the cross-product, with no iterative deflation.
#[derive(Clone, Copy, Debug)]
pub struct PLSSVD {
    pub n_components: usize,
    pub scale: bool,
}

impl Default for PLSSVD {
    fn default() -> Self {
        Self::new(2)
    }
}

#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct BlockScale {
    pub mean: Vector,
    pub scale: Vector,
}

impl BlockScale {
    fn prepare(x: &Matrix, scale: bool) -> Result<(Self, Matrix)> {
        check(x, x.ncols())?;
        // Sum offsets so that constant columns, including repeated decimal
        // fractions, have exactly zero residual even with many observations.
        let origin = x.row(0);
        let mut mean = Vector::zeros(x.ncols());
        for row in x.rows() {
            for ((s, &v), &base) in mean.iter_mut().zip(row).zip(origin) {
                *s += v - base;
            }
        }
        mean /= x.nrows() as f64;
        mean += &origin;
        let mut residual = x - &mean;
        let mut std = Vector::ones(x.ncols());
        if scale {
            std = residual.std_axis(Axis(0), 1.);
            if std.iter().any(|v| !v.is_finite()) {
                return Err("nonfinite sample deviations");
            }
            std.mapv_inplace(|s| if s == 0. { 1. } else { s });
            residual /= &std;
        }
        check(&residual, x.ncols())?;
        Ok((Self { mean, scale: std }, residual))
    }
    fn project(&self, a: &Matrix, rotation: &Matrix) -> Result<Matrix> {
        check(a, self.mean.len())?;
        let z = ((a - &self.mean) / &self.scale).dot(rotation);
        check(&z, rotation.ncols())?;
        Ok(z)
    }
    fn recover(&self, z: &Matrix, loadings: &Matrix) -> Result<Matrix> {
        check(z, loadings.ncols())?;
        let a = z.dot(&loadings.t()) * &self.scale + &self.mean;
        check(&a, self.mean.len())?;
        Ok(a)
    }
}

#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct CrossSvd {
    pub x: BlockScale,
    pub y: BlockScale,
    #[cfg_attr(feature = "serde", serde(with = "crate::matrix_state::layout"))]
    pub x_weights: Matrix,
    #[cfg_attr(feature = "serde", serde(with = "crate::matrix_state::layout"))]
    pub y_weights: Matrix,
}

impl CrossSvd {
    pub fn transform(&self, x: &Matrix) -> Result<Matrix> {
        self.x.project(x, &self.x_weights)
    }
    pub fn transform_targets(&self, y: &Matrix) -> Result<Matrix> {
        self.y.project(y, &self.y_weights)
    }
}

#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct PlsBlock {
    pub scaling: BlockScale,
    #[cfg_attr(feature = "serde", serde(with = "crate::matrix_state::layout"))]
    pub weights: Matrix,
    #[cfg_attr(feature = "serde", serde(with = "crate::matrix_state::layout"))]
    pub loadings: Matrix,
    #[cfg_attr(feature = "serde", serde(with = "crate::matrix_state::layout"))]
    pub rotations: Matrix,
    /// Scores on successive residuals. For PLS regression the target
    /// scores need not equal the projected targets.
    #[cfg_attr(feature = "serde", serde(with = "crate::matrix_state::layout"))]
    pub scores: Matrix,
}

impl PlsBlock {
    fn new(scaling: BlockScale, n: usize, k: usize) -> Self {
        let shape = (scaling.mean.len(), k);
        Self {
            scaling,
            weights: Matrix::zeros(shape),
            loadings: Matrix::zeros(shape),
            rotations: Matrix::default((0, 0)),
            scores: Matrix::zeros((n, k)),
        }
    }
    fn finish(&mut self) -> Result<()> {
        let gram = self.loadings.t().dot(&self.weights);
        self.rotations = self.weights.dot(&pinv(&gram, gram.nrows() as f64)?);
        check(&self.rotations, self.weights.ncols())
    }
    fn deflate(
        &mut self,
        a: &mut Matrix,
        h: usize,
        weights: &Vector,
        scores: &Vector,
        along: &Vector,
    ) {
        self.scores.column_mut(h).assign(scores);
        self.weights.column_mut(h).assign(weights);
        let loading = along.dot(a) / along.dot(along);
        self.loadings.column_mut(h).assign(&loading);
        for (mut row, &c) in a.rows_mut().into_iter().zip(along) {
            row.scaled_add(-c, &loading);
        }
    }
    pub fn transform(&self, a: &Matrix) -> Result<Matrix> {
        self.scaling.project(a, &self.rotations)
    }
    pub fn inverse_transform(&self, z: &Matrix) -> Result<Matrix> {
        self.scaling.recover(z, &self.loadings)
    }
}

#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct PlsModel {
    pub x: PlsBlock,
    pub y: PlsBlock,
    /// NIPALS iteration counts, empty for direct SVD.
    pub iterations: Vec<usize>,
}

impl PlsModel {
    pub fn transform(&self, x: &Matrix) -> Result<Matrix> {
        self.x.transform(x)
    }
    pub fn inverse_transform(&self, z: &Matrix) -> Result<Matrix> {
        self.x.inverse_transform(z)
    }
    pub fn predict(&self, x: &Matrix) -> Result<Matrix> {
        self.y.inverse_transform(&self.x.transform(x)?)
    }
    /// Mean R² across targets, giving each output equal weight.
    pub fn score(&self, x: &Matrix, y: &Matrix) -> Result<f64> {
        RegressionStats::from_batch(y, &self.predict(x)?)?.score(RegressionMetric::R2)
    }
    /// Weight validation rows within each R², then average the target scores
    /// uniformly. Weights do not change the fitted projections.
    ///
    /// ```
    /// use sklearn_rust::{array, cross_decomposition::PLSRegression};
    /// let x = array![[0.], [1.], [2.], [3.]];
    /// let y = array![[1., 0.], [3., -1.], [5., -2.], [7., -3.]];
    /// let model = PLSRegression::new(1).fit(&x, &y)?;
    /// let truth = array![[1., 0.], [3., -1.], [5., 0.], [100., 11.]];
    /// let r2 = model.score_with_sample_weight(&x, &truth, &array![1., 2., 1., 0.])?;
    /// // The first target scores 1. The second scores 1 - 4/1 = -3.
    /// assert!((r2 + 1.).abs() < 1e-12);
    /// # Ok::<_, sklearn_rust::Error>(())
    /// ```
    pub fn score_with_sample_weight(
        &self,
        x: &Matrix,
        y: &Matrix,
        weights: &Vector,
    ) -> Result<f64> {
        RegressionStats::from_weighted(y, &self.predict(x)?, weights)?.score(RegressionMetric::R2)
    }
    /// Explicit slopes in original units, targets × features. Apply them
    /// to X minus its training mean, then add the target training mean.
    pub fn coefficients(&self) -> Matrix {
        let mut coef = self.y.loadings.dot(&self.x.rotations.t());
        coef /= &self.x.scaling.scale;
        coef *= &self.y.scaling.scale.view().insert_axis(Axis(1));
        coef
    }
}

fn validate(x: &Matrix, y: &Matrix, k: usize, regression: bool) -> Result<()> {
    let (n, p) = x.dim();
    let bound = if regression {
        n.min(p)
    } else {
        n.min(p).min(y.ncols())
    };
    if n < 2 || y.nrows() != n || !(1..=bound).contains(&k) {
        return Err("expected paired samples and a feasible component count");
    }
    Ok(())
}

fn nalgebra(a: &Matrix) -> DMatrix<f64> {
    DMatrix::from_fn(a.nrows(), a.ncols(), |i, j| a[[i, j]])
}

fn pinv(a: &Matrix, factor: f64) -> Result<Matrix> {
    check(a, a.ncols())?;
    let svd = nalgebra(a)
        .try_svd(true, true, 5. * f64::EPSILON, 10_000)
        .ok_or("pseudoinverse SVD failed")?;
    let cutoff = svd.singular_values.max() * factor * f64::EPSILON;
    let inverse = svd.pseudo_inverse(cutoff)?;
    let out = Matrix::from_shape_fn((a.ncols(), a.nrows()), |(i, j)| inverse[(i, j)]);
    check(&out, a.nrows())?;
    Ok(out)
}

// If both blocks are wide, XᵀY = Qx (Rx Ryᵀ) Qyᵀ. Diagonalize
// only the sample-sized core and lift just the requested directions.
fn cross_svd(x: &Matrix, y: &Matrix, k: usize) -> Result<(Matrix, Matrix)> {
    let (n, p, q) = (x.nrows(), x.ncols(), y.ncols());
    let (core, basis) = if n < p.min(q) {
        let (qx, rx) = nalgebra(x).transpose().qr().unpack();
        let (qy, ry) = nalgebra(y).transpose().qr().unpack();
        (rx * ry.transpose(), Some((qx, qy)))
    } else {
        (nalgebra(&x.t().dot(y)), None)
    };
    if core.iter().any(|t| !t.is_finite()) {
        return Err("cross covariance overflow");
    }
    let fit = core
        .try_svd(true, true, 5. * f64::EPSILON, 10_000)
        .ok_or("cross SVD failed")?;
    let mut left = fit.u.unwrap().columns(0, k).into_owned();
    let mut right = fit.v_t.unwrap().rows(0, k).transpose();
    if let Some((qx, qy)) = basis {
        left = qx * left;
        right = qy * right;
    }
    let a = Matrix::from_shape_fn((p, k), |(i, j)| left[(i, j)]);
    let b = Matrix::from_shape_fn((q, k), |(i, j)| right[(i, j)]);
    check(&a, k)?;
    check(&b, k)?;
    Ok((a, b))
}

fn orient(mut a: ArrayViewMut1<'_, f64>, mut b: ArrayViewMut1<'_, f64>) {
    let pivot = a
        .iter()
        .copied()
        .fold(0_f64, |x, y| if y.abs() > x.abs() { y } else { x });
    if pivot < 0. {
        a *= -1.;
        b *= -1.;
    }
}

impl PLSSVD {
    pub fn new(n_components: usize) -> Self {
        Self {
            n_components,
            scale: true,
        }
    }
    pub fn fit(&self, x: &Matrix, y: &Matrix) -> Result<CrossSvd> {
        validate(x, y, self.n_components, false)?;
        let (x, a) = BlockScale::prepare(x, self.scale)?;
        let (y, b) = BlockScale::prepare(y, self.scale)?;
        let (mut x_weights, mut y_weights) = cross_svd(&a, &b, self.n_components)?;
        for (u, v) in x_weights
            .columns_mut()
            .into_iter()
            .zip(y_weights.columns_mut())
        {
            orient(u, v);
        }
        Ok(CrossSvd {
            x,
            y,
            x_weights,
            y_weights,
        })
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Mode {
    Regression,
    Canonical,
    Correlation,
}

struct Pair {
    left: Vector,
    right: Vector,
    iterations: Option<usize>,
}

// If t = A w with w in the row space of A, removing t from every
// column of A adds exactly span(w) to its null space. A⁺b still solves
// the deflated least-squares problem; remove its w component to obtain
// the minimum-norm solution. This avoids decomposing successively more
// singular residuals and costs only one pass over A⁺ per component.
fn deflate_inverse(inverse: &mut Matrix, w: &Vector) {
    let along = w.dot(inverse) / w.dot(w);
    for (mut row, &v) in inverse.rows_mut().into_iter().zip(w) {
        row.scaled_add(-v, &along);
    }
}

fn nipals(
    x: &Matrix,
    y: &Matrix,
    mode: Mode,
    opts: PlsOptions,
    inverses: Option<&(Matrix, Matrix)>,
) -> Result<Option<Pair>> {
    // A nonconstant response can still be orthogonal to every predictor.
    // Try the next starting column before declaring the block exhausted.
    for col in y.columns() {
        if col.iter().any(|v| v.abs() > f64::EPSILON)
            && let Some(pair) = iterate(x, y, col.to_owned(), mode, opts, inverses)?
        {
            return Ok(Some(pair));
        }
    }
    Ok(None)
}

fn iterate(
    x: &Matrix,
    y: &Matrix,
    mut score: Vector,
    mode: Mode,
    opts: PlsOptions,
    inverses: Option<&(Matrix, Matrix)>,
) -> Result<Option<Pair>> {
    let mut previous = None::<Vector>;
    for it in 1..=opts.max_iter {
        let mut left = if let Some((a, _)) = inverses {
            a.dot(&score)
        } else {
            x.t().dot(&score) / score.dot(&score)
        };
        let norm = left.dot(&left).sqrt();
        if norm == 0. {
            return Ok(None);
        }
        left /= norm + f64::EPSILON;
        let t = x.dot(&left);
        let energy = t.dot(&t);
        if energy == 0. {
            return Ok(None);
        }
        let mut right = if let Some((_, b)) = inverses {
            b.dot(&t)
        } else {
            y.t().dot(&t) / energy
        };
        if mode != Mode::Regression {
            right /= right.dot(&right).sqrt() + f64::EPSILON;
        }
        let den = right.dot(&right);
        if !den.is_finite() {
            return Err("non-finite paired weights");
        }
        if den == 0. {
            return Ok(None);
        }
        let done = previous
            .as_ref()
            .is_some_and(|w| crate::distance2(left.view(), w.view()) < opts.tol);
        if done || y.ncols() == 1 || it == opts.max_iter {
            return Ok(Some(Pair {
                left,
                right,
                iterations: Some(it),
            }));
        }
        score = y.dot(&right) / (den + f64::EPSILON);
        previous = Some(left);
    }
    unreachable!()
}

fn solve(
    x: &Matrix,
    y: &Matrix,
    opts: PlsOptions,
    mode: Mode,
    algorithm: PlsAlgorithm,
) -> Result<PlsModel> {
    let (n, k) = (x.nrows(), opts.n_components);
    validate(x, y, k, mode == Mode::Regression)?;
    if opts.max_iter == 0 || opts.tol < 0. || !opts.tol.is_finite() {
        return Err("invalid power iteration parameters");
    }
    let (xs, mut a) = BlockScale::prepare(x, opts.scale)?;
    let (ys, mut b) = BlockScale::prepare(y, opts.scale)?;
    let mut x = PlsBlock::new(xs, n, k);
    let mut y = PlsBlock::new(ys, n, k);
    // CCA uses the original mode-B relative singular-value threshold.
    let mut inverses = if mode == Mode::Correlation {
        Some((pinv(&a, 1e6)?, pinv(&b, 1e6)?))
    } else {
        None
    };
    let mut iterations = vec![];
    for h in 0..k {
        for mut col in b.columns_mut() {
            if col.iter().all(|v| v.abs() < 10. * f64::EPSILON) {
                col.fill(0.);
            }
        }
        let mut pair = match algorithm {
            PlsAlgorithm::Nipals => {
                let Some(pair) = nipals(&a, &b, mode, opts, inverses.as_ref())? else {
                    break;
                };
                pair
            }
            PlsAlgorithm::Svd => {
                let (l, r) = cross_svd(&a, &b, 1)?;
                Pair {
                    left: l.column(0).to_owned(),
                    right: r.column(0).to_owned(),
                    iterations: None,
                }
            }
        };
        orient(pair.left.view_mut(), pair.right.view_mut());
        let t = a.dot(&pair.left);
        let mut u = b.dot(&pair.right);
        if mode == Mode::Regression {
            u /= pair.right.dot(&pair.right);
        }
        let (tt, uu) = (t.dot(&t), u.dot(&u));
        if !tt.is_finite() || !uu.is_finite() {
            return Err("paired score overflow; rescale the inputs");
        }
        if tt == 0. || uu == 0. {
            break;
        }
        if let Some(it) = pair.iterations {
            iterations.push(it);
        }
        if h + 1 < k
            && let Some((hx, hy)) = &mut inverses
        {
            deflate_inverse(hx, &pair.left);
            deflate_inverse(hy, &pair.right);
        }
        x.deflate(&mut a, h, &pair.left, &t, &t);
        y.deflate(
            &mut b,
            h,
            &pair.right,
            &u,
            if mode == Mode::Regression { &t } else { &u },
        );
    }
    x.finish()?;
    y.finish()?;
    Ok(PlsModel { x, y, iterations })
}

impl PLSRegression {
    pub fn new(n_components: usize) -> Self {
        Self {
            options: PlsOptions {
                n_components,
                ..Default::default()
            },
        }
    }
    pub fn fit(&self, x: &Matrix, y: &Matrix) -> Result<PlsModel> {
        solve(x, y, self.options, Mode::Regression, PlsAlgorithm::Nipals)
    }
    pub fn fit_vector(&self, x: &Matrix, y: &Vector) -> Result<PlsModel> {
        self.fit(x, &y.view().insert_axis(Axis(1)).to_owned())
    }
}

impl PLSCanonical {
    pub fn new(n_components: usize) -> Self {
        Self {
            options: PlsOptions {
                n_components,
                ..Default::default()
            },
            ..Default::default()
        }
    }
    pub fn fit(&self, x: &Matrix, y: &Matrix) -> Result<PlsModel> {
        solve(x, y, self.options, Mode::Canonical, self.algorithm)
    }
}

impl CCA {
    pub fn new(n_components: usize) -> Self {
        Self {
            options: PlsOptions {
                n_components,
                ..Default::default()
            },
        }
    }
    pub fn fit(&self, x: &Matrix, y: &Matrix) -> Result<PlsModel> {
        solve(x, y, self.options, Mode::Correlation, PlsAlgorithm::Nipals)
    }
}
