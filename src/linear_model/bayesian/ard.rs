use super::*;

/// Automatic relevance determination. Learn one precision per feature;
/// permanently remove a feature once its precision reaches the threshold.
#[derive(Clone, Copy, Debug)]
pub struct ARDRegression {
    pub options: BayesianOptions,
    pub threshold_lambda: f64,
}

impl Default for ARDRegression {
    fn default() -> Self {
        Self {
            options: BayesianOptions::default(),
            threshold_lambda: 1e4,
        }
    }
}

struct Step {
    posterior: Posterior,
    coef: DVector<f64>,
    logdet: f64,
}

struct Products {
    gram: DMatrix<f64>,
    rhs: DVector<f64>,
}

impl Products {
    fn new(x: &DMatrix<f64>, y: &DVector<f64>) -> Self {
        Self {
            gram: x.tr_mul(x),
            rhs: x.tr_mul(y),
        }
    }
    fn select(&self, active: &[usize]) -> Self {
        let k = active.len();
        Self {
            gram: DMatrix::from_fn(k, k, |i, j| self.gram[(active[i], active[j])]),
            rhs: DVector::from_iterator(k, active.iter().map(|&j| self.rhs[j])),
        }
    }
}

impl Design {
    // A very high noise precision can make an otherwise positive prior
    // disappear when added to a singular Gram matrix. Whiten by the prior
    // and factor the design directly instead of perturbing the diagonal.
    fn spectral_step(&self, active: &[usize], alpha: f64, lambda: &DVector<f64>) -> Result<Step> {
        let scale = lambda.map(|v| v.sqrt().recip());
        let mut design = self.x.select_columns(active);
        for (j, mut col) in design.column_iter_mut().enumerate() {
            col.scale_mut(scale[j]);
        }
        let (n, k) = design.shape();
        let svd = design
            .try_svd(true, true, 5. * f64::EPSILON, 10_000)
            .ok_or("ARD SVD did not converge")?;
        let (u, mut root, s) = (svd.u.unwrap(), svd.v_t.unwrap(), svd.singular_values);
        let mut projected = u.tr_mul(&self.y);
        let mut logdet = -lambda.iter().map(|v| v.ln()).sum::<f64>();
        let denom = s.map(|v| 1. + alpha * v * v);
        for (j, &d) in denom.iter().enumerate() {
            if !d.is_finite() {
                return Err("ARD spectrum overflow; rescale features");
            }
            projected[j] *= alpha * s[j] / d;
            logdet -= d.ln();
        }
        let mean = root.tr_mul(&projected);
        let mut coef = DVector::zeros(self.x.ncols());
        for (j, &id) in active.iter().enumerate() {
            coef[id] = mean[j] * scale[j];
            root.column_mut(j).scale_mut(scale[j]);
        }
        for (j, mut row) in root.row_iter_mut().enumerate() {
            let d = denom[j];
            row.scale_mut(if k > n {
                (1. - d.recip()).sqrt()
            } else {
                d.sqrt().recip()
            });
        }
        let prior = (k > n).then(|| WidePrior::Ard(lambda.map(f64::recip)));
        Ok(Step {
            posterior: Posterior { root, prior },
            coef,
            logdet,
        })
    }

    fn ard_step(
        &self,
        active: &[usize],
        lambda: &Vector,
        alpha: f64,
        cache: Option<&Products>,
    ) -> Result<Step> {
        let n = self.x.nrows();
        let k = active.len();
        let diagonal = DVector::from_iterator(k, active.iter().map(|&j| lambda[j]));
        let mut coef = DVector::zeros(self.x.ncols());
        let (root, prior, mean, logdet) = if k <= n {
            // L Lᵀ = alpha XᵀX + diag(lambda). L⁻¹ is a covariance factor.
            let Products { gram, rhs } = match cache {
                Some(c) => c.select(active),
                None => Products::new(&self.x.select_columns(active), &self.y),
            };
            let mut precision = gram * alpha;
            for j in 0..k {
                precision[(j, j)] += diagonal[j];
            }
            let Some(chol) = precision.cholesky() else {
                return self.spectral_step(active, alpha, &diagonal);
            };
            let mean = chol.solve(&(rhs * alpha));
            let root = chol
                .l_dirty()
                .solve_lower_triangular(&DMatrix::identity(k, k))
                .ok_or("singular ARD factor")?;
            (root, None, mean, -chol.ln_determinant())
        } else {
            // Woodbury: C = I/alpha + XD Xᵀ, D = diag(1/lambda).
            // Sigma = D - (L⁻¹XD)ᵀ(L⁻¹XD), where L Lᵀ = C.
            let x = self.x.select_columns(active);
            let prior = diagonal.map(f64::recip);
            let mut b = x.clone();
            for (j, mut col) in b.column_iter_mut().enumerate() {
                col.scale_mut(prior[j]);
            }
            let mut c = &b * x.transpose();
            for j in 0..n {
                c[(j, j)] += alpha.recip();
            }
            let Some(chol) = c.cholesky() else {
                return self.spectral_step(active, alpha, &diagonal);
            };
            let mean = b.tr_mul(&chol.solve(&self.y));
            let root = chol
                .l_dirty()
                .solve_lower_triangular(&b)
                .ok_or("singular ARD dual factor")?;
            let logdet = -diagonal.iter().map(|v| v.ln()).sum::<f64>()
                - n as f64 * alpha.ln()
                - chol.ln_determinant();
            (root, Some(WidePrior::Ard(prior)), mean, logdet)
        };
        if mean.iter().chain(root.iter()).any(|v| !v.is_finite()) {
            return Err("ARD update overflow; rescale features");
        }
        for (&j, &value) in active.iter().zip(&mean) {
            coef[j] = value;
        }
        Ok(Step {
            posterior: Posterior { root, prior },
            coef,
            logdet,
        })
    }
}

impl ARDRegression {
    pub fn fit(&self, x: &Matrix, y: &Vector) -> Result<BayesianFit> {
        if !self.threshold_lambda.is_finite() || self.threshold_lambda < 0. {
            return Err("invalid pruning threshold");
        }
        let cfg = self.options;
        let data = cfg.prepare(x, y, None)?;
        let p = x.ncols();
        // Cache the Gram matrix only when it is no larger than the data.
        let cache = (p <= x.nrows()).then(|| Products::new(&data.x, &data.y));
        let mut alpha = data.alpha;
        let mut lambda = Vector::ones(p);
        let mut active: Vec<_> = (0..p).collect();
        let mut scores = vec![];
        let mut previous = DVector::zeros(p);
        let mut n_iter = 0;
        for step in 0..cfg.max_iter {
            let Step {
                posterior,
                mut coef,
                logdet,
            } = data.ard_step(&active, &lambda, alpha, cache.as_ref())?;
            let sse = (&data.y - &data.x * &coef).norm_squared();
            let mut total = 0.;
            for (i, &j) in active.iter().enumerate() {
                let shrink = lambda[j] * posterior.root.column(i).norm_squared();
                let gamma = if posterior.prior.is_some() {
                    shrink
                } else {
                    1. - shrink
                }
                .clamp(0., 1.);
                total += gamma;
                lambda[j] =
                    precision((gamma + 2. * cfg.lambda_1) / (coef[j].powi(2) + 2. * cfg.lambda_2))?;
                if lambda[j] >= self.threshold_lambda {
                    coef[j] = 0.;
                }
            }
            alpha = precision((data.mass - total + 2. * cfg.alpha_1) / (sse + 2. * cfg.alpha_2))?;
            active.retain(|&j| lambda[j] < self.threshold_lambda);
            if cfg.compute_score {
                let prior = lambda
                    .iter()
                    .zip(&coef)
                    .map(|(l, c)| (cfg.lambda_1 + 0.5) * l.ln() - l * (cfg.lambda_2 + 0.5 * c * c))
                    .sum::<f64>();
                scores.push(
                    prior + cfg.alpha_1 * alpha.ln() - cfg.alpha_2 * alpha
                        + 0.5 * (logdet + data.mass * alpha.ln() - alpha * sse),
                );
            }
            n_iter = step + 1;
            if active.is_empty() || (step > 0 && change(&coef, &previous) < cfg.tol) {
                break;
            }
            previous = coef;
        }
        let (posterior, coef) = if active.is_empty() {
            (
                Posterior {
                    root: DMatrix::zeros(0, 0),
                    prior: None,
                },
                Vector::zeros(p),
            )
        } else {
            let step = data.ard_step(&active, &lambda, alpha, cache.as_ref())?;
            (step.posterior, Vector::from_iter(step.coef.iter().copied()))
        };
        let intercept = data.my - data.mx.dot(&coef);
        if !intercept.is_finite() {
            return Err("intercept overflow");
        }
        Ok(BayesianFit {
            model: LinearModel { coef, intercept },
            alpha,
            lambda,
            n_iter,
            scores,
            active,
            offset: data.mx,
            posterior,
        })
    }
}
