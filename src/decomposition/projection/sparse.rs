use super::{DMatrix, PCA, Projection, Rank, axes};
use crate::{Result, Vector, csr::CsrMatrix};
use nalgebra::SymmetricEigen;
use rand::{Rng, SeedableRng, rngs::StdRng};

// Apply (X - mean)ᵀ(X - mean) to a narrow block. Center only the
// projected scalar for each row: neither dense observations nor a feature
// covariance matrix are allocated. Workspace is O(features × block width),
// independent of the number of training rows.
fn scatter(x: &CsrMatrix, mean: &Vector, b: &DMatrix<f64>) -> Result<DMatrix<f64>> {
    let (n, p) = x.shape();
    let mut out = DMatrix::<f64>::zeros(p, b.ncols());
    for c in 0..b.ncols() {
        let offset: f64 = (0..p).map(|j| mean[j] * b[(j, c)]).sum();
        let mut sum = 0.;
        for i in 0..n {
            let v = x.row(i).map(|(j, a)| a * b[(j, c)]).sum::<f64>() - offset;
            sum += v;
            for (j, a) in x.row(i) {
                out[(j, c)] += a * v;
            }
        }
        for j in 0..p {
            out[(j, c)] -= mean[j] * sum;
        }
    }
    if out.iter().any(|v| !v.is_finite()) {
        return Err("sparse PCA product overflow; rescale features");
    }
    Ok(out)
}

impl PCA {
    pub(super) fn fit_sparse(&self, x: &CsrMatrix) -> Result<Projection> {
        let (n, p) = x.shape();
        let limit = n.min(p);
        if n < 2 || limit < 2 {
            return Err("sparse PCA needs at least two samples and features");
        }
        // Match the truncated sparse solver's strict component boundary.
        let k = match self.rank {
            Rank::All => limit - 1,
            Rank::Count(k) if k > 0 && k < limit => k,
            _ => return Err("sparse PCA requires 0 < n_components < min(n_samples, n_features)"),
        };
        let mut mean = Vector::zeros(p);
        let mut missing = vec![n; p];
        for i in 0..n {
            for (j, v) in x.row(i) {
                mean[j] += v;
                missing[j] -= 1;
            }
        }
        mean /= n as f64;
        // Include implicit zeros explicitly in the variance calculation;
        // E[X²] - E[X]² would lose precision on shifted observations.
        let mut total: f64 = mean
            .iter()
            .zip(missing)
            .map(|(m, z)| m * m * z as f64)
            .sum();
        for i in 0..n {
            for (j, v) in x.row(i) {
                total += (v - mean[j]).powi(2);
            }
        }
        if !total.is_finite() {
            return Err("variance overflow; rescale features");
        }
        let width = k.saturating_add(10).min(limit);
        let mut rng = StdRng::seed_from_u64(0);
        let mut q = DMatrix::from_fn(p, width, |_, _| rng.random_range(-1.0..1.0))
            .qr()
            .q();
        for _ in 0..1000 {
            let aq = scatter(x, &mean, &q)?;
            let small = q.transpose() * &aq;
            let eig = SymmetricEigen::try_new((&small + small.transpose()) * 0.5, 1e-14, 10_000)
                .ok_or("sparse PCA eigensolver failed to converge")?;
            let mut order: Vec<_> = (0..width).collect();
            order.sort_by(|&a, &b| eig.eigenvalues[b].total_cmp(&eig.eigenvalues[a]));
            let rotation = DMatrix::from_fn(width, k, |i, j| eig.eigenvectors[(i, order[j])]);
            let vectors = &q * &rotation;
            let values =
                Vector::from_iter(order.iter().take(k).map(|&j| eig.eigenvalues[j].max(0.)));
            let applied = &aq * rotation;
            let residual =
                DMatrix::from_fn(p, k, |i, j| applied[(i, j)] - values[j] * vectors[(i, j)]);
            if residual.norm() <= 1e-11 * total.max(f64::MIN_POSITIVE) || total == 0. {
                let variance = &values / (n - 1) as f64;
                return Ok(Projection {
                    components: axes(&vectors.transpose(), k),
                    mean,
                    singular_values: values.mapv(f64::sqrt),
                    explained_variance_ratio: &variance / (total / (n - 1) as f64),
                    noise_variance: ((total / (n - 1) as f64 - variance.sum())
                        / (limit - k) as f64)
                        .max(0.),
                    explained_variance: variance,
                    whiten: self.whiten,
                    centered: true,
                });
            }
            q = aq.qr().q();
        }
        Err("sparse PCA eigensolver failed to converge")
    }
}
