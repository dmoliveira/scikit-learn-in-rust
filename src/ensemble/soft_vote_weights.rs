use crate::{
    Axis, Labels, Matrix, Result, Vector, argmax, metrics::brier_score_loss, reduction::roundoff,
};
use nalgebra::{DMatrix, DVector};

/// Nonnegative binary voting weights fitted on out-of-fold probabilities.
///
/// Each column is one member's probability of label `1`, in caller-defined
/// order. Both labels `0` and `1` must occur. Fit minimizes the mean Brier
/// loss plus `penalty * sum((weight - 1 / members)^2)`, with weights summing
/// to one. The penalty must be finite and strictly positive.
///
/// The penalty is per column. Repeating every training row equally preserves
/// the objective, but adding a duplicate forecast column can change the blend.
/// Provide one forecast per source to give each source one term in the penalty.
///
/// Out-of-fold predictions train the blend. To evaluate the blend, use a
/// separate holdout or nested cross-validation. Keep related examples
/// together when training the members; the blend cannot detect leakage.
///
/// ```
/// use sklearn_rust::{array, ensemble::SoftVotingWeights};
/// let p = array![[0.25, 0.75], [0.75, 0.25]];
/// let fit = SoftVotingWeights::fit(&p, &array![0, 1], 0.375)?;
/// assert!((fit.weights()[0] - 0.75).abs() < 1e-14);
/// assert!((fit.objective() - 0.1875).abs() < 1e-14);
/// assert!((fit.predict_proba(&p)?[0] - 0.375).abs() < 1e-14);
/// # Ok::<(), sklearn_rust::Error>(())
/// ```
#[derive(Clone, Debug)]
pub struct SoftVotingWeights {
    weights: Vector,
    objective: f64,
    kkt_residual: f64,
}

impl SoftVotingWeights {
    /// Absolute tolerance on gradient differences after scaling by
    /// `max(1, penalty)`. The gradient here is for half the objective.
    pub const KKT_TOLERANCE: f64 = 1e-12;

    /// Fit to a nonempty rows-by-members matrix, with one binary label per row.
    /// Return an error if the solver cannot certify the numerical optimum.
    pub fn fit(p: &Matrix, y: &Labels, penalty: f64) -> Result<Self> {
        let (n, m) = p.dim();
        check_probabilities(p, m)?;
        if y.len() != n || y.iter().min() != Some(&0) || y.iter().max() != Some(&1) {
            return Err("expected one binary label per row, including both classes");
        }
        if !penalty.is_finite() || penalty <= 0. {
            return Err("expected a finite positive voting penalty");
        }
        let unit = penalty.max(1.);
        let ridge = penalty / unit;
        let uniform = 1. / m as f64;
        let mut weights = Vector::from_elem(m, uniform);
        let mut free = vec![true; m];
        let failure = "could not certify the soft voting optimum";

        // With identical columns the data term is constant on the simplex.
        if p.rows()
            .into_iter()
            .all(|row| row.iter().all(|&v| v == row[0]))
        {
            return Self::finish(p, y, weights, penalty, 0.);
        }
        let budget = 4_usize
            .saturating_mul(m.saturating_mul(m))
            .saturating_add(1);
        for _ in 0..budget {
            let ids: Vec<_> = (0..m).filter(|&j| free[j]).collect();
            let candidate = solve_face(p, y, &ids, unit, ridge)?;
            // Walk to the nearest blocking boundary before resolving the
            // smaller face. Simply clipping a face solution is not optimal.
            let hit = ids
                .iter()
                .copied()
                .filter(|&j| candidate[j] < 0.)
                .min_by(|&i, &j| {
                    let step = |k| weights[k] / (weights[k] - candidate[k]);
                    f64::total_cmp(&step(i), &step(j))
                });
            if let Some(j) = hit {
                let step = weights[j] / (weights[j] - candidate[j]);
                for (w, target) in weights.iter_mut().zip(candidate) {
                    *w = (*w + step * (target - *w)).max(0.);
                }
                weights[j] = 0.;
                free[j] = false;
                normalize(&mut weights)?;
                continue;
            }
            weights = candidate;
            normalize(&mut weights)?;
            let (residual, enter) = optimality(p, y, &weights, unit, ridge);
            if residual <= Self::KKT_TOLERANCE {
                return Self::finish(p, y, weights, penalty, residual);
            }
            if weights[enter] > 0. {
                return Err(failure);
            }
            for (keep, &w) in free.iter_mut().zip(&weights) {
                *keep = w > 0.;
            }
            free[enter] = true;
        }
        Err(failure)
    }

    fn finish(
        p: &Matrix,
        y: &Labels,
        weights: Vector,
        penalty: f64,
        kkt_residual: f64,
    ) -> Result<Self> {
        let probabilities = blend(p, &weights);
        let center = 1. / weights.len() as f64;
        let distance = sum(weights.iter().map(|&w| (w - center).powi(2)));
        let objective = brier_score_loss(y, &probabilities)? + penalty * distance;
        if !objective.is_finite() {
            return Err("soft voting objective overflow");
        }
        Ok(Self {
            weights,
            objective,
            kkt_residual,
        })
    }

    pub fn weights(&self) -> &Vector {
        &self.weights
    }

    pub fn objective(&self) -> f64 {
        self.objective
    }

    /// Largest gradient of a positive weight minus the smallest gradient
    /// across all members, divided by `max(1, penalty)`.
    pub fn kkt_residual(&self) -> f64 {
        self.kkt_residual
    }

    /// Blend one positive-class probability per query row with the fitted weights.
    pub fn predict_proba(&self, probabilities: &Matrix) -> Result<Vector> {
        check_probabilities(probabilities, self.weights.len())?;
        Ok(blend(probabilities, &self.weights))
    }
}

fn check_probabilities(p: &Matrix, width: usize) -> Result<()> {
    if width == 0 || p.ncols() != width || p.iter().any(|v| !(0. ..=1.).contains(v)) {
        return Err("expected matching member columns with finite probabilities in [0, 1]");
    }
    Ok(())
}

fn sum(values: impl IntoIterator<Item = f64>) -> f64 {
    let (mut high, mut low) = (0., 0.);
    for v in values {
        let next = high + v;
        low += roundoff(high, v, next);
        high = next;
    }
    high + low
}

fn blend(p: &Matrix, w: &Vector) -> Vector {
    p.map_axis(Axis(1), |row| {
        sum(row.iter().zip(w).map(|(&v, &w)| v * w)).clamp(0., 1.)
    })
}

fn normalize(weights: &mut Vector) -> Result<()> {
    let mass = sum(weights.iter().copied());
    if !mass.is_finite() || mass <= 0. {
        return Err("invalid simplex weights");
    }
    let uniform = 1. / weights.len() as f64;
    if mass != 1. && weights.iter().any(|&w| w != uniform) {
        *weights /= mass;
    }
    Ok(())
}

fn solve_face(p: &Matrix, y: &Labels, ids: &[usize], unit: f64, ridge: f64) -> Result<Vector> {
    let mut weights = Vector::zeros(p.ncols());
    let (&anchor, others) = ids.split_first().ok_or("empty soft voting face")?;
    if others.is_empty() {
        weights[anchor] = 1.;
        return Ok(weights);
    }
    // Work in deviations from uniform weights on this face. The anchor
    // deviation is minus the sum of the others. The corresponding data
    // columns are differences from the anchor. Add one penalty row for
    // each free deviation plus a row penalizing their sum.
    let n = p.nrows();
    let rows = n
        .checked_add(ids.len())
        .ok_or("voting workspace overflow")?;
    let len = rows
        .checked_mul(others.len())
        .ok_or("voting workspace overflow")?;
    let scale = unit.sqrt().recip() / (n as f64).sqrt();
    let ridge = ridge.sqrt();
    let mut data = Vec::new();
    data.try_reserve_exact(len)
        .map_err(|_| "cannot allocate voting workspace")?;
    for (j, &col) in others.iter().enumerate() {
        data.extend(
            p.rows()
                .into_iter()
                .map(|row| (row[col] - row[anchor]) * scale),
        );
        data.extend((0..others.len()).map(|i| if i == j { ridge } else { 0. }));
        data.push(ridge);
    }
    let center = 1. / ids.len() as f64;
    let rhs = DVector::from_fn(rows, |i, _| {
        if i < n {
            let origin = p[[i, anchor]];
            let offset = center * sum(others.iter().map(|&col| p[[i, col]] - origin));
            (y[i] as f64 - origin - offset) * scale
        } else {
            0.
        }
    });
    // Solve the augmented design, keeping the regularizer out of normal
    // equations where it could disappear beside a large data term.
    let svd = DMatrix::from_vec(rows, others.len(), data)
        .try_svd(true, true, 5. * f64::EPSILON, 10_000)
        .ok_or("soft voting face solve did not converge")?;
    if svd
        .singular_values
        .iter()
        .any(|v| !v.is_finite() || *v == 0.)
    {
        return Err("numerically singular soft voting face");
    }
    let result = svd
        .solve(&rhs, 0.)
        .map_err(|_| "cannot solve soft voting face")?;
    for (&idx, &value) in others.iter().zip(result.iter()) {
        weights[idx] = center + value;
    }
    weights[anchor] = center - sum(result.iter().copied());
    for w in &mut weights {
        if !w.is_finite() {
            return Err("non-finite soft voting face solution");
        }
        if w.abs() <= 8. * f64::EPSILON {
            *w = 0.;
        }
    }
    Ok(weights)
}

fn optimality(p: &Matrix, y: &Labels, weights: &Vector, unit: f64, ridge: f64) -> (f64, usize) {
    let anchor = argmax(weights.view());
    let residual = blend(p, weights) - y.mapv(|v| v as f64);
    let mut low = 0.;
    let mut high = 0_f64;
    let mut enter = anchor;
    for (j, col) in p.columns().into_iter().enumerate() {
        let difference = sum(col
            .iter()
            .zip(p.column(anchor))
            .zip(&residual)
            .map(|((&v, &a), &r)| (v - a) * r))
            / p.nrows() as f64
            / unit
            + ridge * (weights[j] - weights[anchor]);
        if difference < low {
            low = difference;
            enter = j;
        }
        if weights[j] > 0. {
            high = high.max(difference);
        }
    }
    (high - low, enter)
}
