//! Ordered dense least squares with a constant step and optional L2 decay.
use super::{GRADIENT_LIMIT, Result, SgdLoss, Weights};

impl Weights {
    /// A packed row serves both the dot product and the gradient. With no
    /// averaging or rate schedule the clock is needed only after the pass.
    pub(super) fn squared_pass(
        &mut self,
        rows: &[f64],
        target: &impl Fn(usize) -> (f64, f64),
        bias: &mut f64,
        fit_intercept: bool,
        eta: f64,
        l2: f64,
    ) -> Result<f64> {
        let decay = (1. - eta * l2).max(0.);
        let mut objective = 0.;
        for (i, row) in rows.chunks_exact(self.raw.len()).enumerate() {
            let (y, weight) = target(i);
            let dot = self.raw.iter().zip(row).fold(0., |d, (a, v)| d + a * v);
            let prediction = self.scale * dot + *bias;
            let (loss, gradient) = SgdLoss::SquaredError.step(y, prediction);
            // A zero weight suppresses only the data step, not the monitor
            // or the regularization applied at every sample.
            objective += loss + 0.5 * l2 * self.l2;
            let step = eta * gradient.clamp(-GRADIENT_LIMIT, GRADIENT_LIMIT) * weight;
            if !step.is_finite() || !prediction.is_finite() {
                return Err("SGD update overflow; rescale inputs");
            }
            self.shrink(decay);
            if step != 0. {
                let factor = step / self.scale;
                let scale2 = self.scale * self.scale;
                for (a, v) in self.raw.iter_mut().zip(row) {
                    let new = *a + factor * v;
                    self.l2 += scale2 * (new - *a) * (new + *a);
                    *a = new;
                }
            }
            if fit_intercept {
                *bias += step;
            }
        }
        Ok(objective)
    }
}
