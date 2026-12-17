//! With one feature and no intercept, each slope is Σ(wxy) / (Σ(wx²) + α).
//! Equal signed sums give equal slopes without a tolerance in argmax.
use super::{Features, MultiLinearModel, RegressionData, Vector};
use crate::{Axis, reduction::roundoff};

pub(super) struct SignedColumn {
    squares: f64,
    signed: Vector,
}

// A product of two binary64 significands has at most 106 bits. Keep
// enough exponent headroom that even its last bit cannot underflow
// when the fused multiply-add checks the discarded part.
fn product(a: f64, b: f64) -> Option<f64> {
    let p = a * b;
    (p.is_finite() && p.abs() >= f64::MIN_POSITIVE.sqrt() && a.mul_add(b, -p) == 0.).then_some(p)
}

fn add(sum: &mut f64, term: f64) -> Option<()> {
    let next = *sum + term;
    if !next.is_finite() || roundoff(*sum, term, next) != 0. {
        return None;
    }
    *sum = next;
    Some(())
}

impl SignedColumn {
    /// Use only validated signed targets. Fall back to scaled SVD/LSQR
    /// if a product or partial sum rounds, or the column has zero norm.
    pub(super) fn new(
        data: &RegressionData<'_>,
        intercept: bool,
        rows: impl Iterator<Item = usize>,
    ) -> Option<Self> {
        if intercept || data.x.shape().1 != 1 {
            return None;
        }
        let weights = data.weights?;
        let mut squares = 0.;
        let mut signed = Vector::zeros(data.y.ncols());
        for i in rows {
            let w = weights[i];
            let x = match data.x {
                Features::Dense(x) => x[[i, 0]],
                Features::Sparse(x) => x.value(i, 0),
            };
            if w == 0. || x == 0. {
                continue;
            }
            let wx = product(w, x)?;
            add(&mut squares, product(wx, x)?)?;
            for (sum, &sign) in signed.iter_mut().zip(data.y.row(i)) {
                add(sum, wx * sign)?;
            }
        }
        (squares > 0.).then_some(Self { squares, signed })
    }

    pub(super) fn solve(&self, alpha: f64) -> Option<MultiLinearModel> {
        let divisor = self.squares + alpha;
        if alpha < 0. || !divisor.is_finite() {
            return None;
        }
        Some(MultiLinearModel {
            coef: (&self.signed / divisor).insert_axis(Axis(1)),
            intercept: Vector::zeros(self.signed.len()),
        })
    }
}
