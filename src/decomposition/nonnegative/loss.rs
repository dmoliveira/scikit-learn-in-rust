use super::{Axis, Batch, Features, Matrix, Problem, Products, Result, View, s};
use std::borrow::Cow;

// Match the lower bound used by the reference multiplicative updates.
const EPS: f64 = f32::EPSILON as f64;

// General beta losses need predictions even at unstored zeros. Bound
// scratch to ~1 MiB or a single row, whichever is larger.
fn blocks(a: View<'_>, b: View<'_>, mut f: impl FnMut(usize, Matrix)) {
    let size = (131072 / b.nrows()).max(1);
    for (i, rows) in a.axis_chunks_iter(Axis(0), size).enumerate() {
        f(i * size, rows.dot(&b.t()));
    }
}

impl Problem<'_> {
    /// Split the gradient into positive and negative parts, including
    /// the scaled elastic-net penalty only in the denominator.
    pub(super) fn ratio(&self, a: View<'_>) -> (Cow<'_, Matrix>, Matrix) {
        let b = self.other;
        let beta = self.beta;
        let (num, mut den) = if let Products::Squared { cross, gram } = &self.products {
            (Cow::Borrowed(cross), a.dot(gram))
        } else {
            let mut num = Matrix::zeros(a.dim());
            self.data.visit(|i, j, x| {
                if x == 0. {
                    return;
                }
                let (i, j) = if self.transpose { (j, i) } else { (i, j) };
                let row = b.row(j);
                let y = a.row(i).dot(&row);
                let weight = if beta == 1. {
                    x / y.max(EPS)
                } else if beta < 2. {
                    x * y.max(EPS).powf(beta - 2.)
                } else {
                    x * y.powf(beta - 2.)
                };
                num.row_mut(i).scaled_add(weight, &row);
            });
            let mut den = Matrix::zeros(a.dim());
            if let Products::Kl(sums) = &self.products {
                // KL: (W H)^0 = 1, so no dense reconstruction is needed.
                den.assign(sums);
            } else {
                blocks(a, b, |start, mut y| {
                    y.mapv_inplace(|v| {
                        let safe = if beta < 1. { v.max(EPS) } else { v };
                        safe.powf(beta - 1.)
                    });
                    let mut dst = den.slice_mut(s![start..start + y.nrows(), ..]);
                    ndarray::linalg::general_mat_mul(1., &y, &b, 0., &mut dst);
                });
            }
            (Cow::Owned(num), den)
        };
        for (d, &v) in den.iter_mut().zip(a) {
            *d += self.reg.l1 + self.reg.l2 * v;
            if *d == 0. {
                *d = EPS;
            }
        }
        (num, den)
    }
}

impl Batch<'_> {
    fn squared(self, w: View<'_>, ht: View<'_>) -> f64 {
        let mut total = 0.;
        match self.x {
            Features::Dense(x) => blocks(w, ht, |offset, y| {
                let start = self.start + offset;
                let rows = x.slice(s![start..start + y.nrows(), ..]);
                total += y
                    .iter()
                    .zip(rows)
                    .map(|(a, b)| (a - b).powi(2))
                    .sum::<f64>();
            }),
            Features::Sparse(x) => {
                // Per-row energy wᵢ H Hᵀ wᵢᵀ accounts for every implicit zero.
                // Replace the stored contributions by their direct residuals.
                let gram = ht.t().dot(&ht);
                let energy = w.dot(&gram);
                let mut active = None;
                // Recompute when cancellation can cost a third of the
                // significand, even if the remainder is still positive.
                let cutoff = f64::EPSILON.cbrt();
                for (i, row) in w.rows().into_iter().enumerate() {
                    let full = row.dot(&energy.row(i));
                    let mut zeros = full;
                    for (j, v) in x.row(self.start + i) {
                        let y = row.dot(&ht.row(j));
                        zeros -= y * y;
                        total += (v - y).powi(2);
                    }
                    let stored = x.row_indices(self.start + i);
                    if stored.len() == ht.nrows() || (full == 0. && row.iter().all(|&v| v == 0.)) {
                        continue;
                    }
                    if zeros > full * cutoff {
                        total += zeros;
                        continue;
                    }
                    // Recount only gaps with a potentially nonzero prediction.
                    // Many wide dictionaries have just a few active columns.
                    let columns = active.get_or_insert_with(|| {
                        ht.rows()
                            .into_iter()
                            .enumerate()
                            .filter_map(|(j, h)| h.iter().any(|&v| v != 0.).then_some(j))
                            .collect::<Vec<_>>()
                    });
                    let mut entries = stored.iter().copied().peekable();
                    for &j in columns.iter() {
                        while entries.next_if(|&k| k < j).is_some() {}
                        if entries.peek() != Some(&j) {
                            total += row.dot(&ht.row(j)).powi(2);
                        }
                    }
                }
            }
        }
        total
    }

    pub(super) fn divergence(self, w: View<'_>, ht: View<'_>, beta: f64) -> Result<f64> {
        let mut cost = 0.;
        if beta == 2. {
            cost = self.squared(w, ht) / 2.;
        } else if beta == 1. {
            cost = w.sum_axis(Axis(0)).dot(&ht.sum_axis(Axis(0)));
            self.visit(|i, j, x| {
                if x > 0. {
                    let y = w.row(i).dot(&ht.row(j)).max(EPS);
                    cost += x * ((x / y).ln() - 1.);
                }
            });
        } else if beta == 0. {
            self.visit(|i, j, x| {
                let ratio = x / w.row(i).dot(&ht.row(j)).max(EPS);
                cost += ratio - 1. - ratio.ln();
            });
        } else {
            blocks(w, ht, |_, y| {
                cost += (beta - 1.) * y.iter().map(|v| v.powf(beta)).sum::<f64>();
            });
            self.visit(|i, j, x| {
                if x > 0. {
                    let y = w.row(i).dot(&ht.row(j)).max(EPS);
                    cost += x.powf(beta) - beta * x * y.powf(beta - 1.);
                }
            });
            cost /= beta * (beta - 1.);
        }
        if !cost.is_finite() {
            return Err("nonfinite beta divergence; rescale NMF input");
        }
        Ok(cost.max(0.))
    }

    pub(super) fn error(self, w: View<'_>, ht: View<'_>, beta: f64) -> Result<f64> {
        Ok(self.divergence(w, ht, beta)?.sqrt() * std::f64::consts::SQRT_2)
    }
}
