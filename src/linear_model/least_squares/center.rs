//! Weighted feature and response means for SVD, LSQR, NNLS and RidgeCV.
use super::{Features, Matrix, MultiLinearModel, RegressionData, Result, Vector};
use crate::reduction::roundoff;
use ndarray::{ArrayView1, Zip};

/// Preserve the part of a column mean that lies between adjacent floats.
pub(in crate::linear_model) struct Mean {
    pub high: Vector,
    pub low: Vector,
}

impl Mean {
    fn zeros(width: usize) -> Self {
        Self {
            high: Vector::zeros(width),
            low: Vector::zeros(width),
        }
    }

    fn finish(&mut self, origin: ArrayView1<'_, f64>, mass: f64) -> Result<()> {
        Zip::from(&mut self.high)
            .and(&mut self.low)
            .and(origin)
            .for_each(|s, tail, &base| {
                let shift = *s / mass;
                *s = base + shift;
                *tail = roundoff(base, shift, *s);
            });
        if self.high.iter().chain(&self.low).any(|v| !v.is_finite()) {
            return Err("weighted centering overflow");
        }
        Ok(())
    }

    // Avoid constructing row views in the contiguous, unweighted path.
    fn dense(values: &[f64], width: usize) -> Result<Self> {
        let base = &values[..width];
        let mut mean = Self::zeros(width);
        let sums = mean.high.as_slice_mut().unwrap();
        for row in values.chunks_exact(width) {
            for ((s, &x), &b) in sums.iter_mut().zip(row).zip(base) {
                *s += x - b;
            }
        }
        mean.finish(base.into(), (values.len() / width) as f64)?;
        Ok(mean)
    }

    pub fn delta(&self, j: usize, value: f64) -> f64 {
        (value - self.high[j]) - self.low[j]
    }

    pub fn weighted(&self, j: usize, value: f64, root: f64) -> f64 {
        // Do not subtract a potentially overflowing excluded observation.
        if root == 0. {
            0.
        } else {
            root * self.delta(j, value)
        }
    }
}

/// Penalties in the summed objective must be divided by `scale` as well.
pub(in crate::linear_model) struct Centering {
    pub root: Vector,
    pub mx: Mean,
    pub my: Mean,
    pub scale: f64,
    /// Only CSR columns with implicit observations need a separate offset.
    pub implicit: Vector,
}

impl Centering {
    // A fully stored column is centered before either matrix product.
    // Subtracting the mean after summation can give an exactly constant
    // column a nonzero transpose product and hence a spurious LSQR direction.
    pub fn stored(&self, j: usize, value: f64) -> f64 {
        if self.implicit[j] == 0. {
            self.mx.delta(j, value)
        } else {
            value
        }
    }

    pub fn model(&self, coef: Matrix) -> Result<MultiLinearModel> {
        let intercept =
            (&self.my.high - &coef.dot(&self.mx.high)) + (&self.my.low - &coef.dot(&self.mx.low));
        if coef.iter().chain(&intercept).any(|v| !v.is_finite()) {
            return Err("nonfinite least-squares fit");
        }
        Ok(MultiLinearModel { coef, intercept })
    }
}

impl RegressionData<'_> {
    pub fn center_all(&self, intercept: bool) -> Result<Centering> {
        let (n, p) = self.x.shape();
        if self.weights.is_none()
            && let Features::Dense(x) = self.x
            && let (Some(x), Some(y)) = (x.as_slice(), self.y.as_slice())
        {
            let k = self.y.ncols();
            let (mx, my) = if intercept {
                (Mean::dense(x, p)?, Mean::dense(y, k)?)
            } else {
                (Mean::zeros(p), Mean::zeros(k))
            };
            return Ok(Centering {
                root: Vector::ones(n),
                mx,
                my,
                scale: 1.,
                implicit: Vector::zeros(0),
            });
        }
        self.center(&(0..n).collect::<Vec<_>>(), intercept)
    }

    pub fn center(&self, rows: &[usize], intercept: bool) -> Result<Centering> {
        let (p, k) = (self.x.shape().1, self.y.ncols());
        let mut root = Vector::from_iter(rows.iter().map(|&i| self.weights.map_or(1., |w| w[i])));
        let scale = root.iter().copied().fold(0., f64::max);
        if scale == 0. {
            return Err("selected rows have zero mass");
        }
        let mut mx = Mean::zeros(p);
        let mut my = Mean::zeros(k);
        let mut implicit = Vector::zeros(if matches!(self.x, Features::Sparse(_)) {
            p
        } else {
            0
        });
        let first = rows[root.iter().position(|&w| w == scale).unwrap()];
        // Count only selected contributors, including repeated row IDs.
        // The origin is zero on a column with even one implicit observation.
        let mut origin = Vector::zeros(implicit.len());
        let mut counts = Vec::new();
        let mut active = 0;
        if intercept && let Features::Sparse(x) = self.x {
            counts.resize(p, 0usize);
            for (&i, &w) in rows.iter().zip(&root) {
                if w > 0. {
                    active += 1;
                    for &j in x.row_indices(i) {
                        counts[j] += 1;
                    }
                }
            }
            for (j, v) in x.row(first) {
                if counts[j] == active {
                    origin[j] = v;
                }
            }
        }
        let base = match self.x {
            Features::Dense(x) => x.row(first),
            Features::Sparse(_) => origin.view(),
        };
        let mut mass = 0.;
        let divisor = scale.sqrt();
        for (&i, weight) in rows.iter().zip(&mut root) {
            if *weight == 0. {
                continue;
            }
            let w = *weight / scale;
            // The square can be subnormal or zero while the root, and
            // the scaled feature or response, are well within range.
            let r = if w.is_normal() {
                w.sqrt()
            } else {
                weight.sqrt() / divisor
            };
            *weight = r;
            if !intercept {
                continue;
            }
            mass += w;
            let contribution = |d: f64| if w.is_normal() { w * d } else { r * (r * d) };
            match self.x {
                Features::Dense(x) => {
                    Zip::from(&mut mx.high)
                        .and(x.row(i))
                        .and(base)
                        .for_each(|m, &v, &b| *m += contribution(v - b));
                }
                Features::Sparse(x) => {
                    for (j, v) in x.row(i) {
                        mx.high[j] += contribution(v - base[j]);
                    }
                }
            }
            Zip::from(&mut my.high)
                .and(self.y.row(i))
                .and(self.y.row(first))
                .for_each(|m, &v, &b| *m += contribution(v - b));
        }
        if intercept {
            mx.finish(base, mass)?;
            my.finish(self.y.row(first), mass)?;
            for (j, count) in counts.into_iter().enumerate() {
                if count < active {
                    implicit[j] = mx.high[j];
                }
            }
        }
        Ok(Centering {
            root,
            mx,
            my,
            scale,
            implicit,
        })
    }
}
