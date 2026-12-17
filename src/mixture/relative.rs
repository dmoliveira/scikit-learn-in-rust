//! Relative log densities for components with identical covariances.
use super::{Matrix, Parameters, Residuals, Vector};
use crate::reduction::roundoff;
use ndarray::ArrayView1;

#[derive(Debug)]
pub(super) enum Metric {
    Uniform {
        scale: f64,
        variance: f64,
    },
    Pair {
        axes: [usize; 2],
        scales: [f64; 2],
        adjugate: [f64; 3],
        determinant: f64,
    },
}

impl Metric {
    pub(super) fn new(cov: &Matrix, cols: &[usize]) -> Option<Self> {
        // Change units by exact powers of two near each reciprocal
        // standard deviation before multiplying variances or distances.
        let scale = |i| {
            let std = cov[[i, i]].sqrt();
            f64::from_bits(std.to_bits() & (0x7ff << 52)).recip()
        };
        // Read the same triangle as the Cholesky factorization.
        let entry = |j: usize, k: usize| cov[[j.max(k), j.min(k)]];
        let &i = cols.first()?;
        if cols.iter().all(|&j| {
            cov[[j, j]] == cov[[i, i]] && (0..cov.ncols()).all(|k| j == k || entry(j, k) == 0.)
        }) {
            let s = scale(i);
            return Some(Self::Uniform {
                scale: s,
                variance: cov[[i, i]] * s * s,
            });
        }

        // A conditioning coordinate may have been set aside by the
        // triangular solve. Include it in the unwhitened pair as well.
        let j = match cols {
            [_] => (0..cov.ncols()).find(|&k| k != i && entry(i, k) != 0.)?,
            [_, j] => *j,
            _ => return None,
        };
        if (0..cov.ncols()).any(|k| k != i && k != j && (entry(i, k) != 0. || entry(j, k) != 0.)) {
            return None;
        }
        let (s, t) = (scale(i), scale(j));
        let a = cov[[i, i]] * s * s;
        let b = entry(i, j) * s.max(t) * s.min(t);
        let c = cov[[j, j]] * t * t;
        // Keep the rounding error of b² when the sensors nearly agree.
        let determinant = dot(a, c, -b, b);
        if determinant <= 0. {
            return None;
        }
        Some(Self::Pair {
            axes: [i, j],
            scales: [s, t],
            adjugate: [c, -b, a],
            determinant,
        })
    }
}

// A rounded product may be larger than the whole dot product.
fn dot(a: f64, b: f64, c: f64, d: f64) -> f64 {
    let cd = c * d;
    a.mul_add(b, cd) + c.mul_add(d, -cd)
}

#[derive(Clone, Copy)]
struct Axis {
    x: f64,
    base: f64,
    u: f64,
    v: f64,
    scale: f64,
}

impl Axis {
    // Keep the origin separate until we know the midpoint. Each
    // addition can drop a different low part.
    fn midpoint(self) -> (f64, f64, f64) {
        let mid = 0.5 * (self.u + self.v);
        let center = self.base + mid;
        (
            center,
            roundoff(self.base, mid, center),
            0.5 * roundoff(self.u, self.v, 2. * mid),
        )
    }

    fn offset(self) -> f64 {
        let (center, origin_low, mid_low) = self.midpoint();
        ((self.x - center) - (origin_low + mid_low)) * self.scale
    }
}

impl Parameters {
    pub(super) fn tied_odds(
        &self,
        row: ArrayView1<'_, f64>,
        origin: Option<&Vector>,
        joint: &mut Vector,
        labels_only: bool,
        parts: &mut Vec<f64>,
    ) -> Option<usize> {
        let Residuals::Tied { cols, metric } = &self.residuals else {
            return None;
        };
        let mut contrast = |a: usize, b: usize| {
            // The difference of the two half squared distances is
            // (u-v)ᵀ Σ⁻¹ (x - (u+v)/2). Divide only after summing.
            let axis = |c, scale| Axis {
                x: row[c],
                base: origin.map_or(0., |x| x[c]),
                u: self.means[[a, c]],
                v: self.means[[b, c]],
                scale,
            };
            let difference = match *metric {
                Metric::Uniform { scale, variance } => {
                    let coordinates = cols.iter().map(|&c| axis(c, scale));
                    projection(coordinates, parts) / variance
                }
                Metric::Pair {
                    axes,
                    scales,
                    adjugate,
                    determinant,
                } => {
                    let x = axis(axes[0], scales[0]);
                    let y = axis(axes[1], scales[1]);
                    pair_projection(x, y, adjugate, parts) / determinant
                }
            };
            let gap = (self.constants[a] - self.constants[b]) + difference;
            gap.is_finite().then_some(gap)
        };

        // Compare directly to the current winner. A fixed, distant anchor
        // could make two close contenders look equally far ahead of it.
        let mut best = 0;
        let mut previous = 0;
        for j in 1..joint.len() {
            let gap = contrast(j, best)?;
            if gap > 0. {
                joint[best] = -gap;
                previous = best;
                best = j;
            } else {
                joint[j] = gap;
            }
        }
        // The previous winner and all later components were compared to
        // the winner already. Two components need just one comparison.
        if !labels_only {
            for j in 0..best {
                if j != previous {
                    joint[j] = contrast(j, best)?;
                }
            }
        }
        joint[best] = 0.;
        Some(best)
    }
}

fn projection(axes: impl Iterator<Item = Axis> + Clone, parts: &mut Vec<f64>) -> f64 {
    let mut sum = 0.;
    let mut mass = 0.;
    for axis in axes.clone() {
        let term = ((axis.u - axis.v) * axis.scale) * axis.offset();
        sum += term;
        mass += term.abs();
    }
    // If opposing contributions cancel more than four bits, even
    // one product's rounding error can swamp the final projection.
    if sum.abs() < mass / 16. {
        expanded(axes.map(|x| (x, x, 1.)), parts)
    } else {
        sum
    }
}

fn pair_projection(x: Axis, y: Axis, [p, q, r]: [f64; 3], parts: &mut Vec<f64>) -> f64 {
    // Apply the adjugate to the separation first. For correlated
    // sensors its entries can nearly cancel even on ordinary queries.
    let (dx, dy) = (x.u - x.v, y.u - y.v);
    if roundoff(x.u, -x.v, dx) == 0. && roundoff(y.u, -y.v, dy) == 0. {
        let (a, b) = (dx * x.scale, dy * y.scale);
        let first = dot(p, a, q, b) * x.offset();
        let second = dot(q, a, r, b) * y.offset();
        let sum = first + second;
        if sum.abs() >= (first.abs() + second.abs()) / 16. {
            return sum;
        }
    }
    let terms = [(x, x, p), (x, y, q), (y, x, q), (y, y, r)];
    expanded(terms.into_iter(), parts)
}

// Keep non-overlapping low parts until all axes have contributed. Reuse
// the same scratch space for every close comparison in a batch.
#[cold]
fn expanded(terms: impl Iterator<Item = (Axis, Axis, f64)>, parts: &mut Vec<f64>) -> f64 {
    parts.clear();
    let mut add = |mut value: f64| {
        if value == 0. {
            return;
        }
        parts.retain_mut(|part| {
            let next = value + *part;
            *part = roundoff(value, *part, next);
            value = next;
            *part != 0.
        });
        if value != 0. {
            parts.push(value);
        }
    };
    for (d, point, weight) in terms {
        if weight == 0. {
            continue;
        }
        // Restore each subtraction separately: x - center may round to x.
        let (center, origin_low, mid_low) = point.midpoint();
        let offset = point.x - center;
        let offsets = [
            offset,
            roundoff(point.x, -center, offset),
            -origin_low,
            -mid_low,
        ];
        for separation in [d.u - d.v, roundoff(d.u, -d.v, d.u - d.v)] {
            if separation == 0. {
                continue;
            }
            let a = separation * d.scale;
            for distance in offsets {
                if distance == 0. {
                    continue;
                }
                let b = distance * point.scale;
                let product = a * b;
                // An off-diagonal term is a product of three numbers.
                // Preserve both remainders before accumulating it.
                let low = a.mul_add(b, -product);
                if weight == 1. {
                    add(low);
                    add(product);
                } else {
                    for term in [low, product] {
                        let weighted = term * weight;
                        add(term.mul_add(weight, -weighted));
                        add(weighted);
                    }
                }
            }
        }
    }
    parts.iter().sum()
}
