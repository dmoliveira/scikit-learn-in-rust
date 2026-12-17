//! Relative log densities on independent coordinates with a common variance.
use super::{Parameters, Residuals, Vector};
use crate::reduction::roundoff;
use ndarray::ArrayView1;

impl Parameters {
    pub(super) fn tied_odds(
        &self,
        row: ArrayView1<'_, f64>,
        origin: Option<&Vector>,
        joint: &mut Vector,
        labels_only: bool,
        parts: &mut Vec<f64>,
    ) -> Option<usize> {
        let Residuals::Tied {
            ref cols,
            scale,
            variance,
        } = self.residuals
        else {
            return None;
        };
        let mut contrast = |a: usize, b: usize| {
            // (x-v)²/2 - (x-u)²/2 = (u-v)(x - (u+v)/2).
            // Keep the origin separate until we know the midpoint.
            let coordinates = || {
                cols.iter().map(|&c| {
                    let base = origin.map_or(0., |x| x[c]);
                    (row[c], base, self.means[[a, c]], self.means[[b, c]])
                })
            };
            let mut sum = 0.;
            let mut mass = 0.;
            for (x, base, u, v) in coordinates() {
                let mid = 0.5 * (u + v);
                let center = base + mid;
                let low = roundoff(base, mid, center) + 0.5 * roundoff(u, v, 2. * mid);
                let offset = (x - center) - low;
                let term = ((u - v) * scale) * (offset * scale);
                sum += term;
                mass += term.abs();
            }
            // If opposing contributions cancel more than four bits, even
            // one product's rounding error can swamp the final projection.
            if sum.abs() < mass / 16. {
                sum = expanded(coordinates(), scale, parts);
            }
            let gap = (self.constants[a] - self.constants[b]) + sum / variance;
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

// Keep non-overlapping low parts until all axes have contributed. Reuse
// the same scratch space for every close comparison in a batch.
#[cold]
fn expanded(
    coords: impl Iterator<Item = (f64, f64, f64, f64)>,
    scale: f64,
    parts: &mut Vec<f64>,
) -> f64 {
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
    for (x, base, u, v) in coords {
        // Restore each subtraction separately: x - center may round to x.
        let mid = 0.5 * (u + v);
        let center = base + mid;
        let offset = x - center;
        let offsets = [
            offset,
            roundoff(x, -center, offset),
            -roundoff(base, mid, center),
            -0.5 * roundoff(u, v, 2. * mid),
        ];
        for separation in [u - v, roundoff(u, -v, u - v)] {
            if separation == 0. {
                continue;
            }
            let a = separation * scale;
            for distance in offsets {
                if distance == 0. {
                    continue;
                }
                let b = distance * scale;
                let product = a * b;
                add(a.mul_add(b, -product));
                add(product);
            }
        }
    }
    parts.iter().sum()
}
