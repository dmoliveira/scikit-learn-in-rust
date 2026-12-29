//! Only the ratios of the RBF weights matter for normalized class scores.
use super::{Axis, Basis, Features, Kernel, Matrix, Result};
use rayon::prelude::*;

pub(super) fn project(
    gamma: f64,
    x: Features<'_>,
    basis: &Basis,
    labels: &Matrix,
) -> Result<Matrix> {
    let mut scores = Kernel::Rbf(gamma).project(x, basis, labels)?;
    let train = basis.view().unwrap();
    scores
        .axis_iter_mut(Axis(0))
        .into_par_iter()
        .enumerate()
        .try_for_each(|(i, mut row)| -> Result<()> {
            // Keep the blocked projection for ordinary queries. Retry before
            // its common scale consumes the precision of the class ratios.
            if row.iter().any(|&v| v >= f64::MIN_POSITIVE / f64::EPSILON) {
                return Ok(());
            }
            row.fill(0.);
            let mut nearest = None;
            for (j, distribution) in labels.rows().into_iter().enumerate() {
                if distribution.iter().all(|&p| p == 0.) {
                    continue;
                }
                let anchor = *nearest.get_or_insert(j);
                let gap = distance_gap(x, i, train, j, anchor);
                if gap.is_nan() {
                    return Err("indeterminate radial distance difference; rescale features");
                }
                // The closest contributing row has unit weight. When a
                // closer row arrives, rescale the running sum to that row.
                if gap < 0. {
                    row *= (gamma * gap).exp();
                    row += &distribution;
                    nearest = Some(j);
                } else {
                    row.scaled_add((-gamma * gap).exp(), &distribution);
                }
            }
            Ok(())
        })?;
    Ok(scores)
}

// ||q - a||² - ||q - b||². Cancel shared coordinates before squaring:
// even subtracting the two rounded distances can erase the whole gap.
fn distance_gap(x: Features<'_>, i: usize, train: Features<'_>, a: usize, b: usize) -> f64 {
    if a == b {
        return 0.;
    }
    let term = |k, u: f64, v: f64| {
        if u == v {
            return 0.;
        }
        let q = match x {
            Features::Dense(x) => x[[i, k]],
            Features::Sparse(x) => x.value(i, k),
        };
        (u - v) * ((u - q) + (v - q))
    };
    match train {
        Features::Dense(rows) => rows
            .row(a)
            .iter()
            .zip(rows.row(b))
            .enumerate()
            .map(|(k, (&u, &v))| term(k, u, v))
            .sum(),
        Features::Sparse(rows) => {
            let mut right = rows.row(b).peekable();
            let mut sum = 0.;
            for (k, u) in rows.row(a) {
                while let Some((l, v)) = right.next_if(|&(l, _)| l < k) {
                    sum += term(l, 0., v);
                }
                let v = right.next_if(|&(l, _)| l == k).map_or(0., |(_, v)| v);
                sum += term(k, u, v);
            }
            right.fold(sum, |s, (k, v)| s + term(k, 0., v))
        }
    }
}
