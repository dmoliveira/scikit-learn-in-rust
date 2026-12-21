use crate::{
    Labels, Result, Vector,
    sample_weight::{self, Rules},
};
use std::collections::HashMap;

/// Disagreement costs for [`cohen_kappa_score`], in the supplied label order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KappaWeight {
    /// Every mismatch costs one.
    Nominal,
    /// Absolute difference between ranks.
    Linear,
    /// Squared difference between ranks.
    Quadratic,
}

impl KappaWeight {
    fn cost(self, a: usize, b: usize) -> f64 {
        let d = a.abs_diff(b) as f64;
        match self {
            Self::Nominal => f64::from(a != b),
            Self::Linear => d,
            Self::Quadratic => d * d,
        }
    }
}

// At rank i, each earlier observation lies d = i - rank steps away.
// On advancing one rank its squared distance increases by 2d + 1.
#[derive(Default)]
struct Prefix {
    mass: f64,
    distance: f64,
    squared: f64,
}

impl Prefix {
    fn advance(&mut self, mass: f64, weight: KappaWeight) -> f64 {
        let cost = match weight {
            KappaWeight::Nominal => self.mass,
            KappaWeight::Linear => self.distance,
            KappaWeight::Quadratic => self.squared,
        };
        self.mass += mass;
        self.squared += 2. * self.distance + self.mass;
        self.distance += self.mass;
        cost
    }
}

/// Chance-corrected agreement, using O(labels.len()) auxiliary space.
///
/// Both ratings must be in `labels` for a row to contribute. Unused labels
/// still occupy ranks; if a label repeats its last position wins. At least
/// one selected label must occur in `y1`. Sample weights are finite and
/// nonnegative. Zero retained mass or zero expected disagreement returns NaN.
pub fn cohen_kappa_score(
    y1: &Labels,
    y2: &Labels,
    labels: &Labels,
    weight: KappaWeight,
    sample_weight: Option<&Vector>,
) -> Result<f64> {
    if y1.is_empty() || y1.len() != y2.len() {
        return Err("expected two nonempty vectors of equal length");
    }
    if labels.is_empty() {
        return Err("labels must contain at least one label");
    }
    sample_weight::check(
        sample_weight,
        y1.len(),
        Rules {
            zero_mass: true,
            ..Rules::POSITIVE
        },
    )?;

    // Already encoded labels need only a bounds check.
    let k = labels.len();
    let order = (!labels.iter().copied().eq(0..k))
        .then(|| labels.iter().copied().zip(0..).collect::<HashMap<_, _>>());
    let rank = |y: &usize| match &order {
        Some(map) => map.get(y).copied(),
        None => (*y < k).then_some(*y),
    };
    if !y1.iter().any(|y| rank(y).is_some()) {
        return Err("at least one label in labels must be present in y1");
    }
    let rows = || {
        y1.iter().zip(y2).enumerate().filter_map(|(i, (a, b))| {
            Some((rank(a)?, rank(b)?, sample_weight.map_or(1., |w| w[i])))
        })
    };

    // A dominant agreement can dwarf *every* disagreement. Give its
    // diagonal cell a separate unit so even a subnormal minority survives.
    let (mut pivot, mut peak, mut unit) = (k, 1., 1.);
    if sample_weight.is_some() {
        let Some((a, b, w)) = rows().max_by(|x, y| x.2.total_cmp(&y.2)) else {
            return Ok(f64::NAN);
        };
        peak = w;
        unit = if a == b {
            pivot = a;
            rows()
                .filter_map(|(i, j, w)| (i != pivot || j != pivot).then_some(w))
                .fold(0., f64::max)
        } else {
            peak
        };
        if unit == 0. {
            return Ok(f64::NAN);
        }
    }

    let mut margins = vec![(0., 0.); k];
    let (mut diagonal, mut observed) = (0., 0.);
    for (i, j, w) in rows() {
        if i == pivot && j == pivot {
            diagonal += w / peak;
        } else {
            let mass = w / unit;
            margins[i].0 += mass;
            margins[j].1 += mass;
            observed += mass * weight.cost(i, j);
        }
    }
    // Sum both directions of each off-diagonal pair as its later rank
    // arrives. This avoids both a square matrix and subtracting raw moments.
    let (mut left, mut right) = (Prefix::default(), Prefix::default());
    let (mut pairs, mut cross) = (0., 0.);
    for (i, (a, b)) in margins.into_iter().enumerate() {
        pairs += a * right.advance(b, weight) + b * left.advance(a, weight);
        if diagonal != 0. {
            cross += (a + b) * weight.cost(i, pivot);
        }
    }
    // Both observed × total and the independent pair sum are in units
    // of peak × unit. The pivot paired with itself costs zero.
    let scale = unit / peak;
    let total = diagonal + scale * (0.5 * (left.mass + right.mass));
    let expected = diagonal * cross + scale * pairs;
    Ok(1. - observed * total / expected)
}
