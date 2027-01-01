use crate::{
    Result,
    binary_units::{common_unit, integer, rounded_ratio},
};
use num_bigint::BigInt;
use std::cmp::Ordering;

/// Squared-error concentration on the `k` largest absolute residuals.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ErrorTail {
    /// Fraction of total squared error, undefined for perfect predictions.
    pub share: Option<f64>,
    /// Present only when an ordering variable was supplied.
    pub comparison: Option<TailComparison>,
}

/// A second top-k slice of the same observations.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TailComparison {
    /// Fraction of total squared error, undefined for perfect predictions.
    pub share: Option<f64>,
    /// Sum of the smaller of the two membership weights on each row, in `[0, k]`.
    pub overlap: f64,
}

struct Membership {
    units: Vec<usize>,
    denominator: usize,
}

impl Membership {
    fn largest(n: usize, k: usize, cmp: impl Fn(usize, usize) -> Ordering) -> Self {
        let mut units: Vec<_> = (0..n).collect();
        let cutoff = *units.select_nth_unstable_by(k - 1, |&i, &j| cmp(j, i)).1;
        let mut remaining = k;
        let mut denominator = 0;
        for i in 0..n {
            match cmp(i, cutoff) {
                Ordering::Greater => remaining -= 1,
                Ordering::Equal => denominator += 1,
                Ordering::Less => (),
            }
        }
        for (i, u) in units.iter_mut().enumerate() {
            *u = match cmp(i, cutoff) {
                Ordering::Greater => denominator,
                Ordering::Equal => remaining,
                Ordering::Less => 0,
            };
        }
        Self { units, denominator }
    }

    fn share(&self, errors: &[BigInt], total: &BigInt) -> Option<f64> {
        if total.bits() == 0 {
            return None;
        }
        let sum: BigInt = errors.iter().zip(&self.units).map(|(e, &u)| e * u).sum();
        rounded_ratio(sum, total * self.denominator, 0)
    }

    fn overlap(&self, other: &Self) -> f64 {
        // Express both memberships over the same denominator before comparing.
        let mass: BigInt = self
            .units
            .iter()
            .zip(&other.units)
            .map(|(&a, &b)| {
                (a as u128 * other.denominator as u128).min(b as u128 * self.denominator as u128)
            })
            .map(BigInt::from)
            .sum();
        rounded_ratio(mass, BigInt::from(self.denominator) * other.denominator, 0)
            .expect("overlap cannot exceed the number of rows")
    }
}

/// Measure how much squared error comes from the `k` largest absolute misses.
/// Optionally compare to the `k` largest values of an aligned ordering variable.
/// Each slice divides its remaining places equally among all rows at its cutoff.
/// A perfect fit has undefined shares, but membership overlap is still defined.
///
/// This retrospective diagnostic uses O(n) scratch entries without modifying
/// [`crate::metrics::RegressionStats`] or reordering inputs. Outcomes can define
/// retrospective slices only, not an inference-time routing rule. All values
/// must be finite and `1 <= k <= n`.
///
/// ```
/// use sklearn_rust::metrics::squared_error_tail;
/// let y = [0., 20., 30., 4., 1.];
/// let tail = squared_error_tail(&y, &[4., 23., 27., 5., 1.], 2, Some(&y))?;
/// assert_eq!(tail.share, Some(25. / 35.));
/// let targets = tail.comparison.unwrap();
/// assert_eq!(targets.share, Some(18. / 35.));
/// assert_eq!(targets.overlap, 1.);
/// # Ok::<_, sklearn_rust::Error>(())
/// ```
pub fn squared_error_tail(
    actual: &[f64],
    predicted: &[f64],
    k: usize,
    ordering: Option<&[f64]>,
) -> Result<ErrorTail> {
    let n = actual.len();
    if k == 0 || k > n || predicted.len() != n {
        return Err("expected aligned observations and a count between one and the row count");
    }
    if ordering.is_some_and(|v| v.len() != n || v.iter().any(|x| !x.is_finite())) {
        return Err("expected one finite ordering value per row");
    }
    // The common binary unit cancels in both shares. Exact subtraction also
    // distinguishes residuals whose magnitudes round to the same f64.
    let unit = common_unit(actual.iter().chain(predicted).copied())
        .ok_or("expected finite observations")?;
    let errors: Vec<_> = actual
        .iter()
        .zip(predicted)
        .map(|(&a, &p)| {
            let d = integer(a, unit) - integer(p, unit);
            &d * &d
        })
        .collect();
    let total: BigInt = errors.iter().sum();
    let misses = Membership::largest(n, k, |i, j| errors[i].cmp(&errors[j]));
    let comparison = ordering.map(|v| {
        let slice = Membership::largest(n, k, |i, j| {
            v[i].partial_cmp(&v[j]).expect("finite ordering")
        });
        TailComparison {
            share: slice.share(&errors, &total),
            overlap: misses.overlap(&slice),
        }
    });
    Ok(ErrorTail {
        share: misses.share(&errors, &total),
        comparison,
    })
}
