//! Group resampling of balanced accuracy with a fixed set of true classes.
use super::cluster_bootstrap::{sampled, validate_counts};
use crate::binary_units::scaled;
use crate::{Labels, Result};
use libm::scalbn;
use num_bigint::{BigInt, Sign};
use std::collections::{BTreeMap, BTreeSet};

mod macro_f1;
pub use macro_f1::{MacroF1BootstrapReport, PairedMacroF1Bootstrap};

/// Descriptive sensitivity of first minus second balanced accuracy to sampling
/// whole groups. This conditions on fixed predictions; it is not a significance
/// test and does not measure training, tuning, or group-selection uncertainty.
#[derive(Debug, PartialEq)]
pub struct BalancedAccuracyBootstrapReport {
    /// Difference on the original rows, with each group included once.
    pub observed: f64,
    pub attempted: usize,
    pub valid: usize,
    pub undefined: usize,
    pub wins: usize,
    pub ties: usize,
    pub losses: usize,
    differences: Vec<f64>,
}

impl BalancedAccuracyBootstrapReport {
    /// Interpolate at `(valid - 1) * probability` in sorted order. Returns
    /// `None` when no draw contains every original class.
    pub fn quantile(&self, probability: f64) -> Result<Option<f64>> {
        quantile(&self.differences, probability)
    }

    /// Whether the reported valid differences are all equal, or `None` when
    /// none are defined. Comparison is at the returned `f64` precision.
    pub fn is_degenerate(&self) -> Option<bool> {
        Some(self.differences.first()? == self.differences.last()?)
    }
}

#[derive(Debug)]
struct Cell {
    class: usize,
    support: usize,
    gap: i128,
}

/// Preaggregate only observed group/class pairs for paired whole-group draws.
///
/// The ascending distinct true classes are fixed at construction. A draw that
/// omits any of them returns `None`, rather than changing the averaging set.
/// At least one row and one group are required; one class or group is allowed.
/// Group IDs and labels are sparse `usize` keys and need not be consecutive.
/// Predictions outside the true class set are simply incorrect for that row.
///
/// Differences use the exact rational sum of per-class correct-count gaps.
/// The least common denominator is an arbitrary-precision integer, so ties and
/// win/loss signs do not depend on floating-point cancellation. Returned values
/// and quantiles are `f64`: an exceptionally small nonzero value can round to
/// zero even though the report counts its exact sign as a win or loss. The
/// required integer work can grow with the number and support of the classes.
///
/// ```
/// use sklearn_rust::{array, metrics::PairedBalancedAccuracyBootstrap};
/// let plan = PairedBalancedAccuracyBootstrap::new(
///     &array![4, 17, 4, 17], &array![4, 17, 4, 17],
///     &array![17, 4, 17, 4], &[7, 7, 23, 23])?;
/// assert_eq!(plan.groups(), [7, 23]);
/// assert_eq!(plan.classes(), [4, 17]);
/// assert_eq!(plan.difference(&[2, 0])?, Some(1.));
/// assert_eq!(plan.sample(20, 42)?.wins, 20);
/// # Ok::<(), sklearn_rust::Error>(())
/// ```
#[derive(Debug)]
pub struct PairedBalancedAccuracyBootstrap {
    keys: Vec<usize>,
    classes: Vec<usize>,
    cells: Vec<Vec<Cell>>,
}

impl PairedBalancedAccuracyBootstrap {
    /// Take aligned true labels, two fixed predictions and one group per row.
    pub fn new(y: &Labels, first: &Labels, second: &Labels, groups: &[usize]) -> Result<Self> {
        if y.is_empty() || [first.len(), second.len(), groups.len()] != [y.len(); 3] {
            return Err("expected one label, two predictions and one group per row");
        }
        let classes: Vec<_> = y
            .iter()
            .copied()
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        let mut by_group = BTreeMap::<usize, BTreeMap<usize, (usize, i128)>>::new();
        for (((&actual, &a), &b), &group) in y.iter().zip(first).zip(second).zip(groups) {
            let item = by_group
                .entry(group)
                .or_default()
                .entry(actual)
                .or_default();
            item.0 = item.0.checked_add(1).ok_or("group support overflow")?;
            item.1 += i128::from(a == actual) - i128::from(b == actual);
        }
        let mut keys = Vec::with_capacity(by_group.len());
        let mut cells = Vec::with_capacity(by_group.len());
        let mut largest = 0usize;
        for (key, values) in by_group {
            let mut group = Vec::with_capacity(values.len());
            let mut size = 0usize;
            for (label, (support, gap)) in values {
                size = size.checked_add(support).ok_or("group support overflow")?;
                group.push(Cell {
                    class: classes.binary_search(&label).unwrap(),
                    support,
                    gap,
                });
            }
            largest = largest.max(size);
            keys.push(key);
            cells.push(group);
        }
        keys.len()
            .checked_mul(largest)
            .ok_or("resampled row count overflow")?;
        Ok(Self {
            keys,
            classes,
            cells,
        })
    }

    /// Ascending unique group keys, the order of explicit multiplicities.
    pub fn groups(&self) -> &[usize] {
        &self.keys
    }

    /// Ascending unique true labels fixed for every draw.
    pub fn classes(&self) -> &[usize] {
        &self.classes
    }

    /// First minus second on one draw. Counts must sum to the number of groups.
    /// An omitted original class makes the draw undefined, returning `None`.
    pub fn difference(&self, counts: &[usize]) -> Result<Option<f64>> {
        Ok(self.evaluate(counts)?.map(|(value, _)| value))
    }

    fn evaluate(&self, counts: &[usize]) -> Result<Option<(f64, Sign)>> {
        validate_counts(counts, self.keys.len())?;
        let mut totals = vec![(0usize, 0i128); self.classes.len()];
        for (group, &count) in self.cells.iter().zip(counts) {
            if count == 0 {
                continue;
            }
            let multiplier = i128::try_from(count).map_err(|_| "resampled count overflow")?;
            for cell in group {
                let total = &mut totals[cell.class];
                total.0 = total
                    .0
                    .checked_add(
                        cell.support
                            .checked_mul(count)
                            .ok_or("resampled support overflow")?,
                    )
                    .ok_or("resampled support overflow")?;
                total.1 = total
                    .1
                    .checked_add(
                        cell.gap
                            .checked_mul(multiplier)
                            .ok_or("resampled gap overflow")?,
                    )
                    .ok_or("resampled gap overflow")?;
            }
        }
        if totals.iter().any(|&(support, _)| support == 0) {
            return Ok(None);
        }
        let (mut numerator, mut denominator) = (BigInt::from(0), BigInt::from(1));
        for (support, gap) in totals {
            add_fraction(&mut numerator, &mut denominator, gap, support as u128);
        }
        let sign = numerator.sign();
        let value = ratio(&numerator, &denominator, self.classes.len())?;
        Ok(Some((value, sign)))
    }

    /// Stream explicit group multiplicities, retaining valid differences for
    /// quantiles. Undefined draws count toward `attempted` and are not replaced.
    pub fn resample<I, T>(&self, draws: I) -> Result<BalancedAccuracyBootstrapReport>
    where
        I: IntoIterator<Item = T>,
        T: AsRef<[usize]>,
    {
        self.summarize(draws.into_iter().map(|d| self.evaluate(d.as_ref())))
    }

    /// Draw G group indices G times per attempt with seeded MT19937 and masked
    /// rejection sampling. A single group is permitted and always repeats.
    pub fn sample(&self, draws: usize, seed: u32) -> Result<BalancedAccuracyBootstrapReport> {
        if draws > isize::MAX as usize / size_of::<f64>() {
            return Err("too many bootstrap draws");
        }
        self.summarize(sampled(self.keys.len(), draws, seed, |counts| {
            self.evaluate(counts)
        }))
    }

    fn summarize(
        &self,
        draws: impl Iterator<Item = Result<Option<(f64, Sign)>>>,
    ) -> Result<BalancedAccuracyBootstrapReport> {
        let summary = summarize(draws)?;
        let observed = self.evaluate(&vec![1; self.keys.len()])?.unwrap().0;
        Ok(BalancedAccuracyBootstrapReport {
            observed,
            attempted: summary.attempted,
            valid: summary.differences.len(),
            undefined: summary.undefined,
            wins: summary.wins,
            ties: summary.ties,
            losses: summary.losses,
            differences: summary.differences,
        })
    }
}

fn quantile(d: &[f64], probability: f64) -> Result<Option<f64>> {
    if !(0.0..=1.0).contains(&probability) {
        return Err("expected a quantile probability in [0, 1]");
    }
    if d.is_empty() {
        return Ok(None);
    }
    let index = probability * (d.len() - 1) as f64;
    let left = d[index.floor() as usize];
    let right = d[index.ceil() as usize];
    Ok(Some(left + index.fract() * (right - left)))
}

#[derive(Default)]
struct DrawSummary {
    attempted: usize,
    undefined: usize,
    wins: usize,
    ties: usize,
    losses: usize,
    differences: Vec<f64>,
}

fn summarize(draws: impl Iterator<Item = Result<Option<(f64, Sign)>>>) -> Result<DrawSummary> {
    let mut summary = DrawSummary::default();
    for draw in draws {
        summary.attempted = summary
            .attempted
            .checked_add(1)
            .ok_or("too many bootstrap draws")?;
        match draw? {
            Some((value, sign)) => {
                match sign {
                    Sign::Plus => summary.wins += 1,
                    Sign::NoSign => summary.ties += 1,
                    Sign::Minus => summary.losses += 1,
                }
                summary.differences.push(value);
            }
            None => summary.undefined += 1,
        }
    }
    if summary.attempted == 0 {
        return Err("expected at least one bootstrap draw");
    }
    summary.differences.sort_unstable_by(f64::total_cmp);
    Ok(summary)
}

fn gcd(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

fn add_fraction(numerator: &mut BigInt, denominator: &mut BigInt, term: i128, divisor: u128) {
    if term == 0 {
        return;
    }
    // Grow by the least common denominator, not the product. This
    // remains exact even when the denominator exceeds u128.
    let remainder = u128::try_from(&*denominator % BigInt::from(divisor)).unwrap();
    let common = gcd(divisor, remainder);
    let multiplier = divisor / common;
    *numerator = &*numerator * multiplier + (&*denominator / common) * term;
    *denominator *= multiplier;
}

fn ratio(numerator: &BigInt, denominator: &BigInt, classes: usize) -> Result<f64> {
    if numerator.sign() == Sign::NoSign {
        return Ok(0.);
    }
    let n = i32::try_from(numerator.bits()).map_err(|_| "balanced accuracy ratio is too large")?;
    let d =
        i32::try_from(denominator.bits()).map_err(|_| "balanced accuracy ratio is too large")?;
    // An average of class score differences lies in [-1, 1]. Independent
    // high-bit conversions can overshoot either boundary by one ulp.
    Ok(scalbn(
        scaled(numerator, -n) / scaled(denominator, -d) / classes as f64,
        n - d,
    )
    .clamp(-1., 1.))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[cfg(target_pointer_width = "64")]
    fn exact_ties_survive_denominators_larger_than_u128() -> Result<()> {
        let supports = [
            1_000_000_007usize,
            1_000_000_009,
            1_000_000_021,
            1_000_000_033,
            1_000_000_087,
            1_000_000_093,
        ];
        let mut cells = Vec::new();
        for (i, &support) in supports.iter().enumerate() {
            cells.push(Cell {
                class: i,
                support,
                gap: 1,
            });
        }
        for (i, &support) in supports.iter().enumerate() {
            cells.push(Cell {
                class: i + supports.len(),
                support,
                gap: -1,
            });
        }
        let model = PairedBalancedAccuracyBootstrap {
            keys: vec![7],
            classes: (0..12).collect(),
            cells: vec![cells],
        };
        assert_eq!(model.difference(&[1])?, Some(0.));
        let report = model.sample(3, 4)?;
        assert_eq!((report.wins, report.ties, report.losses), (0, 3, 0));
        Ok(())
    }

    #[test]
    fn checked_support_and_exact_sign_on_underflow() -> Result<()> {
        let impossible = PairedBalancedAccuracyBootstrap {
            keys: vec![1, 2],
            classes: vec![4],
            cells: vec![
                vec![Cell {
                    class: 0,
                    support: usize::MAX,
                    gap: 1,
                }],
                vec![],
            ],
        };
        assert!(impossible.difference(&[2, 0]).is_err());

        let tiny = ratio(&BigInt::from(1), &(BigInt::from(1) << 1200), 1)?;
        assert_eq!(tiny, 0.);
        let model = PairedBalancedAccuracyBootstrap::new(
            &Labels::from(vec![4]),
            &Labels::from(vec![4]),
            &Labels::from(vec![0]),
            &[7],
        )?;
        let report = model.summarize(
            [
                Ok(Some((tiny, Sign::Plus))),
                Ok(Some((-tiny, Sign::Minus))),
                Ok(Some((0., Sign::NoSign))),
            ]
            .into_iter(),
        )?;
        assert_eq!((report.wins, report.ties, report.losses), (1, 1, 1));
        Ok(())
    }
}
