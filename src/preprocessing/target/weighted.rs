//! Fixed-smoothing regression with explicit or implicit unit weights.
use super::{Split, TargetEncoder, TargetMap, TargetType, Targets, compare};
use crate::{
    Array2, Labels, Matrix, Result, Vector,
    binary_units::{common_unit, integer, scaled},
    sample_weight::{self, Rules},
};
use libm::scalbn;
use ndarray::ArrayView1;
use num_bigint::{BigInt, Sign};

mod stats;
pub use stats::{TargetEncoding, WeightedTargetMap};

// Round an exact nonnegative category weight once, for both count maps
// and the optional support reported alongside target estimates.
pub(super) fn rounded_support(mass: &BigInt, unit: i32) -> Result<f64> {
    // Also reject MAX + a tiny weight, which would round back to MAX.
    if mass.bits() as i32 + unit >= 1024 && *mass > integer(f64::MAX, unit) {
        return Err("category support exceeds f64::MAX");
    }
    // Preserve the rounding bit and whether any lower bits were set.
    // A single tiny weight can break a halfway tie in a much larger sum.
    let shift = mass.bits().saturating_sub(55);
    let mut high = u64::try_from(mass.magnitude() >> shift).unwrap();
    if shift > 0 && mass.trailing_zeros().is_some_and(|z| z < shift) {
        high |= 1;
    }
    Ok(scalbn(high as f64, unit + shift as i32))
}

// Only the opt-in methods retain per-key statistics. The regular fit drops
// the moments immediately after each category's estimate is computed.
#[derive(Default)]
pub(super) struct Retained {
    columns: Vec<Vec<Moments>>,
    weight_unit: i32,
    target_unit: i32,
    smooth: BigInt,
    held_support: Option<Matrix>,
}

// Exact binary units keep both products and fold complements independent of
// the scale of the held-out rows. In particular, no large total is subtracted.
#[derive(Clone, Default)]
struct Moments {
    mass: BigInt,
    sum: BigInt,
}

impl Moments {
    fn add(&mut self, other: &Self) {
        self.mass += &other.mass;
        self.sum += &other.sum;
    }

    fn empty(&self) -> bool {
        self.mass.sign() == Sign::NoSign
    }

    fn mean(&self, unit: i32) -> f64 {
        ratio(&self.sum, &self.mass, unit)
    }

    fn estimate(&self, prior: &Self, smooth: &BigInt, unit: i32) -> f64 {
        if self.empty() {
            return prior.mean(unit);
        }
        // Compute the prior and the smoothed conditional mean as one
        // rational number, without first rounding either the sum or mass.
        let numerator = &self.sum * &prior.mass + smooth * &prior.sum;
        let denominator = (&self.mass + smooth) * &prior.mass;
        ratio(&numerator, &denominator, unit)
    }
}

fn ratio(numerator: &BigInt, denominator: &BigInt, unit: i32) -> f64 {
    if numerator.sign() == Sign::NoSign {
        return 0.;
    }
    let n = numerator.bits() as i32;
    let d = denominator.bits() as i32;
    let value = scalbn(
        scaled(numerator, -n) / scaled(denominator, -d),
        unit + n - d,
    );
    // A nonnegative-weight mean is bounded by its finite target values. A
    // high-bit rounding at that boundary can otherwise spuriously overflow.
    value.clamp(-f64::MAX, f64::MAX)
}

fn aggregate(
    rows: &[usize],
    folds: &Labels,
    mass: ArrayView1<'_, BigInt>,
    sums: &[BigInt],
    scratch: &mut Vec<(usize, Moments, Moments)>,
    mut exclude: impl FnMut(&[usize], usize, &Moments) -> Result<()>,
) -> Result<Moments> {
    scratch.clear();
    let mut all = Moments::default();
    for group in rows.chunk_by(|&i, &j| folds[i] == folds[j]) {
        let mut part = Moments::default();
        for &i in group {
            part.mass += &mass[i];
            part.sum += &sums[i];
        }
        scratch.push((group.len(), all.clone(), part.clone()));
        all.add(&part);
    }
    let mut suffix = Moments::default();
    let mut end = rows.len();
    for (size, before, part) in scratch.iter().rev() {
        let start = end - size;
        let mut complement = before.clone();
        complement.add(&suffix);
        exclude(&rows[start..end], folds[rows[start]], &complement)?;
        suffix.add(part);
        end = start;
    }
    Ok(all)
}

impl<T: PartialOrd + Clone> TargetEncoder<T> {
    /// Fit a weighted map for explicit continuous targets and fixed smoothing.
    ///
    /// Weights must be finite and nonnegative, with positive total mass.
    /// `target_type` must be [`TargetType::Continuous`] and `smooth` must be
    /// `Some(alpha)` for a finite nonnegative `alpha`. Smoothing is measured
    /// in the same units as weight mass. Adaptive smoothing and classification
    /// are not supported by the weighted methods.
    pub fn fit_weighted(
        &self,
        x: &Array2<T>,
        y: &Vector,
        weights: &Vector,
    ) -> Result<TargetMap<T>> {
        Ok(self.learn_weighted(x, y, weights, Split::Full, None)?.0)
    }

    /// Fit a full weighted map and encode each row using its fold complement.
    ///
    /// The fold IDs are contiguous, start at zero, and override `cv` and
    /// shuffle as in [`Self::fit_transform_with_folds`]. Every training
    /// complement must have positive weight mass. Unseen or zero-mass
    /// categories use that complement's weighted prior, even for `smooth = 0`.
    ///
    /// ```
    /// use sklearn_rust::{array, preprocessing::{TargetEncoder, TargetType}};
    /// let x = array![["A"], ["A"], ["A"], ["A"], ["B"], ["A"], ["C"]];
    /// let y = array![10., 10., 10., 70., 100., 30., 50.];
    /// let weights = array![1. / 3., 1. / 3., 1. / 3., 1., 1., 1., 1.];
    /// let folds = array![0, 0, 0, 0, 0, 1, 1];
    /// let cfg = TargetEncoder {
    ///     target_type: TargetType::Continuous, smooth: Some(2.),
    ///     ..Default::default()
    /// };
    /// let (_, train) = cfg.fit_transform_with_folds_weighted(&x, &y, &folds, &weights)?;
    /// assert!((train[[5, 0]] - 50.).abs() < 1e-12);
    /// assert!((train[[6, 0]] - 60.).abs() < 1e-12);
    /// # Ok::<_, sklearn_rust::Error>(())
    /// ```
    pub fn fit_transform_with_folds_weighted(
        &self,
        x: &Array2<T>,
        y: &Vector,
        folds: &Labels,
        weights: &Vector,
    ) -> Result<(TargetMap<T>, Matrix)> {
        let (fit, output) = self.learn_weighted(x, y, weights, Split::Assigned(folds), None)?;
        Ok((fit, output.unwrap()))
    }

    fn learn_weighted(
        &self,
        x: &Array2<T>,
        y: &Vector,
        weights: &Vector,
        split: Split<'_>,
        retained: Option<&mut Retained>,
    ) -> Result<(TargetMap<T>, Option<Matrix>)> {
        let smooth = match (self.target_type, self.smooth) {
            (TargetType::Continuous, Some(smooth)) => smooth,
            _ => {
                return Err(
                    "weighted target encoding requires continuous targets and fixed smoothing",
                );
            }
        };
        let t = self.validate(x, y)?;
        sample_weight::check(Some(weights), x.nrows(), Rules::POSITIVE)?;
        self.learn_fixed(x, &t, split, smooth, weights, retained)
    }

    pub(super) fn learn_fixed(
        &self,
        x: &Array2<T>,
        t: &Targets<'_>,
        split: Split<'_>,
        smooth: f64,
        weights: &Vector,
        mut retained: Option<&mut Retained>,
    ) -> Result<(TargetMap<T>, Option<Matrix>)> {
        let (n, p) = x.dim();
        let training = !matches!(split, Split::Full);
        let folds = self.partition(t, split)?;
        let count = folds.iter().max().unwrap() + 1;
        if p > isize::MAX as usize / size_of::<f64>() / n {
            return Err("encoded design too wide");
        }

        let weight_unit = common_unit(weights.iter().copied().chain([smooth])).unwrap();
        let target_unit = common_unit(t.y.iter().copied()).unwrap();
        let smooth = integer(smooth, weight_unit);
        // The unweighted path broadcasts a single exact unit across all rows.
        // User-supplied weights have already been checked for length n.
        let mass = weights.mapv(|w| integer(w, weight_unit));
        let mass = mass.broadcast(n).unwrap();
        let sums: Vec<_> =
            t.y.iter()
                .zip(&mass)
                .map(|(&v, w)| integer(v, target_unit) * w)
                .collect();

        let mut output = training.then(|| Matrix::zeros((p, n)));
        let mut support = (training && retained.is_some()).then(|| Matrix::zeros((p, n)));
        let mut order: Vec<_> = (0..n).collect();
        order.sort_unstable_by_key(|&i| (folds[i], i));
        let mut priors = vec![Moments::default(); count];
        let mut scratch = Vec::new();
        let global = aggregate(&order, &folds, mass, &sums, &mut scratch, |_, f, m| {
            priors[f] = m.clone();
            Ok(())
        })?;
        if training && priors.iter().any(Moments::empty) {
            return Err("every training fold complement must have positive weight mass");
        }
        let mean = global.mean(target_unit);
        let mut categories = Vec::with_capacity(p);
        let mut encodings = Vec::with_capacity(p);
        for (j, col) in x.columns().into_iter().enumerate() {
            order.sort_unstable_by(|&a, &b| {
                compare(&col[a], &col[b]).then_with(|| (folds[a], a).cmp(&(folds[b], b)))
            });
            let groups = order.chunk_by(|&a, &b| compare(&col[a], &col[b]).is_eq());
            let keys = match &self.categories {
                Some(v) => v[j].clone(),
                None => groups.clone().map(|g| col[g[0]].clone()).collect(),
            };
            let mut table = Matrix::from_elem((keys.len(), 1), mean);
            let mut stats = retained
                .as_ref()
                .map(|_| vec![Moments::default(); keys.len()]);
            for (idx, rows) in groups.enumerate() {
                let code = if self.categories.is_some() {
                    keys.binary_search_by(|a| compare(a, &col[rows[0]])).ok()
                } else {
                    Some(idx)
                };
                let all = aggregate(rows, &folds, mass, &sums, &mut scratch, |held, f, train| {
                    if let Some(z) = &mut output {
                        let prior = &priors[f];
                        let estimate = if code.is_some() {
                            train.estimate(prior, &smooth, target_unit)
                        } else {
                            prior.mean(target_unit)
                        };
                        for &i in held {
                            z[[j, i]] = estimate;
                        }
                        if code.is_some()
                            && let Some(m) = &mut support
                        {
                            let included = rounded_support(&train.mass, weight_unit)?;
                            for &i in held {
                                m[[j, i]] = included;
                            }
                        }
                    }
                    Ok(())
                })?;
                if let Some(k) = code {
                    table[[k, 0]] = all.estimate(&global, &smooth, target_unit);
                    if let Some(column) = &mut stats {
                        column[k] = all;
                    }
                }
            }
            if let (Some(store), Some(column)) = (&mut retained, stats) {
                store.columns.push(column);
            }
            categories.push(keys);
            encodings.push(table);
        }
        if let Some(store) = retained {
            store.weight_unit = weight_unit;
            store.target_unit = target_unit;
            store.smooth = smooth;
            store.held_support = support.map(Matrix::reversed_axes);
        }
        let fit = TargetMap {
            categories,
            encodings,
            means: Vector::from_vec(vec![mean]),
            classes: vec![],
            target_type: TargetType::Continuous,
        };
        Ok((fit, output.map(Matrix::reversed_axes)))
    }
}
