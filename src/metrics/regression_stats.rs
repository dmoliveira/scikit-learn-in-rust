//! Mergeable weighted errors. Store one summary per output, independent of row count.
use crate::{
    Axis, Matrix, Result, Vector,
    reduction::roundoff,
    sample_weight::{self, Rules},
    sum_squares::{Scaled, Squares},
};
use ndarray::ArrayView2;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RegressionMetric {
    Mae,
    /// Mean asymmetric absolute error at a quantile in [0, 1].
    Pinball(f64),
    Mse,
    Rmse,
    /// Relative error as a fraction, using machine epsilon for zero targets.
    Mape,
    R2,
    ExplainedVariance,
}

// Keep the mean relative to a value from the heavier side of each merge.
// A large constant offset then cancels before small increments are added.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
struct Moments<S = Scaled> {
    base: f64,
    offset: S,
    scatter: S,
}

impl Moments {
    fn repair_unit_scatter(&mut self, mut values: impl Iterator<Item = (f64, f64)>) {
        if !self.scatter.small() {
            return;
        }
        // The residual may differ only in its subtraction remainder. Take
        // differences before scaling: the shared high part can be large.
        let (_, first_low) = values.next().unwrap();
        let (mut mean, mut sum) = (0., 0.);
        for (i, (value, low)) in values.enumerate() {
            let distance = (value - self.base) + (low - first_low);
            let delta = distance * Squares::TINY_SCALE - mean;
            let step = delta / (i + 2) as f64;
            mean += step;
            sum += delta * (delta - step);
        }
        self.offset = Scaled::plain(first_low).plus(Scaled::offset(mean, Scaled::TINY_BITS));
        self.scatter = Squares::tiny_sum(sum);
    }

    fn is_valid(&self) -> bool {
        self.base.is_finite() & self.offset.valid_offset() & self.scatter.valid()
    }

    fn merge<const SCALED: bool>(&mut self, other: Self, fraction: f64, a: f64, b: f64) {
        let delta = other.base - self.base;
        if !SCALED {
            let d = delta + (other.offset.unscaled() - self.offset.unscaled());
            self.offset = Scaled::plain(self.offset.unscaled() + fraction * d);
            self.scatter = self
                .scatter
                .plain_sum(other.scatter.unscaled() + (a * fraction) * d * d);
            return;
        }
        // Work in common units until both the new mean and its contribution
        // to scatter have been formed. This also works for a one-row shard.
        if delta == 0. && self.offset == other.offset {
            self.scatter = self.scatter.plus(other.scatter);
            return;
        }
        let delta = Scaled::plain(delta);
        let bits = if delta.small() && self.offset.small() && other.offset.small() {
            Scaled::TINY_BITS
        } else {
            0
        };
        let offset = self.offset.in_units(bits);
        let d = delta.in_units(bits) + (other.offset.in_units(bits) - offset);
        self.offset = Scaled::offset(offset + fraction * d, bits);
        let correction = Squares::correction(a, b, fraction, d, bits);
        self.scatter = self.scatter.plus(other.scatter.plus(correction));
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
struct Output<S = Squares> {
    truth: Moments<S>,
    error: Moments<S>,
    // Store the two sides separately. This avoids subtracting nearly
    // equal sums for extreme quantiles and allows scoring any q after merging.
    under: S,
    over: S,
    squared: S,
    relative: S,
}

impl Output {
    #[inline]
    fn validate(&self) -> Result<()> {
        let valid = self.truth.is_valid()
            & self.error.is_valid()
            & self.under.valid()
            & self.over.valid()
            & self.squared.valid()
            & self.relative.valid();
        if !valid {
            return Err("regression summary overflow; rescale targets or weights");
        }
        Ok(())
    }

    fn observation<const SCALED: bool>(y: f64, p: f64, w: f64) -> Self {
        let d = y - p;
        let absolute = Scaled::plain(w).times(d.abs());
        let zero = Scaled::default();
        Self {
            truth: Moments {
                base: y,
                ..Default::default()
            },
            error: Moments {
                base: d,
                // A large constant prediction can round distinct y - p to
                // the same f64. Keep the low part for centered residuals.
                offset: Scaled::plain(roundoff(y, -p, d)),
                ..Default::default()
            },
            under: if d > 0. { absolute } else { zero },
            over: if d < 0. { absolute } else { zero },
            squared: if SCALED {
                Squares::weighted(w, d)
            } else {
                Squares::plain(w * d * d)
            },
            relative: absolute.divided_by(y.abs().max(f64::EPSILON)),
        }
    }
    fn merge<const SCALED: bool>(&mut self, mut other: Self, fraction: f64, a: f64, b: f64) {
        // If the incoming mass dominates, b / (a + b) can round to 1.
        // Move the origin as well, so later rows near the new mean keep
        // their contrasts even if the light shard was very far away.
        let (a, b, fraction) = if b > a {
            std::mem::swap(self, &mut other);
            (b, a, a / (a + b))
        } else {
            (a, b, fraction)
        };
        self.truth.merge::<SCALED>(other.truth, fraction, a, b);
        self.error.merge::<SCALED>(other.error, fraction, a, b);
        self.under = self.under.plus(other.under);
        self.over = self.over.plus(other.over);
        self.squared = if SCALED {
            self.squared.plus(other.squared)
        } else {
            self.squared.plain_sum(other.squared.unscaled())
        };
        self.relative = self.relative.plus(other.relative);
    }

    // Check even excluded rows, but skip their residuals: two finite
    // values can have a difference outside the range of f64.
    #[inline]
    fn observe<const SCALED: bool>(
        &mut self,
        y: f64,
        p: f64,
        weight: f64,
        mass: f64,
        fraction: f64,
    ) -> Result<()> {
        if !(y.is_finite() & p.is_finite()) {
            return Err("expected finite observations and predictions");
        }
        if weight > 0. {
            let row = Self::observation::<SCALED>(y, p, weight);
            if mass == 0. {
                *self = row;
            } else {
                self.merge::<SCALED>(row, fraction, mass, weight);
            }
        }
        Ok(())
    }

    #[inline]
    fn try_merge(&mut self, other: Self, fraction: f64, a: f64, b: f64) -> Result<()> {
        let mut next = *self;
        next.merge::<true>(other, fraction, a, b);
        next.validate()?;
        *self = next;
        Ok(())
    }
}

/// Weighted per-target metrics for dense regression batches. Clone or merge
/// this state rather than concatenating predictions. A default state is empty.
/// The `serde` feature supports resuming finite summaries, including
/// all-zero-weight batches, without saving the individual samples.
#[derive(Clone, Debug, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct RegressionStats {
    rows: usize,
    mass: f64,
    outputs: Vec<Output>,
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for RegressionStats {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        #[derive(serde::Deserialize)]
        struct Snapshot {
            rows: usize,
            mass: f64,
            outputs: Vec<Output>,
        }
        let Snapshot {
            rows,
            mass,
            outputs,
        } = Snapshot::deserialize(d)?;
        Self {
            rows,
            mass,
            outputs,
        }
        .checked()
        .map_err(serde::de::Error::custom)
    }
}

#[cfg(feature = "serde")]
impl RegressionStats {
    fn checked(self) -> Result<Self> {
        if !self.mass.is_finite()
            || self.mass < 0.
            || (self.rows == 0) != self.outputs.is_empty()
            || (self.rows == 0 && self.mass != 0.)
            || self
                .outputs
                .iter()
                .any(|o| o.validate().is_err() || (self.mass == 0. && *o != Output::default()))
        {
            return Err("invalid regression metric summary");
        }
        Ok(self)
    }

    /// Read a binary checkpoint written through 0.14.0 using
    /// `#[serde(deserialize_with = "RegressionStats::deserialize_legacy")]`.
    /// JSON accepts the old scalar representation directly. No reader can
    /// recover contributions that already rounded to zero before saving.
    pub fn deserialize_legacy<'de, D: serde::Deserializer<'de>>(
        d: D,
    ) -> std::result::Result<Self, D::Error> {
        #[derive(serde::Deserialize)]
        struct Legacy {
            rows: usize,
            mass: f64,
            outputs: Vec<Output<f64>>,
        }
        let Legacy {
            rows,
            mass,
            outputs,
        } = serde::Deserialize::deserialize(d)?;
        let convert = |m: Moments<f64>| Moments {
            base: m.base,
            offset: Scaled::plain(m.offset),
            scatter: Squares::plain(m.scatter),
        };
        let outputs = outputs
            .into_iter()
            .map(|o| Output {
                truth: convert(o.truth),
                error: convert(o.error),
                under: Scaled::plain(o.under),
                over: Scaled::plain(o.over),
                squared: Squares::plain(o.squared),
                relative: Scaled::plain(o.relative),
            })
            .collect();
        Self {
            rows,
            mass,
            outputs,
        }
        .checked()
        .map_err(serde::de::Error::custom)
    }
}

impl RegressionStats {
    pub fn from_batch(y: &Matrix, predicted: &Matrix) -> Result<Self> {
        Self::from_views(y.view(), predicted.view(), None)
    }

    pub fn from_weighted(y: &Matrix, predicted: &Matrix, weight: &Vector) -> Result<Self> {
        Self::from_views(y.view(), predicted.view(), Some(weight))
    }

    pub fn from_vectors(y: &Vector, predicted: &Vector) -> Result<Self> {
        Self::from_views(
            y.view().insert_axis(Axis(1)),
            predicted.view().insert_axis(Axis(1)),
            None,
        )
    }

    fn from_views(
        y: ArrayView2<'_, f64>,
        p: ArrayView2<'_, f64>,
        w: Option<&Vector>,
    ) -> Result<Self> {
        if y.is_empty() || y.dim() != p.dim() {
            return Err("expected matching nonempty regression arrays");
        }
        let batch = Rules {
            zero_mass: true,
            ..Rules::POSITIVE
        };
        let total = sample_weight::check(w, y.nrows(), batch)?;
        let w = w.filter(|weights| !crate::array_all(weights.view(), |v| v == 1.));
        // A subnormal weight or fraction can lose precision even if the
        // *final* scatter is normal (e.g. very different shard masses).
        if let Some(weights) = w {
            if !total.is_finite() {
                return Err("sample weight overflow");
            }
            let limit = f64::MIN_POSITIVE * total.max(2.);
            if weights.iter().any(|&v| v > 0. && v < limit) {
                return Self::reduce::<true>(y, p, w);
            }
        }
        let mut fast = Self::reduce::<false>(y, p, w)?;
        if fast.mass > 0. {
            for (j, out) in fast.outputs.iter_mut().enumerate() {
                let sums = [out.squared, out.truth.scatter, out.error.scatter];
                if !sums.iter().any(|s| s.small()) {
                    continue;
                }
                // With unit weights, rescale only the endangered sums, once
                // per column. The two absolute-error sums cannot cancel, so a
                // perfect fit needs no second pass over the residuals.
                let Some(weights) = w else {
                    let a = y.column(j);
                    // At |base| >= 2^-400, distinct targets are at least
                    // 2^-453 apart, so their scatter cannot round to zero.
                    if !out.truth.scatter.is_zero() || out.truth.base.abs() < 2f64.powi(-400) {
                        out.truth.repair_unit_scatter(a.iter().map(|&v| (v, 0.)));
                    }
                    if !out.under.is_zero() || !out.over.is_zero() {
                        let b = p.column(j);
                        let errors = a.iter().zip(b).map(|(&v, &u)| {
                            let d = v - u;
                            (d, roundoff(v, -u, d))
                        });
                        out.error.repair_unit_scatter(errors.clone());
                        if out.squared.small() {
                            out.squared = Squares::tiny_sum(
                                errors.map(|(d, _)| (d * Squares::TINY_SCALE).powi(2)).sum(),
                            );
                        }
                    }
                    out.validate()?;
                    continue;
                };
                // Distinguish true zeros (exact fit, fixed bias or constant
                // target) from a sum whose nonzero terms all rounded to zero.
                let lost = sums.iter().any(|s| s.small() && !s.is_zero())
                    || y.column(j)
                        .iter()
                        .zip(p.column(j))
                        .enumerate()
                        .any(|(i, (&t, &u))| {
                            let d = t - u;
                            weights[i] > 0.
                                && ((out.squared.is_zero() && d != 0.)
                                    || (out.truth.scatter.is_zero() && t != out.truth.base)
                                    || (out.error.scatter.is_zero()
                                        && (d != out.error.base
                                            || roundoff(t, -u, d) != out.error.offset.unscaled())))
                        });
                if lost {
                    return Self::reduce::<true>(y, p, w);
                }
            }
        }
        Ok(fast)
    }

    fn reduce<const SCALED: bool>(
        y: ArrayView2<'_, f64>,
        p: ArrayView2<'_, f64>,
        w: Option<&Vector>,
    ) -> Result<Self> {
        let mut state = Self {
            rows: y.nrows(),
            mass: 0.,
            outputs: vec![Output::default(); y.ncols()],
        };
        let step = |i: usize, previous: f64| {
            let weight = w.map_or(1., |weights| weights[i]);
            let mass = previous + weight;
            let fraction = if weight == 0. { 0. } else { weight / mass };
            (weight, mass, fraction)
        };
        // A single target needs no row views or inner column loop. Keep
        // logical order even when one of the inputs has a negative stride.
        if let ([out], Some(a), Some(b)) =
            (state.outputs.as_mut_slice(), y.as_slice(), p.as_slice())
        {
            let mut summary = Output::default();
            for (i, (&v, &u)) in a.iter().zip(b).enumerate() {
                let (weight, mass, fraction) = step(i, state.mass);
                summary.observe::<SCALED>(v, u, weight, state.mass, fraction)?;
                state.mass = mass;
            }
            *out = summary;
        } else {
            for (i, (a, b)) in y.rows().into_iter().zip(p.rows()).enumerate() {
                let (weight, mass, fraction) = step(i, state.mass);
                for ((&v, &u), out) in a.iter().zip(b).zip(&mut state.outputs) {
                    out.observe::<SCALED>(v, u, weight, state.mass, fraction)?;
                }
                state.mass = mass;
            }
        }
        if !state.mass.is_finite() {
            return Err("sample weight overflow");
        }
        // The batch is still private. Check its summaries once, outside the row loop.
        state.outputs.iter().try_for_each(Output::validate)?;
        Ok(state)
    }

    pub fn count(&self) -> usize {
        self.rows
    }
    pub fn weight_sum(&self) -> f64 {
        self.mass
    }

    pub fn partial_fit(&mut self, y: &Matrix, predicted: &Matrix) -> Result<()> {
        self.merge(&Self::from_batch(y, predicted)?)
    }

    /// Accumulate a single observed value and its prediction with unit weight.
    /// After the first sample this reuses the single-output summary.
    pub fn partial_fit_one(&mut self, y: f64, predicted: f64) -> Result<()> {
        if !y.is_finite() || !predicted.is_finite() {
            return Err("expected finite observations and predictions");
        }
        let row = Output::observation::<true>(y, predicted, 1.);
        if self.mass == 0. || self.outputs.len() != 1 {
            return self.merge_outputs(1, 1., &[row]);
        }
        let (rows, mass) = self.checked_totals(1, 1.)?;
        let fraction = 1. / mass;
        self.outputs[0].try_merge(row, fraction, self.mass, 1.)?;
        self.rows = rows;
        self.mass = mass;
        Ok(())
    }

    /// A batch with zero weight contributes to the row count but not the
    /// scores. The combined state must have positive mass before scoring.
    pub fn partial_fit_with_sample_weight(
        &mut self,
        y: &Matrix,
        predicted: &Matrix,
        weight: &Vector,
    ) -> Result<()> {
        self.merge(&Self::from_weighted(y, predicted, weight)?)
    }

    pub fn merge(&mut self, other: &Self) -> Result<()> {
        self.merge_outputs(other.rows, other.mass, &other.outputs)
    }

    fn checked_totals(&self, count: usize, weight: f64) -> Result<(usize, f64)> {
        let rows = self
            .rows
            .checked_add(count)
            .ok_or("sample count overflow")?;
        let mass = self.mass + weight;
        if !mass.is_finite() {
            return Err("sample weight overflow");
        }
        Ok((rows, mass))
    }

    fn merge_outputs(&mut self, count: usize, weight: f64, outputs: &[Output]) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        if self.rows != 0 && outputs.len() != self.outputs.len() {
            return Err("inconsistent target count");
        }
        let (rows, mass) = self.checked_totals(count, weight)?;
        if self.mass == 0. {
            // The incoming output may be a fresh observation from partial_fit_one.
            outputs.iter().try_for_each(Output::validate)?;
            self.outputs.clear();
            self.outputs.extend_from_slice(outputs);
        } else if weight > 0. {
            let fraction = weight / mass;
            if let ([a], [b]) = (self.outputs.as_mut_slice(), outputs) {
                a.try_merge(*b, fraction, self.mass, weight)?;
            } else {
                // Preflight every column before writing any, without a scratch vector.
                for (mut next, &b) in self.outputs.iter().copied().zip(outputs) {
                    next.merge::<true>(b, fraction, self.mass, weight);
                    next.validate()?;
                }
                for (a, &b) in self.outputs.iter_mut().zip(outputs) {
                    a.merge::<true>(b, fraction, self.mass, weight);
                }
            }
        }
        self.rows = rows;
        self.mass = mass;
        Ok(())
    }

    /// Compute each output independently. For a constant target `force_finite`
    /// maps the undefined perfect score to 1 and a nonzero numerator to 0.
    pub fn raw_values(&self, metric: RegressionMetric, force_finite: bool) -> Result<Vector> {
        use RegressionMetric::*;
        if self.mass == 0. {
            return Err("scores require positive sample mass");
        }
        if metric == R2 && self.rows < 2 {
            return Ok(Vector::from_elem(self.outputs.len(), f64::NAN));
        }
        let mut scores = Vector::zeros(self.outputs.len());
        let mass = Scaled::plain(self.mass);
        for (value, out) in scores.iter_mut().zip(&self.outputs) {
            *value = match metric {
                Mae => out.under.plus(out.over).ratio(mass),
                Pinball(q) if (0.0..=1.).contains(&q) => {
                    out.under.times(q).plus(out.over.times(1. - q)).ratio(mass)
                }
                Pinball(_) => return Err("expected a quantile in [0, 1]"),
                Mse => out.squared.ratio(mass),
                Rmse => out.squared.rms(self.mass),
                Mape => out.relative.ratio(mass),
                R2 | ExplainedVariance => {
                    let loss = if metric == R2 {
                        out.squared
                    } else {
                        out.error.scatter
                    };
                    let total = out.truth.scatter;
                    if total.is_zero() && force_finite {
                        f64::from(loss.is_zero())
                    } else {
                        1. - loss.ratio(total)
                    }
                }
            };
            if !value.is_finite() && (force_finite || !matches!(metric, R2 | ExplainedVariance)) {
                return Err("regression score overflow; rescale targets");
            }
        }
        Ok(scores)
    }

    /// Uniform mean. In particular, RMSE takes the square root *before*
    /// averaging over outputs.
    pub fn score(&self, metric: RegressionMetric) -> Result<f64> {
        self.average(metric, true, None)
    }

    pub fn average(
        &self,
        metric: RegressionMetric,
        force_finite: bool,
        output_weights: Option<&Vector>,
    ) -> Result<f64> {
        average_outputs(self.raw_values(metric, force_finite)?, output_weights)
    }

    pub fn variance_weighted(&self, metric: RegressionMetric, force_finite: bool) -> Result<f64> {
        if !matches!(
            metric,
            RegressionMetric::R2 | RegressionMetric::ExplainedVariance
        ) {
            return Err("variance weighting requires R2 or explained variance");
        }
        // Normalize before conversion to f64 even if *every* variance is tiny.
        let scale = self
            .outputs
            .iter()
            .map(|o| o.truth.scatter)
            .reduce(|a, b| if a.is_zero() || b.ratio(a) > 1. { b } else { a })
            .unwrap_or_default();
        if scale.is_zero() {
            return self.average(metric, force_finite, None);
        }
        let weights = Vector::from_iter(self.outputs.iter().map(|o| o.truth.scatter.ratio(scale)));
        self.average(metric, force_finite, Some(&weights))
    }
}

pub(super) fn average_outputs(values: Vector, weights: Option<&Vector>) -> Result<f64> {
    if let Some(w) = weights {
        let sum = w.sum();
        if w.len() != values.len() || !sum.is_finite() || sum <= 0. || w.iter().any(|v| *v < 0.) {
            return Err("expected nonnegative output weights with positive finite mass");
        }
        if w.iter().any(|&weight| weight != w[0]) {
            return Ok(values.dot(&(w / sum)));
        }
    }
    // Sum tiny equal scores before dividing. Only rescale if finite outputs
    // overflow their sum; leave undefined scores (NaN or -inf) alone.
    let mean = values.mean().unwrap();
    if mean.is_finite() || values.iter().any(|v| !v.is_finite()) {
        return Ok(mean);
    }
    let scale = values.iter().fold(0_f64, |m, v| m.max(v.abs()));
    let sum: f64 = values.iter().map(|v| v / scale).sum();
    Ok((sum / values.len() as f64) * scale)
}

pub fn r2_score(y: &Vector, predicted: &Vector) -> Result<f64> {
    RegressionStats::from_vectors(y, predicted)?.score(RegressionMetric::R2)
}
pub fn explained_variance_score(y: &Vector, predicted: &Vector) -> Result<f64> {
    RegressionStats::from_vectors(y, predicted)?.score(RegressionMetric::ExplainedVariance)
}
pub fn mean_absolute_percentage_error(y: &Vector, predicted: &Vector) -> Result<f64> {
    RegressionStats::from_vectors(y, predicted)?.score(RegressionMetric::Mape)
}
pub fn mean_pinball_loss(y: &Vector, predicted: &Vector, quantile: f64) -> Result<f64> {
    RegressionStats::from_vectors(y, predicted)?.score(RegressionMetric::Pinball(quantile))
}
