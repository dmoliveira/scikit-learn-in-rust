//! Power-zero D² is a ratio: neither mean square has to fit in `f64`.
use super::{Sum, Targets, Vector};

impl Targets<'_> {
    pub(super) fn squared_score(&self, predicted: &Vector) -> f64 {
        if self.y.len() < 2 {
            return f64::NAN;
        }
        let mean = self.mean();
        let (mut loss, mut baseline, mut residual) = (0., 0., 0.);
        let mut constant = true;
        // Accumulate both half-losses in one pass over the active rows.
        for i in 0..self.y.len() {
            let raw = self.raw_weight(i);
            if raw == 0. {
                continue;
            }
            let w = raw / self.mass;
            if w > 0. {
                let y = self.y[i];
                constant &= y == mean;
                loss += self.weighted_half(raw, y, predicted[i], 0.);
                baseline += self.weighted_half(raw, y, mean, 0.);
                residual += w * (y - mean);
            }
        }
        // A positive loss on constant targets is conclusive, even with
        // only one active row. A zero loss could still be an underflow.
        if constant && loss > 0. {
            return f64::NEG_INFINITY;
        }
        // The excess squared error of a rounded mean is the square of
        // the mean residual. Retry if that can move the baseline by an ulp.
        if !loss.is_finite()
            || !baseline.is_finite()
            || baseline < f64::MIN_POSITIVE * self.y.len() as f64
            || residual * residual > f64::EPSILON * baseline
        {
            return self.rescaled_score(predicted);
        }
        1. - loss / baseline
    }

    #[cold]
    fn rescaled_score(&self, predicted: &Vector) -> f64 {
        // Keep the original zero mask. Amplify both sums equally to
        // retain all significant bits of a nonzero subnormal weight.
        let rows = || {
            (0..self.y.len()).filter_map(|i| {
                let raw = self.raw_weight(i);
                if raw == 0. {
                    return None;
                }
                let w = raw / self.mass;
                if w == 0. {
                    return None;
                }
                let boost = 2_f64.powi(128);
                let weight = if w.is_subnormal() {
                    raw * boost / self.mass
                } else {
                    w * boost
                };
                Some((self.y[i], predicted[i], weight))
            })
        };

        // Center on an observed target with maximal weight. This keeps
        // the offset small even with a distant, very light first row.
        let (mut origin, mut largest) = (0., 0.);
        let (mut lo, mut hi, mut error) = (f64::MAX, -f64::MAX, 0_f64);
        for (y, mu, w) in rows() {
            if w > largest {
                (origin, largest) = (y, w);
            }
            lo = lo.min(y);
            hi = hi.max(y);
            error = error.max((y - mu).abs());
        }
        if lo == hi {
            return if error == 0. {
                f64::NAN
            } else {
                f64::NEG_INFINITY
            };
        }
        // Keep 64 extra bits of exponent range for a small spread next
        // to a huge, lightly weighted prediction error. Scaling the
        // largest difference to one can make the spread subnormal.
        let span = (hi - lo).max(error).min(f64::MAX);
        let unit = (span * 2_f64.powi(-64)).max(f64::from_bits(1));
        let difference = |a: f64, b: f64| {
            let d = a - b;
            if d.is_finite() {
                d / unit
            } else {
                a / unit - b / unit
            }
        };
        let scaled = || rows().map(|(y, mu, w)| (difference(y, origin), difference(y, mu), w));
        let (mut offset, mut mass) = (Sum::default(), Sum::default());
        let mut peak = 0_f64;
        for (y, d, w) in scaled() {
            offset.add(w * y);
            mass.add(w);
            let span = y.abs().max(d.abs());
            peak = peak.max(w * span * span);
        }
        let center = offset.total() / mass.total();
        // The biggest difference can have the smallest weight. Put the
        // largest weighted square near 2^128 so even a denominator 2^1024
        // times smaller stays normal. Both scale factors cancel in D².
        let scale = 2_f64.powi(64) / peak.sqrt();
        let (mut loss, mut baseline) = (Sum::default(), Sum::default());
        for (y, d, w) in scaled() {
            let d = d * scale;
            let b = (y - center) * scale;
            loss.add(w * d * d);
            baseline.add(w * b * b);
        }
        1. - loss.total() / baseline.total()
    }
}
