//! The two medians give one projection. How often did the measured
//! pairs agree with it? How stable is the first batch across blocks?
use super::{Engine, check, ratios};
use crate::profile_summary::median_in_place;
use anyhow::{Result, ensure};
use serde_json::Value;

#[derive(Clone, Copy)]
struct Cost {
    gap: f64,
    saved: f64,
}

impl Cost {
    // Solve gap − batches * saved ≤ 0 for nonnegative integer batches.
    // Infinity sorts after every finite recovery, including in the tails.
    fn first(self) -> f64 {
        if self.gap <= 0. {
            0.
        } else if self.saved <= 0. {
            f64::INFINITY
        } else {
            (self.gap / self.saved).ceil()
        }
    }

    fn range(self) -> String {
        if self.gap <= 0. && self.saved < 0. {
            // A cheaper fit can lose its advantage on later predictions.
            format!("≤ {:.0}", (self.gap / self.saved).floor().abs())
        } else if self.gap <= 0. {
            "all".into()
        } else if self.saved <= 0. {
            "never".into()
        } else {
            format!("≥ {:.0}", self.first())
        }
    }
}

pub(super) fn describe(
    native: &Engine,
    other: &Engine,
    s: &Value,
    balanced: bool,
) -> Result<String> {
    let n = native.fit.len();
    let costs: Vec<_> = (0..n)
        .map(|i| Cost {
            gap: native.fit[i][0] - other.fit[i][0],
            saved: other.predict[i][0] - native.predict[i][0],
        })
        .collect();
    let mut scratch = vec![0.; n];
    let mut project = |sample: &[Cost]| {
        for (slot, c) in scratch.iter_mut().zip(sample) {
            *slot = c.gap;
        }
        let gap = median_in_place(&mut scratch);
        for (slot, c) in scratch.iter_mut().zip(sample) {
            *slot = c.saved;
        }
        Cost {
            gap,
            saved: median_in_place(&mut scratch),
        }
    };
    let cost = project(&costs);
    let Cost { gap, saved } = cost;
    check(&s["native_extra_fit_ms"], gap, "paired fit cost")?;
    check(&s["saved_per_batch_ms"], saved, "paired savings")?;
    let first = cost.first();
    let (expected, agree) = if gap > 0. && saved <= 0. {
        (Value::Null, "—".into())
    } else {
        ensure!(first < 2_f64.powi(53), "batch count out of range");
        let count = costs.iter().filter(|c| c.gap <= first * c.saved).count();
        (Value::from(first as u64), format!("{count} / {n}"))
    };
    ensure!(
        s.get("recover_batches") == Some(&expected),
        "inconsistent recovery count"
    );
    let uncertainty = if balanced {
        let mut draws = ratios::resamples(&costs, |sample| project(sample).first());
        draws.sort_unstable_by(f64::total_cmp);
        let total = draws.len();
        let never = total - draws.partition_point(|v| v.is_finite());
        // Discrete ranks: drop 2.5% at each end, never interpolate a
        // fractional batch or discard draws with no recovery.
        let cut = total / 40;
        let label = |v: f64| {
            if v.is_finite() {
                format!("{v:.0}")
            } else {
                "never".into()
            }
        };
        format!(
            "[{}, {}] | {never} / {total}",
            label(draws[cut]),
            label(draws[total - 1 - cut])
        )
    } else {
        "— | —".into()
    };
    Ok(format!(
        "{gap:+.6} | {saved:+.6} | {} | {agree} | {uncertainty}",
        cost.range()
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_advantage_can_end_before_the_first_prediction() {
        let range = |gap, saved| Cost { gap, saved }.range();
        assert_eq!(range(-1., -0.5), "≤ 2");
        assert_eq!(range(0., -1.), "≤ 0");
        assert_eq!(range(1., 0.), "never");
        assert_eq!(range(0., 0.), "all");
    }
}
