//! Validate the two feature spaces before replaying a saved chain.
//! Indicators refer to input columns, steps to the post-imputation columns.
use super::{ChainedImputation, Imputation, ImputationStep, MissingIndicator};
use serde::{Deserialize, Deserializer, Serialize, Serializer, de::Error};

pub(super) fn limit<S: Serializer>(value: &f64, s: S) -> Result<S::Ok, S::Error> {
    value.is_finite().then_some(*value).serialize(s)
}

impl<'de> Deserialize<'de> for ChainedImputation {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(rename = "ChainedImputation", deny_unknown_fields)]
        struct Snapshot {
            #[serde(deserialize_with = "Option::deserialize")]
            min_value: Option<f64>,
            #[serde(deserialize_with = "Option::deserialize")]
            max_value: Option<f64>,
            initial: Imputation,
            empty: Vec<bool>,
            #[serde(default)]
            empty_fill: Option<f64>,
            #[serde(deserialize_with = "Option::deserialize")]
            indicators: Option<MissingIndicator>,
            sequence: Vec<ImputationStep>,
            n_iter: usize,
            converged: bool,
        }
        let s = Snapshot::deserialize(d)?;
        if s.min_value
            .into_iter()
            .chain(s.max_value)
            .any(|v| !v.is_finite())
        {
            return Err(D::Error::custom("invalid imputation bounds"));
        }
        let fit = Self {
            min_value: s.min_value.unwrap_or(f64::NEG_INFINITY),
            max_value: s.max_value.unwrap_or(f64::INFINITY),
            initial: s.initial,
            empty: s.empty,
            empty_fill: s.empty_fill,
            indicators: s.indicators,
            sequence: s.sequence,
            n_iter: s.n_iter,
            converged: s.converged,
        };
        fit.validate_layout().map_err(D::Error::custom)?;
        Ok(fit)
    }
}

impl ChainedImputation {
    fn validate_layout(&self) -> crate::Result<()> {
        let p = self.retained_features().len();
        let stats = self.initial_statistics();
        if self.min_value >= self.max_value || self.empty.len() != p {
            return Err("invalid imputation bounds or empty columns");
        }
        // Empty training columns are either all dropped, or kept with
        // fixed fills. They always count as missing for indicators.
        let flags = self.indicators.as_ref();
        // The chain appends flags after replay, never during the initial fill.
        if self.initial.indicator().is_some()
            || flags.is_some_and(|f| {
                f.width != stats.len() || f.error_on_new || f.marker != self.initial.marker
            })
        {
            return Err("inconsistent indicator schema");
        }
        if self.empty.contains(&true) && p != stats.len() {
            return Err("cannot both keep and drop empty features");
        }
        // Only a constant strategy can supply a nonzero empty fill, and
        // then it must also be the initial statistic of every other column.
        if let Some(fill) = self.empty_fill
            && (!fill.is_finite()
                || !self.empty.contains(&true)
                || stats.iter().any(|&v| v != fill))
        {
            return Err("inconsistent constant imputation fill");
        }
        for (j, &v) in stats.iter().enumerate() {
            let fixed = p == stats.len() && self.empty[j];
            if (fixed && v != self.empty_fill.unwrap_or(0.))
                || ((fixed || v.is_nan())
                    && flags.is_some_and(|f| f.columns.binary_search(&j).is_err()))
            {
                return Err("inconsistent empty training feature");
            }
        }
        if self.n_iter == 0 {
            return if self.sequence.is_empty() && !self.converged {
                Ok(())
            } else {
                Err("unexpected steps before the first round")
            };
        }
        if p <= 1 || !self.sequence.len().is_multiple_of(self.n_iter) {
            return Err("invalid imputation rounds");
        }
        let per_round = self.sequence.len() / self.n_iter;
        let mut visits = vec![0; p];
        let mut seen = vec![0; p];
        for (i, step) in self.sequence.iter().enumerate() {
            // Each round visits the same target set once, possibly shuffled.
            let j = step.feature;
            if j >= p
                || visits[j] != i / per_round
                || step.predictors.is_empty()
                || step.predictors.len() != self.sequence[0].predictors.len()
            {
                return Err("inconsistent imputation sequence");
            }
            visits[j] += 1;
            step.check_model()?;
            for &k in &step.predictors {
                if k >= p || k == j || seen[k] == i + 1 {
                    return Err("invalid imputation predictors");
                }
                seen[k] = i + 1;
            }
        }
        // With skip_complete, even a nonzero number of rounds can be
        // empty. If present, indicators tell us exactly which targets
        // needed a predictor, excluding fixed or dropped columns.
        if per_round < p {
            for (j, &col) in self.retained_features().iter().enumerate() {
                let active = visits[j] != 0;
                if self.empty[j] {
                    if active {
                        return Err("unexpected predictor for a fixed column");
                    }
                } else if flags.is_some_and(|f| f.columns.binary_search(&col).is_ok() != active) {
                    return Err("imputation targets disagree with indicators");
                }
            }
        }
        Ok(())
    }
}
