//! Check sparse histograms without allocating space for the gaps between codes.
use super::{BTreeMap, CategoricalModel, CategoricalNB, Vector};
use crate::naive_bayes::valid_class_counts;
use serde::{Deserialize, Deserializer, de::Error};

impl<'de> Deserialize<'de> for CategoricalModel {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(rename = "CategoricalModel", deny_unknown_fields)]
        struct Snapshot {
            config: CategoricalNB,
            labels: Vec<usize>,
            class_count: Vector,
            n_categories: Vec<usize>,
            batch_categories: Vec<usize>,
            counts: Vec<BTreeMap<usize, Vector>>,
            #[serde(default)]
            class_prior: Option<Vec<f64>>,
            #[serde(default)]
            weighted_rows: Option<usize>,
        }
        let Snapshot {
            config,
            labels,
            class_count,
            n_categories,
            batch_categories,
            counts,
            class_prior,
            weighted_rows,
        } = Snapshot::deserialize(d)?;
        super::super::check_prior(class_prior.as_deref(), labels.len())
            .map_err(D::Error::custom)?;
        let width = counts.len();
        let weighted = weighted_rows.is_some();
        if width == 0
            || n_categories.len() != width
            || batch_categories.len() != width
            || weighted_rows == Some(0)
            || !valid_class_counts(&labels, &class_count, weighted)
            || (config.alpha == 0. && class_count.iter().any(|&n| n == 0.))
        {
            return Err(D::Error::custom(
                "invalid categorical Bayes dimensions or classes",
            ));
        }
        let minima = config.initial_widths(width).map_err(D::Error::custom)?;
        let largest = class_count.iter().copied().fold(0., f64::max);
        let mut remaining = class_count.clone();
        for (j, bins) in counts.iter().enumerate() {
            let (batch, total) = (batch_categories[j], n_categories[j]);
            // A past minimum can outlive a change in settings. The most
            // recent width must be explained by its minimum or a seen code.
            if batch == 0
                || batch < minima[j]
                || batch > total
                || bins
                    .first_key_value()
                    .is_none_or(|(&code, _)| code >= batch)
                || (batch > minima[j] && !bins.contains_key(&(batch - 1)))
                || !(largest + config.alpha * total as f64).is_finite()
            {
                return Err(D::Error::custom("invalid categorical Bayes widths"));
            }
            remaining.assign(&class_count);
            for (&code, histogram) in bins {
                if code >= total
                    || code as f64 >= 2_f64.powi(53)
                    || histogram.len() != labels.len()
                    || (!weighted && !histogram.iter().any(|&v| v > 0.))
                {
                    return Err(D::Error::custom("invalid categorical Bayes bin"));
                }
                for ((left, &n), &mass) in remaining.iter_mut().zip(histogram).zip(&class_count) {
                    if !n.is_finite()
                        || n < 0.
                        || n > mass
                        || (!weighted && (n.fract() != 0. || n > *left))
                    {
                        return Err(D::Error::custom("invalid categorical Bayes count"));
                    }
                    *left -= n;
                }
            }
            // Each row contributes once per feature. Allow rounding in the
            // row and code reductions, but never an absolute error floor for
            // tiny classes or an unbounded allowance from a forged row count.
            let relative = weighted_rows.map_or(0., |n| {
                (2. * (n as f64 + bins.len() as f64) * f64::EPSILON).min(1e-6)
            });
            if remaining
                .iter()
                .zip(&class_count)
                .any(|(&left, &mass)| left.abs() > relative * mass)
            {
                return Err(D::Error::custom("inconsistent categorical Bayes totals"));
            }
        }
        Ok(Self {
            config,
            labels,
            class_count,
            n_categories,
            batch_categories,
            counts,
            class_prior,
            weighted_rows,
        })
    }
}
