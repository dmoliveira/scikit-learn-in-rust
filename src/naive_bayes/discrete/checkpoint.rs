//! Restore the sufficient statistics before deriving any prediction tables.
use super::{DiscreteModel, DiscreteOptions, Likelihood, Matrix, Vector};
use crate::naive_bayes::valid_class_counts;
use serde::{Deserialize, Deserializer, de::Error};

impl<'de> Deserialize<'de> for DiscreteOptions {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(rename = "DiscreteOptions", deny_unknown_fields)]
        struct Settings {
            kind: Likelihood,
            alpha: f64,
            fit_prior: bool,
        }
        let Settings {
            kind,
            alpha,
            fit_prior,
        } = Settings::deserialize(d)?;
        super::super::check_alpha(alpha).map_err(D::Error::custom)?;
        if matches!(kind, Likelihood::Binary(Some(t)) if !t.is_finite()) {
            return Err(D::Error::custom("invalid discrete Bayes settings"));
        }
        Ok(Self {
            kind,
            alpha,
            fit_prior,
        })
    }
}

impl<'de> Deserialize<'de> for DiscreteModel {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(rename = "DiscreteModel", deny_unknown_fields)]
        struct Snapshot {
            options: DiscreteOptions,
            labels: Vec<usize>,
            class_count: Vector,
            feature_count: Matrix,
            #[serde(default)]
            class_prior: Option<Vec<f64>>,
            #[serde(default)]
            weighted: bool,
        }
        let Snapshot {
            options,
            labels,
            class_count,
            feature_count,
            class_prior,
            weighted,
        } = Snapshot::deserialize(d)?;
        if !valid_class_counts(&labels, &class_count, weighted)
            || feature_count.nrows() != labels.len()
            || feature_count.ncols() == 0
        {
            return Err(D::Error::custom(
                "invalid discrete Bayes dimensions or classes",
            ));
        }
        let binary = matches!(options.kind, Likelihood::Binary(_));
        for (&n, row) in class_count.iter().zip(feature_count.rows()) {
            // Fractional counts, even greater than the number of rows,
            // are valid for multinomial and complement likelihoods.
            if row.iter().any(|&v| {
                !v.is_finite()
                    || v < 0.
                    || (n == 0. && v != 0.)
                    || (binary && (v > n || (!weighted && v.fract() != 0.)))
            }) {
                return Err(D::Error::custom("invalid discrete Bayes feature counts"));
            }
        }
        super::super::check_prior(class_prior.as_deref(), labels.len())
            .map_err(D::Error::custom)?;
        Self::from_counts(
            options,
            labels,
            class_count,
            feature_count,
            class_prior,
            weighted,
            None,
        )
        .map_err(D::Error::custom)
    }
}
