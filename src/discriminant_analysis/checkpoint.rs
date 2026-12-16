use super::{Discriminant, LinearRule, Rule};
use crate::{Matrix, Vector, check};
use serde::{Deserialize, Deserializer, de::Error};

fn valid_projection(rule: &LinearRule, k: usize, p: usize) -> bool {
    let count = rule.n_components;
    if !(1..=p.min(k - 1)).contains(&count) {
        return false;
    }
    // Least squares has a covariance but no transform. SVD can have
    // fewer axes than requested, including a valid p-by-zero matrix.
    let (axes, ratios) = match (&rule.scalings, &rule.explained_variance_ratio) {
        (None, None) => return rule.covariance.is_some() && rule.xbar.is_none(),
        (Some(axes), Some(ratios)) => (axes, ratios),
        _ => return false,
    };
    let rank = axes.ncols();
    if axes.nrows() != p || axes.iter().chain(ratios).any(|v| !v.is_finite()) {
        return false;
    }
    match &rule.xbar {
        Some(center) => {
            center.len() == p
                && center.iter().all(|v| v.is_finite())
                && rank <= p.min(k)
                && (rank.min(count).max(1)..=count).contains(&ratios.len())
        }
        None => rule.covariance.is_some() && rank == p && ratios.len() == count,
    }
}

impl<'de> Deserialize<'de> for Discriminant {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(rename = "Discriminant", deny_unknown_fields)]
        struct State {
            classes: Vec<usize>,
            priors: Vector,
            #[serde(deserialize_with = "crate::matrix_state::read")]
            means: Matrix,
            rule: Rule,
        }
        let State {
            classes,
            priors,
            means,
            rule,
        } = State::deserialize(d)?;
        let (k, p) = means.dim();
        check(&means, p).map_err(D::Error::custom)?;
        if k < 2
            || classes.len() != k
            || !classes.is_sorted_by(|a, b| a < b)
            || priors.len() != k
            || priors.iter().any(|&v| !v.is_finite() || v < 0.)
            || (priors.sum() - 1.).abs() > 1e-10
        {
            return Err(D::Error::custom("invalid discriminant classes or priors"));
        }
        let square = |m: &Matrix| m.dim() == (p, p) && m.iter().all(|v| v.is_finite());
        match &rule {
            Rule::Linear(r) => {
                let scores = if k == 2 { 1 } else { k };
                // A zero prior gives -∞, except when subtracting the first
                // class's log prior in binary log odds.
                let valid_bias = |(i, &b): (usize, &f64)| {
                    if k == 2 && priors[0] == 0. {
                        b == f64::INFINITY
                    } else if priors[if k == 2 { 1 } else { i }] == 0. {
                        b == f64::NEG_INFINITY
                    } else {
                        b.is_finite()
                    }
                };
                if r.coef.dim() != (scores, p)
                    || r.coef.iter().any(|v| !v.is_finite())
                    || r.intercept.len() != scores
                    || !r.intercept.iter().enumerate().all(valid_bias)
                    || !valid_projection(r, k, p)
                    || r.covariance.as_ref().is_some_and(|m| !square(m))
                {
                    return Err(D::Error::custom("invalid linear discriminant state"));
                }
            }
            Rule::Quadratic(shapes) => {
                if shapes.len() != k
                    || shapes.iter().any(|s| {
                        !square(&s.rotation)
                            || s.scaling.len() != p
                            || s.scaling.iter().any(|&v| !v.is_finite() || v <= 0.)
                            || !s.logdet.is_finite()
                            || s.covariance.is_some() != shapes[0].covariance.is_some()
                            || s.covariance.as_ref().is_some_and(|m| !square(m))
                    })
                {
                    return Err(D::Error::custom("invalid quadratic discriminant state"));
                }
            }
        }
        Ok(Self {
            classes,
            priors,
            means,
            rule,
        })
    }
}
