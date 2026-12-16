use super::{CovarianceStats, FittedCovariance, Precision};
use crate::{Matrix, Vector, check};
use serde::{Deserialize, Deserializer, de::Error};

impl<'de> Deserialize<'de> for CovarianceStats {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(rename = "CovarianceStats", deny_unknown_fields)]
        struct State {
            count: usize,
            centered: bool,
            mean: Vector,
            #[serde(deserialize_with = "crate::matrix_state::read")]
            scatter: Matrix,
            #[serde(with = "crate::float_bits::vector")]
            third: Vector,
            #[serde(with = "crate::float_bits")]
            fourth: f64,
        }
        let s = State::deserialize(d)?;
        let p = s.mean.len();
        check(&s.scatter, p).map_err(D::Error::custom)?;
        if s.count == 0
            || s.scatter.nrows() != p
            || s.third.len() != p
            // The sum of fourth powers cannot be negative. Overflow in
            // these unused moments is possible for an empirical fit.
            || s.fourth < 0.
            || s.mean
                .iter()
                .any(|&v| !v.is_finite() || (s.centered && v != 0.))
            || s.scatter.diag().iter().any(|&v| v < 0.)
        {
            return Err(D::Error::custom("invalid covariance moments"));
        }
        Ok(Self {
            count: s.count,
            centered: s.centered,
            mean: s.mean,
            scatter: s.scatter,
            third: s.third,
            fourth: s.fourth,
        })
    }
}

impl<'de> Deserialize<'de> for FittedCovariance {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(rename = "FittedCovariance", deny_unknown_fields)]
        struct State {
            location: Vector,
            #[serde(deserialize_with = "crate::matrix_state::read")]
            covariance: Matrix,
            shrinkage: f64,
            precision: Option<Precision>,
        }
        let State {
            location,
            covariance,
            shrinkage,
            precision,
        } = State::deserialize(d)?;
        let p = location.len();
        check(&covariance, p).map_err(D::Error::custom)?;
        if covariance.nrows() != p
            || location.iter().any(|v| !v.is_finite())
            || !(0.0..=1.).contains(&shrinkage)
        {
            return Err(D::Error::custom("invalid covariance estimate"));
        }
        // A graphical fit retains its own precision; recomputing the inverse
        // would change the score. Singular empirical fits have logdet = -∞.
        if let Some(prec) = &precision {
            check(&prec.matrix, p).map_err(D::Error::custom)?;
            if prec.matrix.nrows() != p || prec.logdet.is_nan() || prec.logdet == f64::INFINITY {
                return Err(D::Error::custom("invalid covariance precision"));
            }
        }
        Ok(Self {
            location,
            covariance,
            shrinkage,
            precision,
        })
    }
}
