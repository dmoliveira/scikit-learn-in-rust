//! A pause updates the visible slope array in place in scikit-learn.
//! Intercepts are scalar outputs, so neither saved intercept moves during
//! the pause. Keep the other slope vector and the displaced scalar only.
use super::{LinearModel, Result, SgdOptions, SgdRate, State, Vector};

type Iterate<'a> = (&'a Vector, f64);

#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub(super) enum Saved {
    /// The start moved past the clock. The old mean will be used again.
    Deferred(LinearModel),
    /// Averaging was paused before the mean became visible.
    Standard {
        intercept: f64,
        mean: Option<LinearModel>,
    },
    /// Averaging was paused while predicting with the mean.
    Average {
        intercept: f64,
        standard: LinearModel,
    },
    /// Nonzero-norm PA-I rows seen before the first averaged iterate.
    /// Only needed after a skip, while `averaged` is still zero.
    Pa1Pending(usize),
}

impl State {
    pub(in crate::linear_model::stochastic) fn pending_pa(&self) -> Option<usize> {
        match self.saved.as_deref() {
            Some(Saved::Pa1Pending(active)) => Some(*active),
            _ => None,
        }
    }

    pub(super) fn standard(&self) -> Iterate<'_> {
        match self.saved.as_deref() {
            Some(Saved::Standard { intercept, .. }) => (&self.last.coef, *intercept),
            Some(Saved::Average { standard, .. }) => (&standard.coef, standard.intercept),
            _ => (&self.last.coef, self.last.intercept),
        }
    }

    pub(super) fn average(&self) -> Option<Iterate<'_>> {
        let mean = match self.saved.as_deref() {
            Some(Saved::Average { intercept, .. }) => return Some((&self.last.coef, *intercept)),
            Some(Saved::Standard { mean, .. }) => mean.as_ref()?,
            Some(Saved::Deferred(mean)) => mean,
            Some(Saved::Pa1Pending(_)) | None => self.mean.as_ref()?,
        };
        Some((&mean.coef, mean.intercept))
    }

    pub(super) fn continuation(
        &self,
        old: &SgdOptions,
        next: &SgdOptions,
    ) -> Result<Option<Box<Saved>>> {
        let pa = matches!(old.learning_rate, SgdRate::Pa1(_));
        if next.average.is_some() {
            if old.average.is_none() && self.saved.is_none() {
                return Err("enabling SGD averaging requires a fresh fit");
            }
            // Zero-norm PA-I rows do not advance the averaging clock.
            if pa != matches!(next.learning_rate, SgdRate::Pa1(_))
                || (pa && next.average != old.average)
            {
                return Err("cannot change the PA-I averaging clock");
            }
            return Ok(None);
        }
        if old.average.is_none() {
            return Ok(self.saved.clone());
        }
        if pa {
            return Ok(None);
        }
        let saved = if let Some(mean) = &self.mean {
            Saved::Average {
                intercept: mean.intercept,
                standard: self.last.clone(),
            }
        } else {
            Saved::Standard {
                intercept: self.last.intercept,
                mean: self.average().map(|(coef, intercept)| LinearModel {
                    coef: coef.clone(),
                    intercept,
                }),
            }
        };
        Ok(Some(Box::new(saved)))
    }

    #[cfg(feature = "serde")]
    pub(super) fn valid_saved(&self, cfg: SgdOptions, width: usize) -> bool {
        let Some(saved) = self.saved.as_deref() else {
            return true;
        };
        if self.mean.is_some() {
            return false;
        }
        if let Saved::Pa1Pending(active) = *saved {
            return matches!(cfg.learning_rate, SgdRate::Pa1(_))
                && active < self.seen
                && active.is_multiple_of(self.iterations)
                && cfg.average.is_some_and(|start| active < start);
        }
        if self.stop_reason != super::SolverStop::PartialFit || self.seen < 2 {
            return false;
        }
        let valid = |m: &LinearModel| {
            m.coef.len() == width && m.coef.iter().all(|x| x.is_finite()) && m.intercept.is_finite()
        };
        match saved {
            Saved::Deferred(m) => {
                cfg.average.is_some_and(|start| start > self.seen)
                    && !matches!(cfg.learning_rate, SgdRate::Pa1(_))
                    && valid(m)
            }
            Saved::Average {
                intercept,
                standard,
            } => cfg.average.is_none() && intercept.is_finite() && valid(standard),
            Saved::Standard { intercept, mean } => {
                cfg.average.is_none() && intercept.is_finite() && mean.as_ref().is_none_or(valid)
            }
            Saved::Pa1Pending(_) => unreachable!(),
        }
    }
}
