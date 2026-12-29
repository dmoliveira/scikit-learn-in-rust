//! Validate one-class and one-vs-rest snapshots before exposing a fitted model.
use super::{
    SGDClassifier, SGDOneClassSVM, SgdClassWeight, SgdClassifierFit, SgdLoss, SgdOptions,
    SgdOutlierFit, SgdRate, SolverStop, State, valid_class_weights,
};
use serde::{Deserialize, Deserializer, de::Error};

impl<'de> Deserialize<'de> for SgdOutlierFit {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(rename = "SgdOutlierFit", deny_unknown_fields)]
        struct Snapshot {
            config: SGDOneClassSVM,
            state: State,
        }
        let Snapshot { config, state } = Snapshot::deserialize(d)?;
        let options = config.solver_options().map_err(D::Error::custom)?;
        // A zero offset means a unit intercept in the shared hinge solver.
        if options != config.options || !state.valid_snapshot(options, state.model().coef.len(), 1.)
        {
            return Err(D::Error::custom("invalid fitted one-class SGD state"));
        }
        Ok(Self { config, state })
    }
}

pub(super) fn weights<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<f64>, D::Error> {
    let weights = Vec::deserialize(d)?;
    if !valid_class_weights(&weights) {
        return Err(D::Error::custom("invalid SGD class weights"));
    }
    Ok(weights)
}

impl<'de> Deserialize<'de> for SGDClassifier {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(rename = "SGDClassifier", deny_unknown_fields)]
        struct Config {
            loss: SgdLoss,
            class_weight: SgdClassWeight,
            options: SgdOptions,
        }
        let Config {
            loss,
            class_weight,
            options,
        } = Config::deserialize(d)?;
        options.validate(loss, true).map_err(D::Error::custom)?;
        Ok(Self {
            loss,
            class_weight,
            options,
        })
    }
}

impl<'de> Deserialize<'de> for SgdClassifierFit {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(rename = "SgdClassifierFit", deny_unknown_fields)]
        struct Snapshot {
            config: SGDClassifier,
            classes: Vec<usize>,
            states: Vec<State>,
            fit_rows: usize,
            #[serde(default)]
            fit_limits: Option<(usize, usize)>,
        }
        let Snapshot {
            config,
            classes,
            states,
            fit_rows,
            fit_limits,
        } = Snapshot::deserialize(d)?;
        let k = classes.len();
        if k < 2
            || classes.windows(2).any(|pair| pair[0] >= pair[1])
            || states.len() != if k == 2 { 1 } else { k }
            || matches!(&config.class_weight, SgdClassWeight::Values(v) if v.len() != k)
        {
            return Err(D::Error::custom("invalid SGD class layout"));
        }
        let width = states[0].model().coef.len();
        let partial = states[0].stop_reason == SolverStop::PartialFit;
        if (partial && matches!(config.class_weight, SgdClassWeight::Balanced))
            || states.iter().any(|s| {
                (s.stop_reason == SolverStop::PartialFit) != partial
                    || !s.valid_snapshot(config.options, width, 0.)
            })
            || !compatible_clocks(&states, k, config.options, partial, fit_rows, fit_limits)
        {
            return Err(D::Error::custom("invalid fitted SGD classifier state"));
        }
        Ok(Self {
            config,
            classes,
            states,
            fit_rows,
            fit_limits,
        })
    }
}

// The first epoch establishes the best objective. Adaptive learning rates
// spend a full patience interval on each reduction before they can stop.
fn earliest_stop(cfg: SgdOptions) -> usize {
    let mut epochs = 1usize.saturating_add(cfg.n_iter_no_change);
    if let SgdRate::Adaptive(mut rate) = cfg.learning_rate {
        while rate > 1e-6 {
            epochs = epochs.saturating_add(cfg.n_iter_no_change);
            rate /= 5.;
        }
    }
    epochs
}

pub(super) fn limits(cfg: SgdOptions) -> (usize, usize) {
    let earliest = if cfg.tol.is_none() {
        cfg.max_iter
    } else {
        earliest_stop(cfg).min(cfg.max_iter)
    };
    (earliest, cfg.max_iter)
}

fn compatible_clocks(
    states: &[State],
    k: usize,
    cfg: SgdOptions,
    partial: bool,
    rows: usize,
    historical: Option<(usize, usize)>,
) -> bool {
    if historical.is_some() && (!partial || rows == 0) {
        return false;
    }
    if rows == 0 {
        let first = &states[0];
        return partial
            && states.iter().all(|s| {
                s.seen == first.seen
                    && s.averaged == first.averaged
                    && s.pending_pa() == first.pending_pa()
            });
    }
    let (first, last) = historical.unwrap_or_else(|| limits(cfg));
    if rows < k || first == 0 || first > last || last.checked_mul(rows).is_none() {
        return false;
    }
    if partial {
        return continued_fit(states, rows, first, last, cfg.average);
    }

    // Early stopping is independent per class, but each epoch visits the
    // same training rows. A full fit discovers all its classes in those rows.
    let earliest = earliest_stop(cfg);
    if states.iter().any(|s| {
        s.seen / s.iterations != rows
            || (s.stop_reason == SolverStop::Converged && s.iterations < earliest)
    }) {
        return false;
    }
    // PA-I skips zero-norm rows in every class, regardless of shuffle order.
    // The delayed start can span several epochs. Check the pre-start
    // clock as well as the visible mean when that clock was saved.
    if let Some(active) = states
        .iter()
        .find_map(|s| s.pending_pa().map(|n| n / s.iterations))
    {
        let before = cfg.average.unwrap() - 1;
        return states.iter().all(|s| {
            let updates = active * s.iterations;
            if updates > before {
                s.averaged == updates - before
            } else {
                s.pending_pa() == Some(updates)
            }
        });
    }
    // Older records only identify non-skipped rows once averaging starts.
    if let (SgdRate::Pa1(_), Some(start), Some(s)) = (
        cfg.learning_rate,
        cfg.average,
        states.iter().find(|s| s.averaged > 0),
    ) {
        let before = start - 1;
        let updates = s.averaged + before;
        let active = updates / s.iterations;
        return states
            .iter()
            .all(|s| s.averaged == (active * s.iterations).saturating_sub(before));
    }
    true
}

// A partial_fit following an early-stopped fit resets iterations to one
// but adds the same positive number of rows to every previous sample clock.
// Thus seen[j] = rows * epochs[j] + online, with a common original row count.
fn continued_fit(
    states: &[State],
    rows: usize,
    earliest: usize,
    latest: usize,
    average: Option<usize>,
) -> bool {
    // Once we have a pre-start PA-I clock, compare eligible row counts
    // even if only some classes have crossed the averaging threshold.
    let pending = states.iter().any(|s| s.pending_pa().is_some());
    let mut clocks: Vec<_> = states
        .iter()
        .map(|s| {
            let updates = if !pending {
                s.averaged
            } else if s.averaged > 0 {
                s.averaged + (average.unwrap() - 1)
            } else {
                s.pending_pa().unwrap_or(s.seen)
            };
            (s.seen, updates)
        })
        .collect();
    clocks.sort_unstable();
    let first = clocks[0].0;
    let span = clocks.last().unwrap().0 - first;
    if first <= rows * earliest || span > rows * (latest - earliest) {
        return false;
    }
    // Test the recorded epoch size directly. Never enumerate possible row
    // counts or epoch counts from a file, even for very large clocks.
    clocks.windows(2).all(|pair| {
        let (a, u) = pair[0];
        let (b, v) = pair[1];
        // Skips can reduce an average-count gap, never reverse or widen it.
        (b - a).is_multiple_of(rows) && v >= u && v - u <= b - a
    })
}
