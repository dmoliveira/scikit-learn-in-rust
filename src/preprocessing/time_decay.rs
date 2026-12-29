//! Causal smoothing of irregularly spaced measurements, independently by entity.
use crate::{Matrix, Result, Vector};
use std::collections::BTreeMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReadingTime {
    /// The current feature is available. Initialize at the first reading.
    Current,
    /// Return the previous smoothed reading, or NaN on a cold start.
    Previous,
}

/// Store the last timestamp and one smoothed value per feature and entity.
/// Construct a fresh instance for each independent fold. For returning
/// entities, explicitly feed the allowed history before the test rows.
/// Targets and label availability play no part in the update.
#[derive(Clone, Debug)]
pub struct GroupTimeDecay {
    half_life: f64,
    timing: ReadingTime,
    state: BTreeMap<usize, (i64, Vector)>,
}

impl GroupTimeDecay {
    /// `half_life` is measured in the same units as the integer timestamps.
    pub fn new(half_life: f64, timing: ReadingTime) -> Result<Self> {
        if !half_life.is_finite() || half_life <= 0. {
            return Err("expected a positive finite half-life");
        }
        Ok(Self {
            half_life,
            timing,
            state: BTreeMap::new(),
        })
    }

    /// Process one arrival. Times must increase strictly within each key.
    /// Missing and infinite measurements are rejected without advancing the
    /// clock. Omit a missing event to let the gap accrue to the next reading.
    pub fn update(&mut self, group: usize, time: i64, values: &[f64]) -> Result<Vector> {
        if values.is_empty()
            || self
                .state
                .first_key_value()
                .is_some_and(|(_, (_, v))| v.len() != values.len())
            || values.iter().any(|v| !v.is_finite())
        {
            return Err("expected a consistent, nonempty row of finite measurements");
        }
        let next = if let Some((last, previous)) = self.state.get(&group) {
            if time <= *last {
                return Err("times must increase strictly within each group");
            }
            let gap = time.abs_diff(*last) as f64 / self.half_life;
            if gap > 1022. {
                // Multiplying by a subnormal (or zero) retention factor
                // discards bits even when the retained reading is normal.
                // At this scale the gain rounds to one. Apply the power of
                // two to the reading last, including for opposite signs.
                let shift = gap.min(2099.) as i32;
                let fraction = (f64::from(shift) - gap).exp2();
                Vector::from_iter(
                    previous
                        .iter()
                        .zip(values)
                        .map(|(&old, &v)| v + libm::scalbn(old * fraction, -shift)),
                )
            } else {
                let keep = (-gap).exp2();
                // Avoid cancellation when the gap is small relative to a half-life.
                let gain = -(-std::f64::consts::LN_2 * gap).exp_m1();
                Vector::from_iter(previous.iter().zip(values).map(|(&old, &v)| {
                    if old.is_sign_negative() == v.is_sign_negative() {
                        if gap <= 1. {
                            old + gain * (v - old)
                        } else {
                            v + keep * (old - v)
                        }
                    } else {
                        keep * old + gain * v
                    }
                }))
            }
        } else {
            Vector::from_vec(values.to_vec())
        };
        let output = match self.timing {
            ReadingTime::Current => next.clone(),
            ReadingTime::Previous => self.state.get(&group).map_or_else(
                || Vector::from_elem(values.len(), f64::NAN),
                |(_, v)| v.clone(),
            ),
        };
        self.state.insert(group, (time, next));
        Ok(output)
    }
}

/// Smooth observations independently by key in time order, returning rows
/// in their original positions. Each gap `dt` retains `2^(-dt/half_life)`
/// of the last smoothed value. Duplicate times within a key are errors.
/// Equal times across keys are allowed. Each call starts with empty history.
pub fn group_time_decay(
    groups: &[usize],
    times: &[i64],
    values: &Matrix,
    half_life: f64,
    timing: ReadingTime,
) -> Result<Matrix> {
    if values.is_empty() || groups.len() != values.nrows() || times.len() != groups.len() {
        return Err("expected one group and timestamp per nonempty measurement row");
    }
    let mut filter = GroupTimeDecay::new(half_life, timing)?;
    let mut order: Vec<_> = (0..groups.len()).collect();
    order.sort_unstable_by_key(|&i| (groups[i], times[i]));
    let mut output = Matrix::zeros(values.dim());
    for i in order {
        let row = values.row(i);
        let row = row.as_standard_layout();
        let smoothed = filter.update(groups[i], times[i], row.as_slice().unwrap())?;
        output.row_mut(i).assign(&smoothed);
    }
    Ok(output)
}
