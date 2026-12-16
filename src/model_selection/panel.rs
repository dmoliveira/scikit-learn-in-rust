//! Hold out whole time intervals, optionally reserving the test entities too.
//! All clocks use the caller's common integer time unit. No sorting or implicit
//! row aggregation: every split indexes the supplied rows in their input order.
use super::Split;
use crate::{Result, mt19937::Mt19937};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PanelRow {
    pub id: usize,
    pub group: usize,
    /// Time at which this row's features become available.
    pub time: i64,
    /// First availability of the answer; `None` means still outstanding.
    pub label_time: Option<i64>,
}

/// The cohort is chosen in advance. The time interval is `[start, end)`.
#[derive(Clone, Copy, Debug)]
pub struct Window<'a> {
    pub start: i64,
    pub end: i64,
    pub groups: &'a [usize],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum History {
    /// Allow earlier, resolved observations of the same entities.
    Returning,
    /// Remove the entire test cohort from training.
    Unseen,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Exclusion {
    ReservedGroup,
    UnresolvedAtCutoff,
    OutsideTestCohort,
    AfterWindow,
}

/// Every excluded row is identified by its **original ID**, not its index.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PanelFold {
    pub cutoff: i64,
    pub split: Split,
    pub excluded: Vec<(usize, Exclusion)>,
}

/// Each fold fits once at the cutoff. A label arriving exactly then is too
/// late. Test labels need not be available at prediction time. Windows may
/// overlap; the same test row can be predicted from different fits.
pub fn panel_folds(
    rows: &[PanelRow],
    windows: &[Window<'_>],
    history: History,
) -> Result<Vec<PanelFold>> {
    if windows.is_empty() {
        return Err("expected at least one panel window");
    }
    let mut ids = BTreeSet::new();
    for row in rows {
        if !ids.insert(row.id) || row.label_time.is_some_and(|t| t < row.time) {
            return Err("expected unique row IDs and label times no earlier than features");
        }
    }
    windows
        .iter()
        .map(|window| {
            let cohort: BTreeSet<_> = window.groups.iter().copied().collect();
            if window.start >= window.end || cohort.is_empty() {
                return Err("expected a nonempty panel interval and test cohort");
            }
            let mut train = Vec::new();
            let mut test = Vec::new();
            let mut excluded = Vec::new();
            for (i, row) in rows.iter().enumerate() {
                let reserved = cohort.contains(&row.group);
                let reason = if row.time < window.start {
                    if reserved && history == History::Unseen {
                        Exclusion::ReservedGroup
                    } else if row.label_time.is_none_or(|t| t >= window.start) {
                        Exclusion::UnresolvedAtCutoff
                    } else {
                        train.push(i);
                        continue;
                    }
                } else if row.time >= window.end {
                    Exclusion::AfterWindow
                } else if !reserved {
                    Exclusion::OutsideTestCohort
                } else {
                    test.push(i);
                    continue;
                };
                excluded.push((row.id, reason));
            }
            if train.is_empty() || test.is_empty() {
                return Err("panel restrictions leave an empty training or test partition");
            }
            Ok(PanelFold {
                cutoff: window.start,
                split: Split { train, test },
                excluded,
            })
        })
        .collect()
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Prediction<T> {
    pub fold: usize,
    pub cutoff: i64,
    pub row_id: usize,
    pub prediction_time: i64,
    pub value: T,
}

/// Call `fit_predict` once per fold. It must return one value per test index,
/// in order, using features available at that row's prediction time. Do not
/// refit on answers inside the window. No averaging across repeated row IDs.
pub fn out_of_fold<T>(
    rows: &[PanelRow],
    windows: &[Window<'_>],
    history: History,
    mut fit_predict: impl FnMut(&Split) -> Result<Vec<T>>,
) -> Result<Vec<Prediction<T>>> {
    let mut predictions = Vec::new();
    for (fold, part) in panel_folds(rows, windows, history)?.into_iter().enumerate() {
        let values = fit_predict(&part.split)?;
        if values.len() != part.split.test.len() {
            return Err("expected one prediction per panel test row");
        }
        predictions.extend(
            part.split
                .test
                .into_iter()
                .zip(values)
                .map(|(i, value)| Prediction {
                    fold,
                    cutoff: part.cutoff,
                    row_id: rows[i].id,
                    prediction_time: rows[i].time,
                    value,
                }),
        );
    }
    Ok(predictions)
}

/// Exact small-panel diagnostic. `counts` maps class to `[test, total]`.
/// A nonempty `infeasible` lists classes missing the target in the closest
/// possible split, **not** a proof about each class in isolation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GroupBalance {
    pub split: Split,
    pub counts: BTreeMap<usize, [usize; 2]>,
    pub infeasible: Vec<usize>,
}

/// Reserve approximately `1 / parts` of every class by holding out whole
/// groups. Enumerate every nonempty proper subset of up to 16 groups, minimizing
/// `sum_class |test * parts - total|`. Seeded group order breaks ties. Run on
/// **development labels only**, never to choose a future temporal test set.
pub fn group_balance(
    groups: &[usize],
    y: &[usize],
    parts: usize,
    seed: u32,
) -> Result<GroupBalance> {
    if groups.len() != y.len() || parts < 2 || parts > groups.len() {
        return Err("expected aligned group and class IDs and 2 <= parts <= rows");
    }
    let mut by_group = BTreeMap::<usize, BTreeMap<usize, usize>>::new();
    let mut totals = BTreeMap::<usize, usize>::new();
    for (&group, &label) in groups.iter().zip(y) {
        *by_group.entry(group).or_default().entry(label).or_default() += 1;
        *totals.entry(label).or_default() += 1;
    }
    if !(2..=16).contains(&by_group.len()) {
        return Err("exact group diagnostic supports 2 to 16 distinct groups");
    }
    let mut ids: Vec<_> = by_group.keys().copied().collect();
    Mt19937::new(seed).shuffle(&mut ids);
    let mut best = u128::MAX;
    let mut reserved = BTreeSet::new();
    let mut counts = BTreeMap::new();
    for mask in 1..(1usize << ids.len()) - 1 {
        let selected = || {
            ids.iter()
                .enumerate()
                .filter_map(|(i, &id)| (mask & (1 << i) != 0).then_some(id))
        };
        let mut trial: BTreeMap<_, _> = totals.iter().map(|(&y, &n)| (y, [0, n])).collect();
        for id in selected() {
            for (&label, &n) in &by_group[&id] {
                trial.get_mut(&label).unwrap()[0] += n;
            }
        }
        let error = trial
            .values()
            .map(|&[test, total]| (test as u128 * parts as u128).abs_diff(total as u128))
            .sum();
        if error < best {
            best = error;
            reserved = selected().collect();
            counts = trial;
            if best == 0 {
                break;
            }
        }
    }
    let (test, train) = (0..groups.len()).partition(|&i| reserved.contains(&groups[i]));
    let infeasible = counts
        .iter()
        .filter_map(|(&label, &[n, total])| (n.checked_mul(parts) != Some(total)).then_some(label))
        .collect();
    Ok(GroupBalance {
        split: Split { train, test },
        counts,
        infeasible,
    })
}
