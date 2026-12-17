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

struct Plan {
    start: i64,
    end: i64,
    cohort: BTreeSet<usize>,
    history: History,
}

enum Assignment {
    Train,
    Test,
    Excluded(Exclusion),
}

impl Plan {
    fn assign(&self, row: &PanelRow) -> Assignment {
        if row.time < self.start {
            if self.history == History::Unseen && self.cohort.contains(&row.group) {
                Assignment::Excluded(Exclusion::ReservedGroup)
            } else if row.label_time.is_none_or(|t| t >= self.start) {
                Assignment::Excluded(Exclusion::UnresolvedAtCutoff)
            } else {
                Assignment::Train
            }
        } else if row.time >= self.end {
            Assignment::Excluded(Exclusion::AfterWindow)
        } else if self.cohort.contains(&row.group) {
            Assignment::Test
        } else {
            Assignment::Excluded(Exclusion::OutsideTestCohort)
        }
    }

    fn split(&self, rows: &[PanelRow], mut skip: impl FnMut(usize, Exclusion)) -> Split {
        let mut train = Vec::new();
        let mut test = Vec::new();
        for (i, row) in rows.iter().enumerate() {
            match self.assign(row) {
                Assignment::Train => train.push(i),
                Assignment::Test => test.push(i),
                Assignment::Excluded(reason) => skip(row.id, reason),
            }
        }
        Split { train, test }
    }
}

fn plans(rows: &[PanelRow], windows: &[Window<'_>], history: History) -> Result<Vec<Plan>> {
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
            let plan = Plan {
                start: window.start,
                end: window.end,
                cohort,
                history,
            };
            // Validate the entire schedule before the first fit. Only look
            // for witnesses here; don't retain every fold's row indices.
            // Skip historical rows before a test-cohort lookup, especially
            // when an unseen fold has a long training history.
            if !rows
                .iter()
                .any(|row| row.time < plan.start && matches!(plan.assign(row), Assignment::Train))
                || !rows.iter().any(|row| {
                    row.time >= plan.start && matches!(plan.assign(row), Assignment::Test)
                })
            {
                return Err("panel restrictions leave an empty training or test partition");
            }
            Ok(plan)
        })
        .collect()
}

/// Each fold fits once at the cutoff. A label arriving exactly then is too
/// late. Test labels need not be available at prediction time. Windows may
/// overlap; the same test row can be predicted from different fits.
pub fn panel_folds(
    rows: &[PanelRow],
    windows: &[Window<'_>],
    history: History,
) -> Result<Vec<PanelFold>> {
    Ok(plans(rows, windows, history)?
        .into_iter()
        .map(|plan| {
            let mut excluded = Vec::new();
            PanelFold {
                cutoff: plan.start,
                split: plan.split(rows, |id, reason| excluded.push((id, reason))),
                excluded,
            }
        })
        .collect())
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
/// Validates every window first, then materializes only one split at a time.
pub fn out_of_fold<T>(
    rows: &[PanelRow],
    windows: &[Window<'_>],
    history: History,
    mut fit_predict: impl FnMut(&Split) -> Result<Vec<T>>,
) -> Result<Vec<Prediction<T>>> {
    let mut predictions = Vec::new();
    for (fold, plan) in plans(rows, windows, history)?.into_iter().enumerate() {
        let split = plan.split(rows, |_, _| {});
        let values = fit_predict(&split)?;
        if values.len() != split.test.len() {
            return Err("expected one prediction per panel test row");
        }
        predictions.extend(
            split
                .test
                .into_iter()
                .zip(values)
                .map(|(i, value)| Prediction {
                    fold,
                    cutoff: plan.start,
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
        if by_group.len() > 16 {
            break;
        }
        *totals.entry(label).or_default() += 1;
    }
    if !(2..=16).contains(&by_group.len()) {
        return Err("exact group diagnostic supports 2 to 16 distinct groups");
    }
    let mut ordered: Vec<_> = by_group.into_iter().collect();
    Mt19937::new(seed).shuffle(&mut ordered);
    let mut trial: BTreeMap<_, _> = totals.into_iter().map(|(y, n)| (y, [0, n])).collect();
    let mut error = y.len() as u128; // Empty subset misses each class by its total.
    let mut best = u128::MAX;
    let mut best_mask = 0;
    let mut counts = BTreeMap::new();
    for mask in 1..(1usize << ordered.len()) - 1 {
        // Incrementing the binary mask removes its trailing ones and adds
        // the next group. Preserve the seeded first-minimum tie break while
        // updating fewer than two groups per subset on average.
        let added = mask.trailing_zeros() as usize;
        for (i, (_, changes)) in ordered[..=added].iter().enumerate() {
            for (&label, &n) in changes {
                let [test, total] = trial.get_mut(&label).unwrap();
                let deviation = |k: usize| (k as u128 * parts as u128).abs_diff(*total as u128);
                error -= deviation(*test);
                if i == added {
                    *test += n;
                } else {
                    *test -= n;
                }
                error += deviation(*test);
            }
        }
        if error < best {
            best = error;
            best_mask = mask;
            counts.clone_from(&trial);
            if best == 0 {
                break;
            }
        }
    }
    let reserved: BTreeSet<_> = ordered
        .iter()
        .enumerate()
        .filter_map(|(i, &(id, _))| (best_mask & (1 << i) != 0).then_some(id))
        .collect();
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
