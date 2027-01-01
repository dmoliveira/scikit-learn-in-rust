use super::Direction;
use crate::Result;
use std::collections::{BTreeMap, BTreeSet};

/// One aggregate score on a block. IDs must have the same meaning in both blocks.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScoredCandidate {
    pub id: usize,
    pub score: f64,
    pub control: bool,
}

/// Scores on the same observations, including an explicit non-control reference.
/// Group IDs may repeat within a block.
#[derive(Clone, Copy, Debug)]
pub struct SelectionBlock<'a> {
    pub scores: &'a [ScoredCandidate],
    pub groups: &'a [usize],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SelectionMode {
    /// Only non-control alternatives can win.
    Production,
    /// Select among controls in a simulation with no production alternatives.
    ControlsOnly,
}

/// One outer split. Positive gains indicate improvement over the reference.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SelectionReport {
    pub selected_id: usize,
    pub development_gain: f64,
    pub confirmation_gain: f64,
    /// Development gain minus confirmation gain.
    pub selection_gap: f64,
    pub best_control_gain: Option<f64>,
    /// Strict comparison on development scores. False without controls.
    pub control_beat_selected: bool,
}

fn index(
    block: SelectionBlock<'_>,
    reference: usize,
) -> Result<(BTreeMap<usize, ScoredCandidate>, f64)> {
    if block.groups.is_empty() {
        return Err("expected group membership for each block");
    }
    let mut scores = BTreeMap::new();
    for &entry in block.scores {
        if !entry.score.is_finite() || scores.insert(entry.id, entry).is_some() {
            return Err("expected finite scores with unique candidate IDs");
        }
    }
    let baseline = scores
        .remove(&reference)
        .filter(|entry| !entry.control)
        .ok_or("expected the same non-control reference in both blocks")?;
    Ok((scores, baseline.score))
}

/// Select by development score alone and compare the same ID with a shared
/// reference on disjoint confirmation groups. The first development entry
/// wins a tie. Confirmation may omit unselected alternatives.
///
/// Call once per outer split before averaging. The caller must supply scores
/// on aligned observations in each block. Reshuffling the same subjects does
/// not provide independent confirmation. The gap is descriptive and carries
/// no significance claim. This function neither trains nor refits models.
///
/// ```
/// use sklearn_rust::model_selection::{
///     Direction, ScoredCandidate, SelectionBlock, SelectionMode, selection_optimism,
/// };
/// let score = |id, score| ScoredCandidate { id, score, control: false };
/// let dev = [score(0, 5.), score(1, 3.), score(2, 4.)];
/// let hold = [score(0, 6.), score(1, 7.)];
/// let report = selection_optimism(
///     SelectionBlock { scores: &dev, groups: &[1, 1, 2] },
///     SelectionBlock { scores: &hold, groups: &[3, 4] },
///     0, Direction::Minimize, SelectionMode::Production,
/// )?;
/// assert_eq!(report.selected_id, 1);
/// assert_eq!(report.selection_gap, 3.);
/// # Ok::<_, sklearn_rust::Error>(())
/// ```
pub fn selection_optimism(
    development: SelectionBlock<'_>,
    confirmation: SelectionBlock<'_>,
    reference: usize,
    direction: Direction,
    mode: SelectionMode,
) -> Result<SelectionReport> {
    let groups: BTreeSet<_> = development.groups.iter().copied().collect();
    if confirmation.groups.iter().any(|id| groups.contains(id)) {
        return Err("development and confirmation groups overlap");
    }
    let (dev, baseline) = index(development, reference)?;
    let better = |a: f64, b: f64| match direction {
        Direction::Minimize => a < b,
        Direction::Maximize => a > b,
    };
    let best = |control| {
        development
            .scores
            .iter()
            .filter(|entry| entry.id != reference && entry.control == control)
            .reduce(|a, b| if better(b.score, a.score) { b } else { a })
    };
    let control = best(true);
    let winner = match (mode, best(false)) {
        (SelectionMode::Production, Some(entry)) => entry,
        (SelectionMode::Production, None) => return Err("expected a production alternative"),
        (SelectionMode::ControlsOnly, None) => control.ok_or("expected a control")?,
        (SelectionMode::ControlsOnly, Some(_)) => return Err("expected only controls"),
    };
    let (hold, held_baseline) = index(confirmation, reference)?;
    for (id, entry) in &hold {
        if dev
            .get(id)
            .is_none_or(|prior| prior.control != entry.control)
        {
            return Err("inconsistent confirmation candidate ID or control flag");
        }
    }
    let confirmed = hold.get(&winner.id).ok_or("missing selected candidate")?;
    let finite = |x: f64| {
        x.is_finite()
            .then_some(x)
            .ok_or("score difference overflow")
    };
    let gain = |base: f64, score: f64| {
        finite(match direction {
            Direction::Minimize => base - score,
            Direction::Maximize => score - base,
        })
    };
    let development_gain = gain(baseline, winner.score)?;
    let confirmation_gain = gain(held_baseline, confirmed.score)?;
    Ok(SelectionReport {
        selected_id: winner.id,
        development_gain,
        confirmation_gain,
        selection_gap: finite(development_gain - confirmation_gain)?,
        best_control_gain: control.map(|c| gain(baseline, c.score)).transpose()?,
        control_beat_selected: control.is_some_and(|c| better(c.score, winner.score)),
    })
}
