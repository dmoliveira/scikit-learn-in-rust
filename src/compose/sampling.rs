//! A fit-only sampler. Partition first, then let the callback **see only**
//! the training partition. Selected original IDs can repeat for oversampling.
use crate::{
    Labels, Matrix, Result, Vector,
    model_selection::{SelectRows, Split},
};
use std::collections::{BTreeMap, BTreeSet};

/// Aligned classification rows before or after a fit-only selection.
/// Source IDs must be unique before partitioning; groups may repeat.
/// Weights are carried verbatim; their domain is the estimator's decision.
pub struct Rows {
    pub x: Matrix,
    pub y: Labels,
    pub ids: Vec<usize>,
    pub groups: Vec<usize>,
    pub weights: Vector,
}

impl Rows {
    fn select(&self, indices: &[usize]) -> Result<Self> {
        Ok(Self {
            x: self.x.select_rows(indices)?,
            y: self.y.select_rows(indices)?,
            weights: self.weights.select_rows(indices)?,
            groups: indices.iter().map(|&i| self.groups[i]).collect(),
            ids: indices.iter().map(|&i| self.ids[i]).collect(),
        })
    }

    /// Return `(resampled_training, untouched_validation)`. Split positions
    /// must be unique and disjoint. Excluded rows are allowed. IDs returned
    /// by the callback must come from its training view. A selector may
    /// reorder or repeat IDs, but cannot remove the entire training set.
    /// Never fit a selection rule on other rows captured by the closure.
    pub fn fit_resample(
        &self,
        split: &Split,
        choose: impl FnOnce(&Rows) -> Result<Vec<usize>>,
    ) -> Result<(Rows, Rows)> {
        let n = self.x.nrows();
        if self.ids.len() != n
            || self.y.len() != n
            || self.weights.len() != n
            || self.groups.len() != n
            || self.ids.iter().collect::<BTreeSet<_>>().len() != n
        {
            return Err("expected aligned rows with unique source IDs");
        }
        let mut used = BTreeSet::new();
        if split.train.is_empty()
            || split.test.is_empty()
            || split
                .train
                .iter()
                .chain(&split.test)
                .any(|&i| i >= n || !used.insert(i))
        {
            return Err("expected nonempty disjoint partitions with unique valid indices");
        }
        let training = self.select(&split.train)?;
        let ids = choose(&training)?;
        if ids.is_empty() {
            return Err("sampler removed every training row");
        }
        let lookup: BTreeMap<_, _> = training.ids.iter().copied().zip(0..).collect();
        let indices = ids
            .iter()
            .map(|id| {
                lookup
                    .get(id)
                    .copied()
                    .ok_or("sampler selected an ID outside this training fold")
            })
            .collect::<Result<Vec<_>>>()?;
        Ok((training.select(&indices)?, self.select(&split.test)?))
    }
}
