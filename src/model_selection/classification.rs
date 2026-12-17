use super::{SelectRows, Split, validate_splits};
use crate::{Labels, Matrix, Result};
use std::collections::HashSet;

/// Check the complete plan before allocating response tables or calling a
/// trainer. The caller has already checked X and counted the classes in y.
pub(crate) struct ClassificationFolds<'a> {
    x: &'a Matrix,
    y: &'a Labels,
    splits: &'a [Split],
}

impl<'a> ClassificationFolds<'a> {
    pub fn new(
        x: &'a Matrix,
        y: &'a Labels,
        splits: &'a [Split],
        n_classes: usize,
    ) -> Result<Self> {
        validate_splits(y.len(), splits)?;
        let mut present = HashSet::with_capacity(n_classes);
        for split in splits {
            present.clear();
            for &i in &split.train {
                present.insert(y[i]);
                if present.len() == n_classes {
                    break;
                }
            }
            if present.len() != n_classes {
                return Err("each training fold must contain every class");
            }
        }
        Ok(Self { x, y, splits })
    }

    /// Only pooled fits need one validation response per original row.
    pub fn require_partition(&self) -> Result<()> {
        let mut seen = vec![false; self.y.len()];
        for split in self.splits {
            for &i in &split.test {
                if std::mem::replace(&mut seen[i], true) {
                    return Err("repeated out-of-fold row");
                }
            }
        }
        if seen.contains(&false) {
            return Err("missing out-of-fold row");
        }
        Ok(())
    }

    /// Pass each fresh estimator and only its held-out rows to the evaluator.
    pub fn cross_fit<F>(
        &self,
        fit: &impl Fn(&Matrix, &Labels) -> Result<F>,
        mut evaluate: impl FnMut(F, &Matrix, &Labels, &[usize]) -> Result<()>,
    ) -> Result<()> {
        for split in self.splits {
            let train_y = self.y.select_rows(&split.train)?;
            let estimator = fit(&self.x.select_rows(&split.train)?, &train_y)?;
            evaluate(
                estimator,
                &self.x.select_rows(&split.test)?,
                &self.y.select_rows(&split.test)?,
                &split.test,
            )?;
        }
        Ok(())
    }
}
