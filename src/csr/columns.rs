//! Restrict or expand the columns of an already validated CSR matrix.
use super::{CsrMatrix, Features};
use crate::Result;
use std::ops::Range;

impl Features<'_> {
    /// Visit a fitted branch in ascending, branch-local column order.
    /// Seek past preceding CSR branches without copying or expanding them.
    pub(crate) fn visit_block(self, row: usize, span: Range<usize>, mut f: impl FnMut(usize, f64)) {
        match self {
            Self::Dense(x) => {
                for (j, &value) in x.slice(ndarray::s![row, span]).iter().enumerate() {
                    f(j, value);
                }
            }
            Self::Sparse(x) => {
                let start = x.offsets[row];
                let indices = &x.indices[start..x.offsets[row + 1]];
                let first = indices.partition_point(|&col| col < span.start);
                for (k, &col) in indices.iter().enumerate().skip(first) {
                    if col >= span.end {
                        break;
                    }
                    f(col - span.start, x.values[start + k]);
                }
            }
        }
    }
}

// An increasing map preserves sorted, distinct indices in every row.
// No need to validate the copied values or scan the output rows again.
fn check_columns(width: usize, columns: &[usize]) -> Result<()> {
    if columns.last().is_none_or(|&j| j >= width) || !columns.is_sorted_by(|a, b| a < b) {
        return Err("expected nonempty, strictly increasing CSR selection in range");
    }
    Ok(())
}

impl<const ALLOW_NAN: bool> CsrMatrix<ALLOW_NAN> {
    pub(crate) fn select_columns(&self, width: usize, columns: &[usize]) -> Result<Self> {
        if self.width != width {
            return Err("expected matching feature count");
        }
        check_columns(width, columns)?;
        if columns.len() == width {
            return Ok(self.clone());
        }
        let mut remap = vec![usize::MAX; width];
        for (to, &from) in columns.iter().enumerate() {
            remap[from] = to;
        }
        // Count first so both output arrays can be allocated exactly,
        // even when selected columns have very different densities.
        let mut offsets = Vec::with_capacity(self.offsets.len());
        offsets.push(0);
        let mut kept = 0;
        for row in self.offsets.windows(2) {
            for &j in &self.indices[row[0]..row[1]] {
                kept += usize::from(remap[j] != usize::MAX);
            }
            offsets.push(kept);
        }
        let mut indices = Vec::with_capacity(kept);
        let mut values = Vec::with_capacity(kept);
        for (j, v) in self.entries() {
            if remap[j] != usize::MAX {
                indices.push(remap[j]);
                values.push(v);
            }
        }
        Ok(Self {
            width: columns.len(),
            offsets,
            indices,
            values,
        })
    }

    pub(crate) fn restore_columns(&self, width: usize, columns: &[usize]) -> Result<Self> {
        if self.width != columns.len() {
            return Err("expected one column per selected feature");
        }
        check_columns(width, columns)?;
        // Discarded zeros stay implicit. Every row keeps its original
        // number of entries, including explicitly stored signed zeros.
        Ok(Self {
            width,
            offsets: self.offsets.clone(),
            indices: self.indices.iter().map(|&j| columns[j]).collect(),
            values: self.values.clone(),
        })
    }
}
