//! Restrict or expand the columns of an already validated CSR matrix.
use super::{CsrMatrix, Features};
use crate::Result;
use std::ops::Range;

impl CsrMatrix {
    /// Join borrowed dense and finite sparse blocks side by side.
    ///
    /// All blocks must have the same positive row count. Their column counts
    /// are added in slice order, including all-zero blocks. This preserves row
    /// order but cannot verify that rows refer to the same observations.
    ///
    /// At least one block and one total column are required. Explicit zeros of
    /// either sign are omitted. The output arrays are sized from the stored
    /// entries; sparse blocks are never scanned over their logical widths.
    ///
    /// ```
    /// use sklearn_rust::{array, csr::CsrMatrix};
    /// let text = CsrMatrix::new((2, 3), vec![0, 1, 1], vec![2], vec![1.])?;
    /// let numbers = array![[2.], [3.]];
    /// let joined = CsrMatrix::hstack(&[(&text).into(), (&numbers).into()])?;
    /// assert_eq!(joined.shape(), (2, 4));
    /// assert_eq!(joined.row(1).collect::<Vec<_>>(), vec![(3, 3.)]);
    /// # Ok::<(), sklearn_rust::Error>(())
    /// ```
    pub fn hstack(blocks: &[Features<'_>]) -> Result<Self> {
        let rows = blocks
            .first()
            .ok_or("expected at least one feature block")?
            .shape()
            .0;
        if rows == 0 {
            return Err("expected at least one row");
        }
        let (mut width, mut nnz) = (0_usize, 0_usize);
        for &block in blocks {
            let (height, columns) = block.shape();
            if height != rows {
                return Err("feature blocks must have equal row counts");
            }
            width = width.checked_add(columns).ok_or("feature width overflow")?;
            let count = match block {
                Features::Dense(x) => x.iter().try_fold(0, |count, &value| {
                    if !value.is_finite() {
                        return Err("dense feature blocks must be finite");
                    }
                    Ok(count + usize::from(value != 0.))
                })?,
                Features::Sparse(x) => x.values.iter().filter(|&&value| value != 0.).count(),
            };
            nnz = nnz.checked_add(count).ok_or("too many feature entries")?;
        }
        if width == 0 {
            return Err("expected at least one feature column");
        }
        let offsets_len = rows.checked_add(1).ok_or("too many feature rows")?;
        let (mut offsets, mut indices, mut values) = (Vec::new(), Vec::new(), Vec::new());
        offsets
            .try_reserve_exact(offsets_len)
            .map_err(|_| "cannot allocate feature row offsets")?;
        indices
            .try_reserve_exact(nnz)
            .map_err(|_| "cannot allocate feature column indices")?;
        values
            .try_reserve_exact(nnz)
            .map_err(|_| "cannot allocate feature values")?;
        offsets.push(0);
        for row in 0..rows {
            let mut base = 0;
            for &block in blocks {
                block.visit(row, |column, value| {
                    if value != 0. {
                        indices.push(base + column);
                        values.push(value);
                    }
                });
                base += block.shape().1;
            }
            offsets.push(indices.len());
        }
        Ok(Self {
            width,
            offsets,
            indices,
            values,
        })
    }
}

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
