//! Centering a linear kernel is invariant under translation of the features.
//! Remove shared offsets before multiplying: double centering cannot recover
//! low bits lost when multiplying two large timestamps.
use super::{Axis, Basis, CsrMatrix, Features, Kernel, Matrix, Result, Vector, s};
use std::ops::Range;

pub(super) fn origin(x: Features<'_>) -> Result<Option<CsrMatrix>> {
    Kernel::Linear.validate(x)?;
    let (n, p) = x.shape();
    let mut common = Vec::new();
    x.visit(0, |j, v| {
        if v != 0. {
            common.push((j, v));
        }
    });
    // Only shift columns close to the first reading throughout training.
    // Each subtraction is exact and no implicit training zero needs storing.
    for i in 1..n {
        if common.is_empty() {
            return Ok(None);
        }
        common.retain(|&(j, a)| {
            let v = match x {
                Features::Dense(x) => x[[i, j]],
                Features::Sparse(x) => x.value(i, j),
            };
            (v - a).abs() <= 0.5 * a.abs()
        });
    }
    if common.is_empty() {
        return Ok(None);
    }
    let offsets = vec![0, common.len()];
    let (cols, values) = common.into_iter().unzip();
    Ok(Some(CsrMatrix::new((1, p), offsets, cols, values)?))
}

pub(super) fn shift(x: Features<'_>, a: &CsrMatrix, rows: Range<usize>) -> Result<Basis> {
    match x {
        Features::Dense(x) => {
            let mut block = x.slice(s![rows, ..]).to_owned();
            for (j, v) in a.row(0) {
                block.column_mut(j).mapv_inplace(|entry| entry - v);
            }
            Ok(Basis::Dense(block))
        }
        Features::Sparse(x) => {
            // A query may omit a column that was present in every training row.
            let shape = (rows.len(), x.shape().1);
            let mut offsets = vec![0];
            let mut cols = Vec::new();
            let mut values = Vec::new();
            for i in rows {
                let mut shifts = a.row(0).peekable();
                for (j, v) in x.row(i) {
                    while let Some((k, base)) = shifts.next_if(|&(k, _)| k < j) {
                        cols.push(k);
                        values.push(-base);
                    }
                    cols.push(j);
                    values.push(v - shifts.next_if(|&(k, _)| k == j).map_or(0., |(_, b)| b));
                }
                for (k, base) in shifts {
                    cols.push(k);
                    values.push(-base);
                }
                offsets.push(cols.len());
            }
            Ok(Basis::Sparse(CsrMatrix::new(shape, offsets, cols, values)?))
        }
    }
}

// K(x, X) C = K(x-a, X-a) C + K(a, X-a) C because C's columns sum to zero.
pub(super) fn raw_offset(
    origin: &Option<CsrMatrix>,
    basis: &Basis,
    coef: &Matrix,
    offset: &Vector,
) -> Result<Option<Vector>> {
    let Some(a) = origin else { return Ok(None) };
    let translation = Kernel::Linear.project(a.into(), basis, coef)?;
    let raw = offset + &translation.row(0);
    if raw.iter().any(|v| !v.is_finite()) {
        return Err("linear projection offset overflow");
    }
    Ok(Some(raw))
}

pub(super) fn project(
    x: Features<'_>,
    a: &CsrMatrix,
    basis: &Basis,
    coef: &Matrix,
) -> Result<Matrix> {
    Kernel::Linear.validate(x)?;
    let (n, p) = x.shape();
    if p != a.shape().1 {
        return Err("kernel feature count mismatch");
    }
    // Limit temporary translated inputs to a block, even with wide rows.
    let rows = (131072 / p).clamp(1, 128);
    let mut z = Matrix::zeros((n, coef.ncols()));
    for (i, mut out) in z.axis_chunks_iter_mut(Axis(0), rows).enumerate() {
        let start = i * rows;
        let block = shift(x, a, start..start + out.nrows())?;
        out.assign(&Kernel::Linear.project(block.view().unwrap(), basis, coef)?);
    }
    Ok(z)
}
