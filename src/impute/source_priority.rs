use crate::{Result, Vector, array_all};
use ndarray::ArrayView2;
use std::collections::HashSet;

/// One selected reading per input row, with matching provenance and flags.
#[derive(Clone, Debug)]
pub struct SelectedReadings {
    /// The first observed value, or NaN if all selected columns are missing.
    pub values: Vector,
    /// Original input column of each selected value, or `None` if missing.
    pub source_columns: Vec<Option<usize>>,
    /// True when another observed value differs from the selected one.
    pub conflicts: Vec<bool>,
}

/// Choose the first non-NaN reading in each row from explicitly ordered columns.
///
/// `priority` must be nonempty, distinct and in range. Infinities in the
/// input are rejected. Observed values are compared exactly; signed zeros
/// agree. The chosen value keeps its original bits. This borrows the input
/// and learns no statistics. Check units before selecting interchangeable
/// columns, and fit any subsequent imputer on selected training rows only.
///
/// ```
/// use sklearn_rust::{Axis, array, impute::{SimpleImputer, Strategy, select_backup_columns}};
/// let na = f64::NAN;
/// let readings = select_backup_columns(array![[na, 40.], [8., 8.], [12., 99.]].view(), &[0, 1])?;
/// assert_eq!(readings.source_columns, [Some(1), Some(0), Some(0)]);
/// assert_eq!(readings.conflicts, [false, false, true]);
/// let training = readings.values.insert_axis(Axis(1));
/// let fit = SimpleImputer::new(Strategy::Mean).fit(&training)?;
/// assert_eq!(fit.transform(&array![[na]])?, array![[20.]]);
/// # Ok::<(), sklearn_rust::Error>(())
/// ```
pub fn select_backup_columns(
    x: ArrayView2<'_, f64>,
    priority: &[usize],
) -> Result<SelectedReadings> {
    if priority.is_empty() {
        return Err("expected at least one backup column index");
    }
    if priority.len() > x.ncols() {
        return Err("expected distinct backup column indices in range");
    }
    let mut seen = HashSet::with_capacity(priority.len());
    if priority.iter().any(|&j| j >= x.ncols() || !seen.insert(j)) {
        return Err("expected distinct backup column indices in range");
    }
    if !array_all(x, |value| !value.is_infinite()) {
        return Err("expected finite values or NaNs");
    }

    let mut values = Vec::with_capacity(x.nrows());
    let mut source_columns = Vec::with_capacity(x.nrows());
    let mut conflicts = Vec::with_capacity(x.nrows());
    for row in x.rows() {
        let (mut chosen, mut source, mut conflict) = (f64::NAN, None, false);
        for &j in priority {
            let reading = row[j];
            if reading.is_nan() {
                continue;
            }
            if source.is_none() {
                chosen = reading;
                source = Some(j);
            } else if reading != chosen {
                conflict = true;
                break;
            }
        }
        values.push(chosen);
        source_columns.push(source);
        conflicts.push(conflict);
    }
    Ok(SelectedReadings {
        values: Vector::from_vec(values),
        source_columns,
        conflicts,
    })
}
