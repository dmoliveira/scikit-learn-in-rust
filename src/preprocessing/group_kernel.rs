//! Within-group training contrasts and independently centered kernel queries.
use crate::{Axis, Matrix, Result, Vector};
use ndarray::ArrayViewMut1;
use std::collections::HashMap;
use std::hash::Hash;

/// Fitted within-group kernel centering with a global training reference.
///
/// For `H = I - P`, where `P` averages rows within each training group,
/// [`Self::transform_training`] returns `H K H`. A query kernel `R` instead
/// uses `(R - 1 mean_rows(K)) H`; no query group or other query is needed.
/// Every training row, including a singleton, contributes to `mean_rows(K)`.
///
/// Fit and training transformation take O(n²) time, query transformation
/// takes O(mn), and fitted state takes O(n) space. Neither the input kernel
/// nor a dense projector is retained. Matrices returned by the transformations
/// occupy their ordinary dense output space.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct GroupKernelCenterer {
    group_index: Vec<usize>,
    column_mean: Vector,
    // mean_rows(K H) retains contrasts lost by rounding mean_rows(K).
    // Older checkpoints only have the absolute column means.
    query_reference: Option<Vector>,
    #[cfg_attr(feature = "serde", serde(skip))]
    group_size: Vec<usize>,
}

impl GroupKernelCenterer {
    /// Fit on a nonempty finite symmetric training Gram matrix and one group
    /// key per row. Keys need only support equality and hashing; they are not
    /// stored. Symmetry is checked to `1e-12` relative to the larger absolute
    /// entry or 1, and accepted pairs are averaged before use.
    pub fn fit<G: Eq + Hash>(kernel: &Matrix, groups: &[G]) -> Result<Self> {
        check_training(kernel)?;
        let n = kernel.nrows();
        if groups.len() != n {
            return Err("expected one group per training row");
        }
        let mut ids = HashMap::new();
        let mut group_index = Vec::with_capacity(n);
        for group in groups {
            let next = ids.len();
            group_index.push(*ids.entry(group).or_insert(next));
        }
        let mut fitted = Self::from_parts(group_index, Vector::zeros(n), None)?;
        let mut reference = Vector::zeros(n);
        let mut row = Vector::zeros(n);
        let mut work = vec![Center::default(); fitted.group_count()];
        for i in 0..n {
            for j in 0..n {
                row[j] = kernel[[i, j]].midpoint(kernel[[j, i]]);
                update_mean(&mut fitted.column_mean[j], row[j], i + 1);
            }
            fitted.center(row.view_mut(), &mut work);
            for j in 0..n {
                update_mean(&mut reference[j], row[j], i + 1);
            }
        }
        if fitted
            .column_mean
            .iter()
            .chain(&reference)
            .any(|v| !v.is_finite())
        {
            return Err("group kernel centering overflow");
        }
        fitted.query_reference = Some(reference);
        Ok(fitted)
    }

    /// Number of rows in the training kernel.
    pub fn training_len(&self) -> usize {
        self.group_index.len()
    }

    /// Number of distinct training groups.
    pub fn group_count(&self) -> usize {
        self.group_size.len()
    }

    /// Training column means, rounded to `f64`. For queries, the fit also
    /// retains the mean of the within-group contrasts before this rounding.
    pub fn column_mean(&self) -> &Vector {
        &self.column_mean
    }

    /// Center both axes of a training Gram matrix with the fitted groups.
    ///
    /// Use the same training kernel supplied to [`Self::fit`] when combining
    /// these training contrasts with queries from [`Self::transform_query`].
    /// This method does not change the fitted query reference.
    pub fn transform_training(&self, kernel: &Matrix) -> Result<Matrix> {
        check_training(kernel)?;
        if kernel.nrows() != self.training_len() {
            return Err("training kernel dimension differs from fit");
        }
        let n = self.training_len();
        let mut output =
            Matrix::from_shape_fn((n, n), |(i, j)| kernel[[i, j]].midpoint(kernel[[j, i]]));
        self.center_groups(&mut output, Axis(0))?;
        self.center_groups(&mut output, Axis(1))?;
        Ok(output)
    }

    /// Transform query-by-training kernels independently of query siblings.
    /// A zero-row query is permitted.
    pub fn transform_query(&self, kernel: &Matrix) -> Result<Matrix> {
        if kernel.ncols() != self.training_len() {
            return Err("expected finite query kernel with one column per training row");
        }
        // Check the subtraction in the public definition even when the
        // projected form below avoids evaluating it to produce the result.
        for row in kernel.rows() {
            if row
                .iter()
                .zip(&self.column_mean)
                .any(|(x, m)| !(x - m).is_finite())
            {
                return Err("expected a finite query kernel and finite differences");
            }
        }
        let mut output = kernel.clone();
        if let Some(reference) = &self.query_reference {
            // (R - mean_rows(K)) H = R H - mean_rows(K H).
            self.center_groups(&mut output, Axis(0))?;
            for mut row in output.rows_mut() {
                row -= reference;
            }
        } else {
            for mut row in output.rows_mut() {
                row -= &self.column_mean;
            }
            self.center_groups(&mut output, Axis(0))?;
        }
        finite(&output)?;
        Ok(output)
    }

    /// Subtract each group's training mean from each target column.
    pub fn transform_targets(&self, targets: &Matrix) -> Result<Matrix> {
        if targets.nrows() != self.training_len() || targets.iter().any(|v| !v.is_finite()) {
            return Err("expected one finite target row per training row");
        }
        let mut output = targets.clone();
        self.center_groups(&mut output, Axis(1))?;
        Ok(output)
    }

    fn from_parts(
        group_index: Vec<usize>,
        column_mean: Vector,
        query_reference: Option<Vector>,
    ) -> Result<Self> {
        if group_index.is_empty()
            || column_mean.len() != group_index.len()
            || column_mean.iter().any(|v| !v.is_finite())
            || query_reference
                .as_ref()
                .is_some_and(|r| r.len() != group_index.len() || r.iter().any(|v| !v.is_finite()))
        {
            return Err("invalid fitted group kernel state");
        }
        let mut group_size = Vec::<usize>::new();
        for &group in &group_index {
            if group == group_size.len() {
                group_size.push(0);
            } else if group > group_size.len() {
                return Err("invalid fitted group indices");
            }
            group_size[group] += 1;
        }
        Ok(Self {
            group_index,
            column_mean,
            query_reference,
            group_size,
        })
    }

    fn center_groups(&self, matrix: &mut Matrix, axis: Axis) -> Result<()> {
        let mut work = vec![Center::default(); self.group_count()];
        for values in matrix.axis_iter_mut(axis) {
            self.center(values, &mut work);
        }
        finite(matrix)
    }

    fn center(&self, mut values: ArrayViewMut1<'_, f64>, work: &mut [Center]) {
        // A local origin keeps the fractional mean of a small contrast.
        // Use the group member nearest zero, or zero itself for mixed signs
        // so subtraction cannot overflow even at opposite finite extremes.
        work.fill(Center {
            origin: f64::NAN,
            offset: 0.,
        });
        for (&v, &g) in values.iter().zip(&self.group_index) {
            let origin = &mut work[g].origin;
            if origin.is_nan() {
                *origin = v;
            } else if v.is_sign_negative() != origin.is_sign_negative() {
                *origin = 0.;
            } else if v.abs() < origin.abs() {
                *origin = v;
            }
        }
        for (&v, &g) in values.iter().zip(&self.group_index) {
            work[g].offset += (v - work[g].origin) / self.group_size[g] as f64;
        }
        for (v, &g) in values.iter_mut().zip(&self.group_index) {
            *v = (*v - work[g].origin) - work[g].offset;
        }
    }
}

#[derive(Clone, Copy, Default)]
struct Center {
    origin: f64,
    offset: f64,
}

fn update_mean(mean: &mut f64, value: f64, count: usize) {
    let delta = value - *mean;
    let n = count as f64;
    // The mean of identical values stays fixed, even at f64::MAX.
    *mean += if delta.is_finite() {
        delta / n
    } else {
        value / n - *mean / n
    };
}

fn check_training(kernel: &Matrix) -> Result<()> {
    let n = kernel.nrows();
    if n == 0 || kernel.ncols() != n || kernel.iter().any(|v| !v.is_finite()) {
        return Err("expected a nonempty finite square training kernel");
    }
    for i in 0..n {
        for j in (i + 1)..n {
            let (a, b) = (kernel[[i, j]], kernel[[j, i]]);
            let scale = a.abs().max(b.abs()).max(1.);
            if (a / scale - b / scale).abs() > 1e-12 {
                return Err("training kernel is not symmetric within tolerance");
            }
        }
    }
    Ok(())
}

fn finite(matrix: &Matrix) -> Result<()> {
    if matrix.iter().any(|v| !v.is_finite()) {
        return Err("group kernel centering overflow");
    }
    Ok(())
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for GroupKernelCenterer {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        #[derive(serde::Deserialize)]
        #[serde(rename = "GroupKernelCenterer", deny_unknown_fields)]
        struct State {
            group_index: Vec<usize>,
            column_mean: Vector,
            #[serde(default)]
            query_reference: Option<Vector>,
        }
        let state = State::deserialize(d)?;
        Self::from_parts(state.group_index, state.column_mean, state.query_reference)
            .map_err(serde::de::Error::custom)
    }
}
