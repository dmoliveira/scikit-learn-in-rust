use super::labels::{LabelOrder, indicators, ordered_keys};
use crate::{
    Array2, Matrix, Result,
    csr::{CsrMatrix, Features},
};

/// One vocabulary per input column. Learning sorts the values; an explicit
/// declaration can give each feature its own order.
#[derive(Clone)]
pub struct OrdinalEncoder<T> {
    columns: Vec<Column<T>>,
    unknown: Option<f64>,
    missing: Option<Missing<T>>,
}

#[derive(Clone)]
struct Missing<T> {
    detect: fn(&T) -> bool,
    code: f64,
}

#[derive(Clone)]
struct Column<T> {
    // Only the first `known` values participate in binary search. The
    // optional last value is the missing marker, which may be unordered.
    values: Vec<T>,
    known: usize,
    order: LabelOrder,
}

impl<T: PartialOrd> Column<T> {
    fn position(&self, value: &T) -> Result<Option<usize>> {
        self.order.lookup(&self.values[..self.known], value)
    }
}

#[derive(Clone, Copy)]
enum Layout {
    Sorted,
    Declared,
}

fn same_code(a: f64, b: f64) -> bool {
    a == b || (a.is_nan() && b.is_nan())
}

fn valid_code(code: f64, known: usize) -> bool {
    code.is_nan() || (code.fract() == 0. && !(0.0..known as f64).contains(&code))
}

impl<T: PartialOrd + Clone> OrdinalEncoder<T> {
    pub fn fit(x: &Array2<T>) -> Result<Self> {
        Self::learn(x, None)
    }

    /// Treat values selected by `detect` as one missing category. Only
    /// columns that saw it during fit reserve `code` (NaN or an unused
    /// integer). In other columns a missing query is an unknown category.
    ///
    /// ```
    /// use sklearn_rust::{array, preprocessing::OrdinalEncoder};
    /// let x = array![[4., 2.], [f64::NAN, 1.]];
    /// let enc = OrdinalEncoder::fit_with_missing(&x, |v| v.is_nan(), -2.)?
    ///     .with_unknown_value(-1.)?;
    /// assert_eq!(enc.transform(&array![[f64::NAN, f64::NAN]])?, array![[-2., -1.]]);
    /// # Ok::<_, &'static str>(())
    /// ```
    pub fn fit_with_missing(x: &Array2<T>, detect: fn(&T) -> bool, code: f64) -> Result<Self> {
        Self::learn(x, Some(Missing { detect, code }))
    }

    /// Restore sorted columns returned by [`Self::categories`]. For custom
    /// order use [`Self::from_declared_categories_with_missing`]. Supply
    /// the original missing-value predicate locally, never from a record.
    pub fn from_categories_with_missing(
        categories: Vec<Vec<T>>,
        detect: fn(&T) -> bool,
        code: f64,
    ) -> Result<Self> {
        Self::from_columns(categories, Some(Missing { detect, code }), Layout::Sorted)
    }

    /// Assign codes by position, even to categories absent from the input.
    ///
    /// ```
    /// use sklearn_rust::{array, preprocessing::OrdinalEncoder};
    /// let size = OrdinalEncoder::from_declared_categories(vec![vec!["S", "M", "L"]])?;
    /// assert_eq!(size.transform(&array![["L"], ["S"]])?, array![[2.], [0.]]);
    /// # Ok::<_, &'static str>(())
    /// ```
    pub fn from_declared_categories(categories: Vec<Vec<T>>) -> Result<Self> {
        Self::from_columns(categories, None, Layout::Declared)
    }

    /// As in [`Self::from_declared_categories`], with an optional final
    /// missing marker per column. Its code is reserved only in that column.
    pub fn from_declared_categories_with_missing(
        categories: Vec<Vec<T>>,
        detect: fn(&T) -> bool,
        code: f64,
    ) -> Result<Self> {
        Self::from_columns(categories, Some(Missing { detect, code }), Layout::Declared)
    }

    fn from_columns(
        categories: Vec<Vec<T>>,
        missing: Option<Missing<T>>,
        layout: Layout,
    ) -> Result<Self> {
        if categories.is_empty() {
            return Err("expected categorical columns");
        }
        let mut columns = Vec::with_capacity(categories.len());
        for values in categories {
            let last = values.last().ok_or("expected nonempty categories")?;
            let mut known = values.len();
            if let Some(rule) = &missing {
                if (rule.detect)(last) {
                    known -= 1;
                    if !valid_code(rule.code, known) {
                        return Err("encoded_missing_value must be NaN or an unused integer");
                    }
                }
                if values[..known].iter().any(rule.detect) {
                    return Err("expected only one trailing missing category");
                }
            }
            let keys = &values[..known];
            let order = match layout {
                Layout::Sorted => LabelOrder::sorted(keys)?,
                Layout::Declared => LabelOrder::declared(keys)?,
            };
            columns.push(Column {
                values,
                known,
                order,
            });
        }
        Ok(Self {
            columns,
            unknown: None,
            missing,
        })
    }

    fn learn(x: &Array2<T>, missing: Option<Missing<T>>) -> Result<Self> {
        if x.is_empty() {
            return Err("expected nonempty categorical data");
        }
        let mut columns = Vec::with_capacity(x.ncols());
        for col in x.columns() {
            let mut keys = Vec::with_capacity(x.nrows());
            let mut marker = None;
            if let Some(rule) = &missing {
                for v in col {
                    if (rule.detect)(v) {
                        marker.get_or_insert(v);
                    } else {
                        keys.push(v);
                    }
                }
            } else {
                keys.extend(col);
            }
            let mut values = ordered_keys(keys)?;
            let known = values.len();
            if let (Some(v), Some(rule)) = (marker, &missing) {
                if !valid_code(rule.code, known) {
                    return Err("encoded_missing_value must be NaN or an unused integer");
                }
                values.push(v.clone());
            }
            columns.push(Column {
                values,
                known,
                order: LabelOrder::default(),
            });
        }
        Ok(Self {
            columns,
            unknown: None,
            missing,
        })
    }
    /// Values in code order, followed by the missing marker if present.
    pub fn categories(&self) -> impl Iterator<Item = &[T]> {
        self.columns.iter().map(|column| column.values.as_slice())
    }

    /// Whether any searchable prefix needs a rank-to-position mapping.
    /// Sorted schemas can still use the original strict checkpoint format.
    pub fn has_custom_order(&self) -> bool {
        self.columns.iter().any(|col| !col.order.is_identity())
    }

    /// Fitted codes for unknown categories and observed missing markers.
    pub fn codes(&self) -> (Option<f64>, Option<f64>) {
        (self.unknown, self.missing.as_ref().map(|rule| rule.code))
    }
    pub fn has_missing(&self) -> bool {
        self.columns.iter().any(|c| c.known != c.values.len())
    }
    /// By default new categories are errors. To represent them, reserve
    /// a distinct integer (or NaN) that cannot denote a learned category.
    pub fn with_unknown_value(mut self, value: f64) -> Result<Self> {
        if self.columns.iter().any(|c| !valid_code(value, c.known)) {
            return Err("unknown code must be NaN or an unused integer");
        }
        self.unknown = Some(value);
        Ok(self)
    }
    fn check<U>(&self, x: &Array2<U>) -> Result<()> {
        if x.nrows() == 0 || x.ncols() != self.columns.len() {
            return Err("expected matching categorical feature count");
        }
        Ok(())
    }

    fn known_code(&self, j: usize, value: &T) -> Result<Option<f64>> {
        let col = &self.columns[j];
        match &self.missing {
            Some(rule) if (rule.detect)(value) => {
                Ok((col.known < col.values.len()).then_some(rule.code))
            }
            _ => Ok(col.position(value)?.map(|k| k as f64)),
        }
    }

    fn code(&self, j: usize, value: &T) -> Result<f64> {
        self.known_code(j, value)?
            .or(self.unknown)
            .ok_or("Found unknown categories during transform")
    }

    /// Check a training table against the declared schema without creating
    /// an encoded matrix. Unknowns are allowed only with a fallback code.
    pub fn validate_input(&self, x: &Array2<T>) -> Result<()> {
        self.validate_table(x, self.unknown.is_some())
    }

    fn validate_table(&self, x: &Array2<T>, allow_unknown: bool) -> Result<()> {
        self.check(x)?;
        // With a fallback, membership cannot affect acceptance. Still
        // reject unordered inputs unless they match the missing rule.
        if allow_unknown {
            if x.iter().any(|v| {
                v.partial_cmp(v).is_none()
                    && !self.missing.as_ref().is_some_and(|rule| (rule.detect)(v))
            }) {
                return Err("unordered category");
            }
            return Ok(());
        }
        for ((_, j), value) in x.indexed_iter() {
            if self.known_code(j, value)?.is_none() {
                return Err("Found unknown categories during fit");
            }
        }
        Ok(())
    }

    pub fn transform(&self, x: &Array2<T>) -> Result<Matrix> {
        self.check(x)?;
        let mut out = Matrix::zeros(x.dim());
        for ((i, j), value) in x.indexed_iter() {
            out[[i, j]] = self.code(j, value)?;
        }
        Ok(out)
    }
    pub fn inverse_transform(&self, z: &Matrix) -> Result<Array2<Option<T>>> {
        self.check(z)?;
        let mut out = Array2::from_elem(z.dim(), None);
        for ((i, j), &v) in z.indexed_iter() {
            let col = &self.columns[j];
            // As in scikit-learn, restore the observed missing position
            // before identifying unknowns. Never modify the caller's codes.
            let index = if col.known < col.values.len()
                && self
                    .missing
                    .as_ref()
                    .is_some_and(|rule| same_code(v, rule.code))
            {
                col.known as f64
            } else {
                v
            };
            if self.unknown.is_some_and(|u| same_code(index, u)) {
                continue;
            }
            if index.fract() != 0. || index < 0. {
                return Err("invalid ordinal code");
            }
            out[[i, j]] = Some(
                col.values
                    .get(index as usize)
                    .ok_or("invalid ordinal code")?
                    .clone(),
            );
        }
        Ok(out)
    }
}

impl OrdinalEncoder<f64> {
    /// Replace a numeric batch by its codes in the same allocation. Taking
    /// ownership keeps partially encoded rows private if a lookup fails.
    pub fn transform_owned(&self, mut x: Matrix) -> Result<Matrix> {
        self.check(&x)?;
        for ((_, j), value) in x.indexed_iter_mut() {
            *value = self.code(j, value)?;
        }
        Ok(x)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum DropCategory {
    None,
    First,
    IfBinary,
}

/// Disjoint indicator blocks, one for each input feature. CSR storage
/// needs at most one nonzero per original field, regardless of cardinality.
#[derive(Clone)]
pub struct OneHotEncoder<T> {
    ordinal: OrdinalEncoder<T>,
    offsets: Vec<usize>,
    drop: DropCategory,
    ignore_unknown: bool,
}

#[cfg(feature = "serde")]
mod checkpoint;

impl<T: PartialOrd + Clone> OneHotEncoder<T> {
    pub fn fit(x: &Array2<T>) -> Result<Self> {
        Self::fit_with_options(x, DropCategory::None, false)
    }
    pub fn fit_with_options(
        x: &Array2<T>,
        drop: DropCategory,
        ignore_unknown: bool,
    ) -> Result<Self> {
        Self::with_ordinal(OrdinalEncoder::fit(x)?, drop, ignore_unknown)
    }

    /// Restore a sorted schema without materializing a rectangular training table.
    pub fn from_categories(
        categories: Vec<Vec<T>>,
        drop: DropCategory,
        ignore_unknown: bool,
    ) -> Result<Self> {
        let ordinal = OrdinalEncoder::from_columns(categories, None, Layout::Sorted)?;
        Self::with_ordinal(ordinal, drop, ignore_unknown)
    }

    /// Use the supplied order for each block. `First` drops the first
    /// declared value even when no training row contains it.
    pub fn from_declared_categories(
        categories: Vec<Vec<T>>,
        drop: DropCategory,
        ignore_unknown: bool,
    ) -> Result<Self> {
        let ordinal = OrdinalEncoder::from_declared_categories(categories)?;
        Self::with_ordinal(ordinal, drop, ignore_unknown)
    }

    /// Validate training rows without materializing their indicator blocks.
    pub fn validate_input(&self, x: &Array2<T>) -> Result<()> {
        self.ordinal.validate_table(x, self.ignore_unknown)
    }

    fn with_ordinal(
        ordinal: OrdinalEncoder<T>,
        drop: DropCategory,
        ignore_unknown: bool,
    ) -> Result<Self> {
        let mut offsets = vec![0];
        for categories in ordinal.categories() {
            let skip = drop == DropCategory::First
                || (drop == DropCategory::IfBinary && categories.len() == 2);
            let width = categories.len() - usize::from(skip);
            offsets.push(
                usize::checked_add(*offsets.last().unwrap(), width)
                    .ok_or("feature width overflow")?,
            );
        }
        Ok(Self {
            ordinal,
            offsets,
            drop,
            ignore_unknown,
        })
    }
    pub fn options(&self) -> (DropCategory, bool) {
        (self.drop, self.ignore_unknown)
    }
    /// The first category is the only possible baseline under the supported policies.
    pub fn drop_indices(&self) -> Option<Vec<Option<usize>>> {
        (self.drop != DropCategory::None).then(|| {
            (0..self.ordinal.columns.len())
                .map(|j| (self.skip(j) == 1).then_some(0))
                .collect()
        })
    }
    pub fn categories(&self) -> impl Iterator<Item = &[T]> {
        self.ordinal.categories()
    }
    pub fn n_features_out(&self) -> usize {
        *self.offsets.last().unwrap()
    }
    fn skip(&self, j: usize) -> usize {
        self.ordinal.columns[j].known - (self.offsets[j + 1] - self.offsets[j])
    }
    fn encode(
        &self,
        row: ndarray::ArrayView1<'_, T>,
        mut hit: impl FnMut(usize),
        unknown: &mut impl FnMut(usize),
    ) -> Result<()> {
        for (j, value) in row.iter().enumerate() {
            match self.ordinal.columns[j].position(value)? {
                Some(k) if k >= self.skip(j) => hit(self.offsets[j] + k - self.skip(j)),
                Some(_) => (),
                None if self.ignore_unknown => unknown(j),
                None => return Err("Found unknown categories during transform"),
            }
        }
        Ok(())
    }
    pub fn transform_sparse(&self, x: &Array2<T>) -> Result<CsrMatrix> {
        self.transform_sparse_with_unknowns(x, |_| {})
    }

    /// Emit the input column of each ignored value during the CSR pass.
    /// Dropped baselines have the same empty block but do not call `unknown`.
    pub fn transform_sparse_with_unknowns(
        &self,
        x: &Array2<T>,
        mut unknown: impl FnMut(usize),
    ) -> Result<CsrMatrix> {
        self.ordinal.check(x)?;
        indicators(x.nrows(), self.n_features_out(), 1., |i, columns| {
            self.encode(x.row(i), |j| columns.push(j), &mut unknown)
        })
    }
    pub fn transform(&self, x: &Array2<T>) -> Result<Matrix> {
        self.transform_with_unknowns(x, |_| {})
    }

    /// Dense counterpart of [`Self::transform_sparse_with_unknowns`].
    pub fn transform_with_unknowns(
        &self,
        x: &Array2<T>,
        mut unknown: impl FnMut(usize),
    ) -> Result<Matrix> {
        self.ordinal.check(x)?;
        let mut out = Matrix::zeros((x.nrows(), self.n_features_out()));
        for (i, row) in x.rows().into_iter().enumerate() {
            self.encode(row, |j| out[[i, j]] = 1., &mut unknown)?;
        }
        Ok(out)
    }
    /// An all-zero block denotes the dropped category, or an unknown value
    /// when no category was dropped and `ignore_unknown` is enabled.
    pub fn inverse_transform<'a>(&self, z: impl Into<Features<'a>>) -> Result<Array2<Option<T>>> {
        let z = z.into();
        self.decode_block(z, 0..z.shape().1, true)
    }

    /// Recover only identifiable levels. With ignored unknowns an empty
    /// block yields `None`, even if a baseline was dropped. With unknowns
    /// forbidden the same dropped baseline is recoverable. Invalid rows
    /// (including multiple active indicators in a field) still fail.
    pub fn inverse_partial<'a>(&self, z: impl Into<Features<'a>>) -> Result<Array2<Option<T>>> {
        let z = z.into();
        self.decode_block(z, 0..z.shape().1, false)
    }

    /// The standalone inverse assumes a dropped baseline. A composition
    /// requesting unambiguous recovery must keep ignored unknowns unknown.
    pub(crate) fn decode_block(
        &self,
        z: Features<'_>,
        span: std::ops::Range<usize>,
        assume_baseline: bool,
    ) -> Result<Array2<Option<T>>> {
        let (n, width) = z.shape();
        if n == 0 || span.end > width || span.len() != self.n_features_out() {
            return Err("one-hot feature count mismatch");
        }
        let mut decoded = Array2::from_elem((n, self.ordinal.columns.len()), None);
        for (i, mut row) in decoded.rows_mut().into_iter().enumerate() {
            let mut j = 0;
            let mut invalid = false;
            z.visit_block(i, span.clone(), |col, v| {
                if v == 0. {
                    return;
                }
                while self.offsets[j + 1] <= col {
                    j += 1;
                }
                invalid |= v != 1. || row[j].is_some();
                let id = col - self.offsets[j] + self.skip(j);
                row[j] = Some(self.ordinal.columns[j].values[id].clone());
            });
            if invalid {
                return Err("expected at most one active indicator per feature");
            }
            for (j, slot) in row.iter_mut().enumerate().filter(|(_, v)| v.is_none()) {
                if self.skip(j) == 1 && (assume_baseline || !self.ignore_unknown) {
                    *slot = Some(self.ordinal.columns[j].values[0].clone());
                } else if !self.ignore_unknown {
                    return Err("empty indicator block");
                }
            }
        }
        Ok(decoded)
    }
}
