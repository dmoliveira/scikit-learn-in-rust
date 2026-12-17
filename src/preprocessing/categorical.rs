use super::labels::{LabelOrder, indicators, ordered_keys, sort_keys};
use crate::{
    Array2, Matrix, Result,
    csr::{CsrMatrix, Features},
};

mod frequency;
pub use frequency::{CategoryOptions, MinFrequency};
use frequency::{Group, Rule};

/// An inverse can identify a literal label, a shared code, or an unknown.
/// In particular, a label literally named `"infrequent_sklearn"` is a value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecodedCategory<T> {
    Value(T),
    Infrequent,
    Unknown,
}

impl<T: Clone> DecodedCategory<&T> {
    fn literal(self) -> Option<T> {
        match self {
            Self::Value(v) => Some(v.clone()),
            Self::Infrequent | Self::Unknown => None,
        }
    }
}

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
    group: Option<Box<Group>>,
}

impl<T: PartialOrd> Column<T> {
    fn position(&self, value: &T) -> Result<Option<usize>> {
        self.order.lookup(&self.values[..self.known], value)
    }

    fn decode(&self, code: usize) -> DecodedCategory<&T> {
        match self.original(code) {
            Some(i) => DecodedCategory::Value(&self.values[i]),
            None => DecodedCategory::Infrequent,
        }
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
        Self::learn(x, None, None)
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
        Self::learn(x, Some(Missing { detect, code }), None)?.configure(None)
    }

    /// Restore sorted columns returned by [`Self::categories`]. For custom
    /// order use [`Self::from_declared_categories_with_missing`]. Supply
    /// the original missing-value predicate locally, never from a record.
    pub fn from_categories_with_missing(
        categories: Vec<Vec<T>>,
        detect: fn(&T) -> bool,
        code: f64,
    ) -> Result<Self> {
        Self::from_columns(categories, Some(Missing { detect, code }), Layout::Sorted)?
            .configure(None)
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
        Self::from_columns(categories, Some(Missing { detect, code }), Layout::Declared)?
            .configure(None)
    }

    /// Restore a grouped vocabulary, checking positions against the ordinary
    /// keys and reserved codes against the *compressed* vocabulary.
    pub fn from_grouped_categories_with_missing(
        categories: Vec<Vec<T>>,
        infrequent: Vec<Vec<usize>>,
        detect: fn(&T) -> bool,
        code: f64,
    ) -> Result<Self> {
        let mut model =
            Self::from_columns(categories, Some(Missing { detect, code }), Layout::Declared)?;
        model.restore_groups(infrequent)?;
        model.configure(None)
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
                group: None,
            });
        }
        Ok(Self {
            columns,
            unknown: None,
            missing,
        })
    }

    fn learn(x: &Array2<T>, missing: Option<Missing<T>>, rule: Option<Rule>) -> Result<Self> {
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
            let (mut values, group) = if let Some(rule) = rule {
                // Sorted runs give both the keys and counts. Avoid a second
                // binary search for every row in a learned vocabulary.
                sort_keys(&mut keys)?;
                let mut values = Vec::new();
                let mut counts = Vec::new();
                for run in keys.chunk_by(|a, b| a == b) {
                    values.push(run[0].clone());
                    counts.push(run.len());
                }
                (values, rule.group(counts))
            } else {
                (ordered_keys(keys)?, None)
            };
            let known = values.len();
            if let Some(v) = marker {
                values.push(v.clone());
            }
            columns.push(Column {
                values,
                known,
                order: LabelOrder::default(),
                group,
            });
        }
        Ok(Self {
            columns,
            unknown: None,
            missing,
        })
    }
    fn configure(self, unknown: Option<f64>) -> Result<Self> {
        if let Some(rule) = &self.missing
            && (!valid_code(rule.code, 0)
                || self
                    .missing_features()
                    .any(|(_, width)| (0.0..width as f64).contains(&rule.code)))
        {
            return Err("encoded_missing_value must be NaN or an unused integer");
        }
        match unknown {
            Some(value) => self.with_unknown_value(value),
            None => Ok(self),
        }
    }

    /// Original vocabulary order, followed by the missing marker if present.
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
        self.missing_features().next().is_some()
    }

    /// Fields with an observed or declared missing marker, paired with
    /// their number of ordinary codes **after** frequency grouping.
    pub fn missing_features(&self) -> impl Iterator<Item = (usize, usize)> {
        self.columns
            .iter()
            .enumerate()
            .filter(|(_, c)| c.known < c.values.len())
            .map(|(j, c)| (j, c.width()))
    }

    /// Change the code for an existing missing-value rule without
    /// relearning the vocabularies or changing the unknown code.
    pub fn with_missing_value(mut self, value: f64) -> Result<Self> {
        self.missing.as_mut().ok_or("no missing-value rule")?.code = value;
        self.configure(None)
    }

    /// Length of the longest zero-based ordinary code range after grouping,
    /// plus any reachable unknown and missing codes. An absent declared
    /// level can be queried later, so its code still needs to fit.
    pub fn code_domain(&self) -> (usize, Option<f64>, Option<f64>) {
        let width = self.columns.iter().map(Column::width).max().unwrap_or(0);
        let (unknown, missing) = self.codes();
        (width, unknown, missing.filter(|_| self.has_missing()))
    }

    /// By default new categories are errors. To represent them, reserve
    /// a distinct integer (or NaN) that cannot denote a learned category.
    pub fn with_unknown_value(mut self, value: f64) -> Result<Self> {
        if self.columns.iter().any(|c| !valid_code(value, c.width())) {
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
            _ => Ok(col.position(value)?.map(|k| col.code(k) as f64)),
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
    /// Only literal labels are returned. Use [`Self::inverse_categories`] to
    /// distinguish a pooled level from an unknown without cloning labels.
    pub fn inverse_transform(&self, z: &Matrix) -> Result<Array2<Option<T>>> {
        self.decode_as(z, DecodedCategory::literal)
    }

    pub fn inverse_categories(&self, z: &Matrix) -> Result<Array2<DecodedCategory<&T>>> {
        self.decode_as(z, std::convert::identity)
    }

    fn decode_as<'a, U: Clone>(
        &'a self,
        z: &Matrix,
        map: impl Fn(DecodedCategory<&'a T>) -> U,
    ) -> Result<Array2<U>> {
        self.check(z)?;
        let mut out = Array2::from_elem(z.dim(), map(DecodedCategory::Unknown));
        for ((i, j), &v) in z.indexed_iter() {
            let col = &self.columns[j];
            let missing = col.known < col.values.len()
                && self
                    .missing
                    .as_ref()
                    .is_some_and(|rule| same_code(v, rule.code));
            // A missing marker is outside the compact codebook. Never index
            // that smaller array using its position in the original catalog.
            if missing && col.group.is_some() {
                out[[i, j]] = map(DecodedCategory::Value(&col.values[col.known]));
                continue;
            }
            // Ungrouped records restore the missing position before checking
            // the unknown code, including when those two positions coincide.
            let index = if missing { col.known as f64 } else { v };
            if self.unknown.is_some_and(|u| same_code(index, u)) {
                continue;
            }
            let width = if col.group.is_some() {
                col.width()
            } else {
                col.values.len()
            };
            if index.fract() != 0. || index < 0. || index >= width as f64 {
                return Err("invalid ordinal code");
            }
            out[[i, j]] = map(col.decode(index as usize));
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

/// How an unseen value is encoded in a one-hot block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnknownCategory {
    Error,
    Ignore,
    /// Use the shared last code if the column has one, otherwise all zeros.
    InfrequentIfExist,
}

impl UnknownCategory {
    fn legacy(ignore: bool) -> Self {
        if ignore { Self::Ignore } else { Self::Error }
    }
}

/// Disjoint indicator blocks, one for each input feature. CSR storage
/// needs at most one nonzero per original field, regardless of cardinality.
#[derive(Clone)]
pub struct OneHotEncoder<T> {
    ordinal: OrdinalEncoder<T>,
    offsets: Vec<usize>,
    drop: DropCategory,
    // Empty for a shared rule. Otherwise one compact code per column.
    manual: Box<[usize]>,
    unknown: UnknownCategory,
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
        Self::with_ordinal(
            OrdinalEncoder::fit(x)?,
            drop,
            UnknownCategory::legacy(ignore_unknown),
            Vec::new(),
        )
    }

    /// Restore a sorted schema without materializing a rectangular training table.
    pub fn from_categories(
        categories: Vec<Vec<T>>,
        drop: DropCategory,
        ignore_unknown: bool,
    ) -> Result<Self> {
        let ordinal = OrdinalEncoder::from_columns(categories, None, Layout::Sorted)?;
        Self::with_ordinal(
            ordinal,
            drop,
            UnknownCategory::legacy(ignore_unknown),
            Vec::new(),
        )
    }

    /// Use the supplied order for each block. `First` drops the first
    /// declared value even when no training row contains it.
    pub fn from_declared_categories(
        categories: Vec<Vec<T>>,
        drop: DropCategory,
        ignore_unknown: bool,
    ) -> Result<Self> {
        let ordinal = OrdinalEncoder::from_declared_categories(categories)?;
        Self::with_ordinal(
            ordinal,
            drop,
            UnknownCategory::legacy(ignore_unknown),
            Vec::new(),
        )
    }

    /// Validate training rows without materializing their indicator blocks.
    pub fn validate_input(&self, x: &Array2<T>) -> Result<()> {
        self.ordinal
            .validate_table(x, self.unknown != UnknownCategory::Error)
    }

    fn with_ordinal(
        ordinal: OrdinalEncoder<T>,
        drop: DropCategory,
        unknown: UnknownCategory,
        manual: Vec<usize>,
    ) -> Result<Self> {
        if !manual.is_empty()
            && (manual.len() != ordinal.columns.len() || drop != DropCategory::None)
        {
            return Err("expected a single drop rule or one baseline per field");
        }
        let mut model = Self {
            offsets: Vec::with_capacity(ordinal.columns.len() + 1),
            ordinal,
            drop,
            manual: manual.into_boxed_slice(),
            unknown,
        };
        let mut start = 0usize;
        model.offsets.push(start);
        for (j, col) in model.ordinal.columns.iter().enumerate() {
            if let Some(&code) = model.manual.get(j)
                && (code >= col.width() || col.original(code).is_none())
            {
                return Err("a manual baseline must identify a frequent category");
            }
            let width = col.width() - usize::from(model.dropped(j).is_some());
            start = start.checked_add(width).ok_or("feature width overflow")?;
            model.offsets.push(start);
        }
        Ok(model)
    }

    /// Replace the automatic drop rule with a specific, ungrouped value for
    /// every feature. Removing a single member of a pool is impossible.
    pub fn with_dropped_categories(self, values: &[T]) -> Result<Self> {
        if values.len() != self.ordinal.columns.len() {
            return Err("`drop` should have length equal to the number of features");
        }
        let mut codes = Vec::with_capacity(values.len());
        for (col, value) in self.ordinal.columns.iter().zip(values) {
            let i = col
                .position(value)?
                .ok_or("drop category was not found in the training data")?;
            let code = col.code(i);
            if col.original(code).is_none() {
                return Err("cannot drop an infrequent category");
            }
            codes.push(code);
        }
        Self::with_ordinal(self.ordinal, DropCategory::None, self.unknown, codes)
    }

    /// Shared drop rule and whether unseen values are accepted. Use
    /// [`Self::drop_indices`] for per-field manual baselines.
    pub fn options(&self) -> (DropCategory, bool) {
        (self.drop, self.unknown != UnknownCategory::Error)
    }

    pub fn infrequent_indices(&self) -> Vec<Vec<usize>> {
        self.ordinal.infrequent_indices()
    }

    /// Inspect membership before applying the unknown policy or dropping a
    /// baseline. This distinguishes an absent key from a member of the pool.
    pub fn category(&self, feature: usize, value: &T) -> Result<DecodedCategory<&T>> {
        let col = self
            .ordinal
            .columns
            .get(feature)
            .ok_or("invalid feature index")?;
        Ok(match col.position(value)? {
            Some(i) => col.decode(col.code(i)),
            None => DecodedCategory::Unknown,
        })
    }

    /// Whether an unseen value maps to this field's shared code.
    pub fn maps_unknown_to_infrequent(&self, j: usize) -> bool {
        self.unknown == UnknownCategory::InfrequentIfExist
            && self
                .ordinal
                .columns
                .get(j)
                .is_some_and(|col| col.group.is_some())
    }

    /// Indices in the original vocabulary, before frequency grouping.
    pub fn drop_indices(&self) -> Option<Vec<Option<usize>>> {
        (self.drop != DropCategory::None || !self.manual.is_empty()).then(|| {
            (0..self.ordinal.columns.len())
                .map(|j| {
                    self.dropped(j)
                        .map(|k| self.ordinal.columns[j].original(k).unwrap_or(0))
                })
                .collect()
        })
    }
    pub fn categories(&self) -> impl Iterator<Item = &[T]> {
        self.ordinal.categories()
    }
    pub fn n_features_out(&self) -> usize {
        *self.offsets.last().unwrap()
    }

    /// Find all-zero blocks for one input feature, without expanding CSR.
    /// These rows may be valid baselines; interpret them with the fitted
    /// drop and unknown policies.
    pub fn empty_indicator_rows<'a>(
        &self,
        z: impl Into<Features<'a>>,
        feature: usize,
    ) -> Result<impl Iterator<Item = usize> + 'a> {
        let z = z.into();
        if z.shape().1 != self.n_features_out() || feature >= self.ordinal.columns.len() {
            return Err("one-hot feature count mismatch");
        }
        let span = self.offsets[feature]..self.offsets[feature + 1];
        Ok((0..z.shape().0).filter(move |&row| {
            let mut empty = true;
            z.visit_block(row, span.clone(), |_, v| empty &= v == 0.);
            empty
        }))
    }

    fn dropped(&self, j: usize) -> Option<usize> {
        match self.drop {
            DropCategory::None => self.manual.get(j).copied(),
            DropCategory::First => Some(0),
            DropCategory::IfBinary => (self.ordinal.columns[j].width() == 2).then_some(0),
        }
    }
    fn encode(
        &self,
        row: ndarray::ArrayView1<'_, T>,
        mut hit: impl FnMut(usize),
        unknown: &mut impl FnMut(usize),
    ) -> Result<()> {
        for (j, value) in row.iter().enumerate() {
            let col = &self.ordinal.columns[j];
            let code = match col.position(value)? {
                Some(k) => col.code(k),
                None if self.unknown != UnknownCategory::Error => {
                    unknown(j);
                    if !self.maps_unknown_to_infrequent(j) {
                        continue;
                    }
                    col.width() - 1
                }
                None => return Err("Found unknown categories during transform"),
            };
            let dropped = self.dropped(j);
            if dropped != Some(code) {
                hit(self.offsets[j] + code - usize::from(dropped.is_some_and(|d| code > d)));
            }
        }
        Ok(())
    }
    pub fn transform_sparse(&self, x: &Array2<T>) -> Result<CsrMatrix> {
        self.transform_sparse_with_unknowns(x, |_| {})
    }

    /// Emit the input column of each unknown value during the CSR pass.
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
    /// Return literal values and `None` for unknown or pooled levels. An
    /// all-zero block denotes the dropped category when there is one.
    pub fn inverse_transform<'a>(&self, z: impl Into<Features<'a>>) -> Result<Array2<Option<T>>> {
        let z = z.into();
        self.decode_block(z, 0..z.shape().1, true)
    }

    /// Recover literal levels only. Pooled codes and all-zero blocks that
    /// could denote an ignored unknown return `None`. If unknowns route to
    /// a visible pool, a dropped literal baseline is still identifiable.
    pub fn inverse_partial<'a>(&self, z: impl Into<Features<'a>>) -> Result<Array2<Option<T>>> {
        let z = z.into();
        self.decode_block(z, 0..z.shape().1, false)
    }

    /// Keep shared codes distinct from both literal labels and unknowns.
    pub fn inverse_categories<'a>(
        &self,
        z: impl Into<Features<'a>>,
    ) -> Result<Array2<DecodedCategory<&T>>> {
        let z = z.into();
        self.decode_as(z, 0..z.shape().1, true, std::convert::identity)
    }

    /// Also mark ambiguous all-zero blocks unknown, for loss-aware pipelines.
    pub fn recover_categories<'a>(
        &self,
        z: impl Into<Features<'a>>,
    ) -> Result<Array2<DecodedCategory<&T>>> {
        let z = z.into();
        self.decode_as(z, 0..z.shape().1, false, std::convert::identity)
    }

    /// The standalone inverse assumes a dropped baseline. A composition
    /// requesting unambiguous recovery must keep ignored unknowns unknown.
    pub(crate) fn decode_block(
        &self,
        z: Features<'_>,
        span: std::ops::Range<usize>,
        assume_baseline: bool,
    ) -> Result<Array2<Option<T>>> {
        self.decode_as(z, span, assume_baseline, DecodedCategory::literal)
    }

    fn decode_as<'a, U: Clone>(
        &'a self,
        z: Features<'_>,
        span: std::ops::Range<usize>,
        assume_baseline: bool,
        map: impl Fn(DecodedCategory<&'a T>) -> U,
    ) -> Result<Array2<U>> {
        let (n, width) = z.shape();
        if n == 0 || span.end > width || span.len() != self.n_features_out() {
            return Err("one-hot feature count mismatch");
        }
        let mut decoded = Array2::from_elem(
            (n, self.ordinal.columns.len()),
            map(DecodedCategory::Unknown),
        );
        for (i, mut row) in decoded.rows_mut().into_iter().enumerate() {
            // Nonzeros arrive in column order. Finalize intervening empty
            // blocks (including zero-width blocks) as we advance the cursor.
            let mut next = 0;
            let mut status = Ok(());
            let empty = |j: usize| {
                let ambiguous =
                    self.unknown != UnknownCategory::Error && !self.maps_unknown_to_infrequent(j);
                match self.dropped(j) {
                    Some(k) if assume_baseline || !ambiguous => {
                        Ok(self.ordinal.columns[j].decode(k))
                    }
                    _ if ambiguous => Ok(DecodedCategory::Unknown),
                    _ => Err("empty indicator block"),
                }
            };
            z.visit_block(i, span.clone(), |col, v| {
                if v == 0. || status.is_err() {
                    return;
                }
                if v != 1. || col < self.offsets[next] {
                    status = Err("expected at most one active indicator per feature");
                    return;
                }
                while self.offsets[next + 1] <= col {
                    match empty(next) {
                        Ok(value) => row[next] = map(value),
                        Err(e) => {
                            status = Err(e);
                            return;
                        }
                    }
                    next += 1;
                }
                let local = col - self.offsets[next];
                let code = local + usize::from(self.dropped(next).is_some_and(|d| local >= d));
                row[next] = map(self.ordinal.columns[next].decode(code));
                next += 1;
            });
            status?;
            for j in next..row.len() {
                row[j] = map(empty(j)?);
            }
        }
        Ok(decoded)
    }
}
