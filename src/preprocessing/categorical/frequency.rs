//! Choose the members of a shared last code independently for each column.
use super::{Column, DropCategory, Missing, OneHotEncoder, OrdinalEncoder, UnknownCategory};
use crate::{Array2, Result};

/// Keep counts at the threshold. Fractions use the entire training row count,
/// even for fields with missing or undeclared values.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MinFrequency {
    Count(usize),
    Fraction(f64),
}

/// Learn or declare the original vocabularies, then group rare levels.
/// Only the *membership* of each fitted group survives training.
///
/// ```
/// use sklearn_rust::{array, preprocessing::{CategoryOptions, DecodedCategory, MinFrequency}};
/// let orders = array![["M"], ["S"], ["M"], ["L"]];
/// let model = CategoryOptions {
///     min_frequency: Some(MinFrequency::Count(2)), ..Default::default()
/// }.fit_ordinal(&orders, Some(-1.))?;
/// let z = model.transform(&array![["L"], ["M"], ["XL"]])?;
/// assert_eq!(z, array![[1.], [0.], [-1.]]);
/// assert_eq!(model.inverse_categories(&z)?[[0, 0]], DecodedCategory::Infrequent);
/// # Ok::<_, sklearn_rust::Error>(())
/// ```
#[derive(Clone, Debug)]
pub struct CategoryOptions<T> {
    /// Vocabulary order before grouping. `None` learns sorted categories.
    pub categories: Option<Vec<Vec<T>>>,
    pub min_frequency: Option<MinFrequency>,
    /// Includes the shared category, but not ordinal missing or unknown codes.
    pub max_categories: Option<usize>,
}

impl<T> Default for CategoryOptions<T> {
    fn default() -> Self {
        Self {
            categories: None,
            min_frequency: None,
            max_categories: None,
        }
    }
}

impl<T: PartialOrd + Clone> CategoryOptions<T> {
    pub fn fit_ordinal(self, x: &Array2<T>, unknown: Option<f64>) -> Result<OrdinalEncoder<T>> {
        self.build(x, None, unknown.is_some())?.configure(unknown)
    }

    /// Missing markers are excluded from the counts and keep their own code.
    pub fn fit_ordinal_with_missing(
        self,
        x: &Array2<T>,
        detect: fn(&T) -> bool,
        code: f64,
        unknown: Option<f64>,
    ) -> Result<OrdinalEncoder<T>> {
        self.build(x, Some(Missing { detect, code }), unknown.is_some())?
            .configure(unknown)
    }

    /// Group before deciding whether a feature is binary or dropping a baseline.
    pub fn fit_one_hot(
        self,
        x: &Array2<T>,
        drop: DropCategory,
        unknown: UnknownCategory,
    ) -> Result<OneHotEncoder<T>> {
        let ordinal = self.build(x, None, unknown != UnknownCategory::Error)?;
        OneHotEncoder::with_ordinal(ordinal, drop, unknown, Vec::new())
    }

    fn build(
        self,
        x: &Array2<T>,
        missing: Option<Missing<T>>,
        allow_unknown: bool,
    ) -> Result<OrdinalEncoder<T>> {
        let rule = Rule::new(self.min_frequency, self.max_categories, x.nrows())?;
        let Some(columns) = self.categories else {
            return OrdinalEncoder::learn(x, missing, rule);
        };
        let mut model = OrdinalEncoder::from_columns(columns, missing, super::Layout::Declared)?;
        if let Some(rule) = rule {
            model.check(x)?;
            for (column, rows) in model.columns.iter_mut().zip(x.columns()) {
                let mut counts = vec![0; column.known];
                for value in rows {
                    let known = if model.missing.as_ref().is_some_and(|m| (m.detect)(value)) {
                        column.known < column.values.len()
                    } else if let Some(index) = column.position(value)? {
                        counts[index] += 1;
                        true
                    } else {
                        false
                    };
                    if !known && !allow_unknown {
                        return Err("Found unknown categories during fit");
                    }
                }
                column.group = rule.group(counts);
            }
        } else {
            model.validate_table(x, allow_unknown)?;
        }
        Ok(model)
    }
}

#[derive(Clone, Copy)]
pub(super) struct Rule {
    minimum: usize,
    limit: Option<usize>,
}

impl Rule {
    fn new(min: Option<MinFrequency>, limit: Option<usize>, rows: usize) -> Result<Option<Self>> {
        if min.is_none() && limit.is_none() {
            return Ok(None);
        }
        if limit == Some(0) {
            return Err("max_categories must be positive");
        }
        let minimum = match min {
            None => 0,
            Some(MinFrequency::Count(n)) if n > 0 => n,
            Some(MinFrequency::Fraction(f)) if 0. < f && f < 1. => {
                (f * rows as f64).ceil() as usize
            }
            _ => return Err("min_frequency must be a positive count or a fraction in (0, 1)"),
        };
        Ok(Some(Self { minimum, limit }))
    }

    pub(super) fn group(self, mut counts: Vec<usize>) -> Option<Box<Group>> {
        // A stable sort by ascending count would group earlier positions first
        // on ties. Select just the boundary using the position as a second key.
        let mut cutoff = (self.minimum, 0);
        if let Some(limit) = self.limit
            && counts.len() >= limit
            && counts.iter().filter(|&&n| n >= self.minimum).count() >= limit
        {
            if limit == 1 {
                cutoff = (usize::MAX, usize::MAX);
            } else {
                let mut ranks: Vec<_> = (0..counts.len()).collect();
                let first_kept = counts.len() - (limit - 1);
                let (_, &mut k, _) =
                    ranks.select_nth_unstable_by_key(first_kept, |&i| (counts[i], i));
                cutoff = (counts[k], k);
            }
        }
        // Reuse the histogram for the forward map. The reverse map has one
        // entry per retained position, in vocabulary order, never count order.
        for (i, count) in counts.iter_mut().enumerate() {
            *count = usize::from((*count, i) < cutoff);
        }
        Group::from_mask(counts)
    }
}

#[derive(Clone)]
pub(super) struct Group {
    codes: Box<[usize]>,
    retained: Box<[usize]>,
}

impl Group {
    fn from_mask(mut mask: Vec<usize>) -> Option<Box<Self>> {
        let pooled = mask.iter().sum::<usize>();
        if pooled == 0 {
            return None;
        }
        let last = mask.len() - pooled;
        let mut retained = Vec::with_capacity(last);
        for (i, entry) in mask.iter_mut().enumerate() {
            if *entry == 0 {
                *entry = retained.len();
                retained.push(i);
            } else {
                *entry = last;
            }
        }
        Some(Box::new(Self {
            codes: mask.into_boxed_slice(),
            retained: retained.into_boxed_slice(),
        }))
    }
}

impl<T> Column<T> {
    pub(super) fn width(&self) -> usize {
        self.group
            .as_ref()
            .map_or(self.known, |g| g.retained.len() + 1)
    }

    pub(super) fn code(&self, index: usize) -> usize {
        self.group.as_ref().map_or(index, |g| g.codes[index])
    }

    pub(super) fn original(&self, code: usize) -> Option<usize> {
        match &self.group {
            None => Some(code),
            Some(group) => group.retained.get(code).copied(),
        }
    }

    pub(super) fn infrequent(&self) -> Vec<usize> {
        let Some(group) = &self.group else {
            return Vec::new();
        };
        group
            .codes
            .iter()
            .enumerate()
            .filter_map(|(i, &code)| (code == group.retained.len()).then_some(i))
            .collect()
    }
}

impl<T> OrdinalEncoder<T> {
    /// Original positions sharing the final ordinary code, per column.
    pub fn infrequent_indices(&self) -> Vec<Vec<usize>> {
        self.columns.iter().map(Column::infrequent).collect()
    }

    pub fn has_infrequent(&self) -> bool {
        self.columns.iter().any(|c| c.group.is_some())
    }

    pub(super) fn restore_groups(&mut self, positions: Vec<Vec<usize>>) -> Result<()> {
        if positions.len() != self.columns.len() {
            return Err("expected one infrequent list per column");
        }
        for (column, indices) in self.columns.iter_mut().zip(positions) {
            if indices.is_empty() {
                continue;
            }
            if !indices.is_sorted_by(|a, b| a < b) || indices.last().unwrap() >= &column.known {
                return Err("invalid infrequent positions");
            }
            let mut mask = vec![0; column.known];
            for i in indices {
                mask[i] = 1;
            }
            column.group = Group::from_mask(mask);
        }
        Ok(())
    }
}
