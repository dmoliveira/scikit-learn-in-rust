//! CountVectorizer and TfidfVectorizer share provisional columns, filtering and reordering.
use super::{HashingOptions, TfidfOptions, TfidfTransformer};
use crate::{Result, Vector, csr::CsrMatrix};
use std::{cmp::Reverse, collections::HashMap};

/// Inclusive document-frequency bound. Empty documents count in the denominator.
#[derive(Clone, Copy)]
pub enum DocumentFrequency {
    Count(usize),
    Fraction(f64),
}

impl DocumentFrequency {
    fn threshold(self, rows: usize) -> Result<f64> {
        match self {
            Self::Count(n) if n > 0 => Ok(n as f64),
            Self::Fraction(f) if (0. ..=1.).contains(&f) => Ok(f * rows as f64),
            _ => Err("expected a positive document count or a fraction in [0, 1]"),
        }
    }
}

/// Immutable lookup in output-column order. Only strings, never hash table
/// iteration order or a process-specific hash seed, belong in a checkpoint.
#[derive(Clone)]
pub struct TermIndex(HashMap<String, usize>);

impl TermIndex {
    pub fn new(terms: Vec<String>) -> Result<Self> {
        if terms.is_empty() {
            return Err("empty vocabulary passed to fit");
        }
        let mut index = HashMap::with_capacity(terms.len());
        for (j, term) in terms.into_iter().enumerate() {
            if index.insert(term, j).is_some() {
                return Err("duplicate term in vocabulary");
            }
        }
        Ok(Self(index))
    }

    pub fn terms(&self) -> Vec<&str> {
        let mut terms = vec![""; self.0.len()];
        for (term, &j) in &self.0 {
            terms[j] = term;
        }
        terms
    }

    pub fn width(&self) -> usize {
        self.0.len()
    }

    pub fn query(&self, binary: bool) -> TermQuery<'_> {
        TermQuery::new(Lookup::Index(self), binary)
    }
}

#[derive(Default)]
struct Tally {
    current: usize,
    documents: usize,
    total: usize,
}

struct Rows {
    offsets: Vec<usize>,
    indices: Vec<usize>,
    values: Vec<f64>,
}

impl Rows {
    fn new() -> Self {
        Self {
            offsets: vec![0],
            indices: Vec::new(),
            values: Vec::new(),
        }
    }

    fn end(&mut self) {
        self.offsets.push(self.indices.len());
    }

    fn matrix(self, width: usize) -> Result<CsrMatrix> {
        CsrMatrix::new(
            (self.offsets.len() - 1, width),
            self.offsets,
            self.indices,
            self.values,
        )
    }

    // Compact in place: the write cursor never overtakes the start of the
    // next unread row. A discarded term has no destination.
    fn remap(&mut self, destinations: &[Option<usize>]) {
        let mut scratch = Vec::new();
        let (mut start, mut write) = (0, 0);
        for end in &mut self.offsets[1..] {
            for p in start..*end {
                if let Some(j) = destinations[self.indices[p]] {
                    scratch.push((j, self.values[p]));
                }
            }
            start = *end;
            scratch.sort_unstable_by_key(|pair| pair.0);
            for (j, value) in scratch.drain(..) {
                self.indices[write] = j;
                self.values[write] = value;
                write += 1;
            }
            *end = write;
        }
        self.indices.truncate(write);
        self.values.truncate(write);
    }
}

/// Count a stream without retaining documents. Set `retain_counts` only
/// when the training matrix is needed. A fixed vocabulary bypasses pruning.
///
/// ```
/// use sklearn_rust::feature_extraction::{DocumentFrequency::*, HashingOptions, VocabularyBuilder};
/// for (binary, word) in [(false, "red"), (true, "blue")] {
///     let mut counter = VocabularyBuilder::new(None, binary, true)?;
///     for doc in ["red red red", "blue", "blue"] {
///         counter.push(doc, &HashingOptions::default())?;
///     }
///     let fit = counter.finish(Count(1), Fraction(1.), Some(1))?;
///     assert_eq!(fit.terms(), [word]);
/// }
/// # Ok::<(), &'static str>(())
/// ```
pub struct VocabularyBuilder {
    index: TermIndex,
    fixed: bool,
    binary: bool,
    tallies: Vec<Tally>,
    touched: Vec<usize>,
    rows: usize,
    counts: Option<Rows>,
}

impl VocabularyBuilder {
    pub fn new(terms: Option<Vec<String>>, binary: bool, retain_counts: bool) -> Result<Self> {
        let fixed = terms.is_some();
        let index = match terms {
            Some(terms) => TermIndex::new(terms)?,
            None => TermIndex(HashMap::new()),
        };
        Ok(Self {
            tallies: (0..index.0.len()).map(|_| Tally::default()).collect(),
            index,
            fixed,
            binary,
            touched: Vec::new(),
            rows: 0,
            counts: retain_counts.then(Rows::new),
        })
    }

    fn add(&mut self, term: &str) {
        let j = match self.index.0.get(term) {
            Some(&j) => j,
            None if self.fixed => return,
            None => {
                let j = self.tallies.len();
                self.index.0.insert(term.to_owned(), j);
                self.tallies.push(Tally::default());
                j
            }
        };
        let count = &mut self.tallies[j].current;
        if *count == 0 {
            self.touched.push(j);
        }
        *count += 1;
    }

    fn end_row(&mut self) {
        self.rows += 1;
        for j in self.touched.drain(..) {
            let tally = &mut self.tallies[j];
            let count = if self.binary { 1 } else { tally.current };
            tally.current = 0;
            tally.documents += 1;
            tally.total += count;
            if let Some(x) = &mut self.counts {
                x.indices.push(j);
                x.values.push(count as f64);
            }
        }
        if let Some(x) = &mut self.counts {
            x.end();
        }
    }

    /// Use the same word or character windows as hashing. Only the analysis
    /// fields of `windows` apply; no sign changes or normalization are made.
    pub fn push(&mut self, document: &str, windows: &HashingOptions) -> Result<()> {
        windows.validate()?;
        windows.visit(document, |term| self.add(term));
        self.end_row();
        Ok(())
    }

    pub fn push_tokens(&mut self, terms: impl IntoIterator<Item = impl AsRef<str>>) {
        for term in terms {
            self.add(term.as_ref());
        }
        self.end_row();
    }

    /// Filter by document frequency, then budget by total counts. Native
    /// ties prefer the lexicographically earlier term, independent of row order.
    pub fn finish(
        self,
        minimum: DocumentFrequency,
        maximum: DocumentFrequency,
        limit: Option<usize>,
    ) -> Result<VocabularyFit> {
        let low = minimum.threshold(self.rows)?;
        let high = maximum.threshold(self.rows)?;
        if limit == Some(0) {
            return Err("max_features must be positive");
        }
        if self.tallies.is_empty() {
            return Err("empty vocabulary; perhaps the documents only contain stop words");
        }
        if !self.fixed && low > high {
            return Err("max_df corresponds to < documents than min_df");
        }
        let mut terms: Vec<_> = self
            .index
            .0
            .into_iter()
            .filter(|&(_, j)| {
                self.fixed || (low..=high).contains(&(self.tallies[j].documents as f64))
            })
            .collect();
        if terms.is_empty() {
            return Err("After pruning, no terms remain. Try a lower min_df or a higher max_df.");
        }
        if self.fixed {
            terms.sort_unstable_by_key(|&(_, j)| j);
        } else {
            if let Some(k) = limit.filter(|&k| k < terms.len()) {
                terms.select_nth_unstable_by(k, |(a, i), (b, j)| {
                    (Reverse(self.tallies[*i].total), a).cmp(&(Reverse(self.tallies[*j].total), b))
                });
                terms.truncate(k);
            }
            terms.sort_unstable_by(|a, b| a.0.cmp(&b.0));
        }
        let (terms, source): (Vec<_>, Vec<_>) = terms.into_iter().unzip();
        let mut counts = self.counts;
        if let Some(x) = &mut counts {
            let mut destinations = vec![None; self.tallies.len()];
            for (j, &i) in source.iter().enumerate() {
                destinations[i] = Some(j);
            }
            x.remap(&destinations);
        }
        Ok(VocabularyFit {
            rows: self.rows,
            terms,
            documents: source.iter().map(|&i| self.tallies[i].documents).collect(),
            totals: source.iter().map(|&i| self.tallies[i].total).collect(),
            counts,
        })
    }
}

/// Training statistics in final column order, before any IDF weighting.
pub struct VocabularyFit {
    rows: usize,
    terms: Vec<String>,
    documents: Vec<usize>,
    totals: Vec<usize>,
    counts: Option<Rows>,
}

impl VocabularyFit {
    pub fn terms(&self) -> &[String] {
        &self.terms
    }

    pub fn document_frequencies(&self) -> &[usize] {
        &self.documents
    }

    pub fn totals(&self) -> &[usize] {
        &self.totals
    }

    /// Column ids and counts in document order. Narrow output types can
    /// round each row before taking the column sum used for a cutoff.
    pub fn entries(&self) -> Option<(&[usize], &[f64])> {
        self.counts
            .as_ref()
            .map(|x| (x.indices.as_slice(), x.values.as_slice()))
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn weighting(&self, options: TfidfOptions) -> Result<TfidfTransformer> {
        if self.rows == 0 {
            return Err("expected at least one training document");
        }
        let df = if options.use_idf {
            Vector::from_iter(self.documents.iter().map(|&n| n as f64))
        } else {
            Vector::zeros(0)
        };
        Ok(TfidfTransformer::from_df(
            self.rows,
            self.terms.len(),
            df,
            options,
        ))
    }

    /// For callers with a different cutoff tie rule. The selected columns
    /// are always kept in vocabulary order, not descending frequency order.
    pub fn select(&mut self, columns: &[usize]) -> Result<()> {
        if columns.is_empty()
            || columns.iter().any(|&j| j >= self.terms.len())
            || !columns.is_sorted_by(|a, b| a < b)
        {
            return Err("expected nonempty, increasing vocabulary positions");
        }
        let mut destinations = vec![None; self.terms.len()];
        for (j, &i) in columns.iter().enumerate() {
            destinations[i] = Some(j);
        }
        if let Some(x) = &mut self.counts {
            x.remap(&destinations);
        }
        self.terms = columns
            .iter()
            .map(|&i| std::mem::take(&mut self.terms[i]))
            .collect();
        self.documents = columns.iter().map(|&i| self.documents[i]).collect();
        self.totals = columns.iter().map(|&i| self.totals[i]).collect();
        Ok(())
    }

    /// The matrix is absent for a fit-only pass or a zero-row stream with
    /// declared columns. A validated native CSR always has at least one row.
    pub fn into_parts(self) -> Result<(Vec<String>, Option<CsrMatrix>)> {
        let counts = self
            .counts
            .filter(|_| self.rows != 0)
            .map(|x| x.matrix(self.terms.len()))
            .transpose()?;
        Ok((self.terms, counts))
    }
}

enum Lookup<'a> {
    Index(&'a TermIndex),
    Sorted(&'a [String]),
}

/// Transform against frozen columns using scratch space for just one row.
pub struct TermQuery<'a> {
    lookup: Lookup<'a>,
    binary: bool,
    row: Vec<usize>,
    counts: Rows,
}

impl<'a> TermQuery<'a> {
    fn new(lookup: Lookup<'a>, binary: bool) -> Self {
        Self {
            lookup,
            binary,
            row: Vec::new(),
            counts: Rows::new(),
        }
    }

    pub(super) fn sorted(terms: &'a [String], binary: bool) -> Self {
        Self::new(Lookup::Sorted(terms), binary)
    }

    fn add(&mut self, term: &str) {
        let column = match self.lookup {
            Lookup::Index(index) => index.0.get(term).copied(),
            Lookup::Sorted(terms) => terms.binary_search_by(|s| s.as_str().cmp(term)).ok(),
        };
        if let Some(j) = column {
            self.row.push(j);
        }
    }

    fn end_row(&mut self) {
        self.row.sort_unstable();
        for group in self.row.chunk_by(|a, b| a == b) {
            self.counts.indices.push(group[0]);
            self.counts
                .values
                .push(if self.binary { 1. } else { group.len() as f64 });
        }
        self.row.clear();
        self.counts.end();
    }

    pub fn push(&mut self, document: &str, windows: &HashingOptions) -> Result<()> {
        windows.validate()?;
        windows.visit(document, |term| self.add(term));
        self.end_row();
        Ok(())
    }

    pub fn push_tokens(&mut self, terms: impl IntoIterator<Item = impl AsRef<str>>) {
        for term in terms {
            self.add(term.as_ref());
        }
        self.end_row();
    }

    pub fn rows(&self) -> usize {
        self.counts.offsets.len() - 1
    }

    pub fn finish(self) -> Result<CsrMatrix> {
        let width = match self.lookup {
            Lookup::Index(index) => index.0.len(),
            Lookup::Sorted(terms) => terms.len(),
        };
        self.counts.matrix(width)
    }
}
