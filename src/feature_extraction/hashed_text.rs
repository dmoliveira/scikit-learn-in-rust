//! Analyze one document, add its signed counts, then normalize that row.
use super::{hashing::Buckets, words};
use crate::{Matrix, Result, csr::CsrMatrix, preprocessing::Norm};
use std::{borrow::Cow, collections::HashSet};

/// The units of a text window. Character windows count Unicode scalars.
#[derive(Clone, Copy)]
pub enum HashAnalyzer {
    Word,
    Char,
    /// Pad each whitespace-delimited word with one space at each edge.
    CharWb,
}

/// Select tokens and decide how to combine their contributions.
#[derive(Clone)]
pub struct HashingOptions {
    pub analyzer: HashAnalyzer,
    pub lowercase: bool,
    /// Inclusive minimum and maximum lengths.
    pub ngram_range: (usize, usize),
    /// Removed before building word windows.
    pub stop_words: HashSet<String>,
    pub alternate_sign: bool,
    /// One per occupied bucket, even if opposite signs cancelled.
    pub binary: bool,
    pub norm: Option<Norm>,
}

impl Default for HashingOptions {
    fn default() -> Self {
        Self {
            analyzer: HashAnalyzer::Word,
            lowercase: true,
            ngram_range: (1, 1),
            stop_words: HashSet::new(),
            alternate_sign: true,
            binary: false,
            norm: Some(Norm::L2),
        }
    }
}

impl HashingOptions {
    pub(super) fn validate(&self) -> Result<()> {
        let (min, max) = self.ngram_range;
        if min == 0 || min > max {
            return Err("expected positive, ordered window lengths");
        }
        Ok(())
    }

    /// Inspect the exact strings sent to the hash function for one document.
    pub fn analyze(&self, document: &str) -> Result<Vec<String>> {
        self.validate()?;
        let mut tokens = Vec::new();
        self.visit(document, |token| tokens.push(token.to_owned()));
        Ok(tokens)
    }

    pub(super) fn visit(&self, document: &str, mut emit: impl FnMut(&str)) {
        let text = if self.lowercase {
            Cow::Owned(document.to_lowercase())
        } else {
            Cow::Borrowed(document)
        };
        let (min, max) = self.ngram_range;
        match self.analyzer {
            HashAnalyzer::Word => {
                let terms = words(&text).filter(|&term| !self.stop_words.contains(term));
                if max == 1 {
                    terms.for_each(emit);
                    return;
                }
                let terms = terms.collect::<Vec<_>>();
                let mut phrase = String::new();
                for n in min..=max.min(terms.len()) {
                    for window in terms.windows(n) {
                        phrase.clear();
                        phrase.push_str(window[0]);
                        for word in &window[1..] {
                            phrase.push(' ');
                            phrase.push_str(word);
                        }
                        emit(&phrase);
                    }
                }
            }
            HashAnalyzer::Char => {
                // Replace runs of two or more spaces, but keep a lone tab.
                let mut folded = String::new();
                let mut chars = text.chars().peekable();
                while let Some(c) = chars.next() {
                    if whitespace(c) && chars.peek().is_some_and(|&next| whitespace(next)) {
                        while chars.next_if(|&next| whitespace(next)).is_some() {}
                        folded.push(' ');
                    } else {
                        folded.push(c);
                    }
                }
                character_windows(&folded, min, max, &mut emit);
            }
            HashAnalyzer::CharWb => {
                let mut padded = String::new();
                for word in text.split(whitespace).filter(|w| !w.is_empty()) {
                    padded.clear();
                    padded.push(' ');
                    padded.push_str(word);
                    padded.push(' ');
                    // A word shorter than the smallest window contributes once.
                    let len = padded.chars().count();
                    character_windows(&padded, min.min(len), max.min(len), &mut emit);
                }
            }
        }
    }
}

fn whitespace(c: char) -> bool {
    c.is_whitespace() || matches!(c, '\u{1c}'..='\u{1f}')
}

fn character_windows(text: &str, min: usize, max: usize, emit: &mut impl FnMut(&str)) {
    let boundaries = || text.char_indices().map(|(i, _)| i).chain([text.len()]);
    for n in min..=max.min(text.chars().count()) {
        for (start, end) in boundaries().zip(boundaries().skip(n)) {
            emit(&text[start..end]);
        }
    }
}

/// A fixed-width, vocabulary-free text projection.
pub struct HashingVectorizer(pub usize);

impl HashingVectorizer {
    pub fn transform(&self, docs: &[impl AsRef<str>]) -> Result<Matrix> {
        if docs.is_empty() && self.0 != 0 {
            return Ok(Matrix::zeros((0, self.0)));
        }
        self.transform_sparse(docs).map(|x| x.to_dense())
    }

    pub fn transform_sparse(&self, docs: &[impl AsRef<str>]) -> Result<CsrMatrix> {
        self.transform_sparse_with(docs, HashingOptions::default())
    }

    /// Consume even a one-shot document source, with no fitted vocabulary.
    ///
    /// ```
    /// use sklearn_rust::feature_extraction::{HashingOptions, HashingVectorizer};
    /// let binary = HashingOptions { binary: true, norm: None, ..Default::default() };
    /// let x = HashingVectorizer(1).transform_sparse_with(["cat dog", ""], binary)?;
    /// assert_eq!(x.into_parts(), (vec![0, 1, 1], vec![0], vec![1.]));
    /// # Ok::<(), &'static str>(())
    /// ```
    pub fn transform_sparse_with(
        &self,
        docs: impl IntoIterator<Item = impl AsRef<str>>,
        options: HashingOptions,
    ) -> Result<CsrMatrix> {
        let mut stream = self.stream(options)?;
        for doc in docs {
            stream.push(doc.as_ref());
        }
        stream.finish()
    }

    /// Reuse a borrowed input buffer as soon as `push` or `push_tokens` returns.
    pub fn stream(&self, options: HashingOptions) -> Result<DocumentHasher> {
        options.validate()?;
        let buckets = Buckets::new(self.0, options.alternate_sign)?;
        Ok(DocumentHasher { options, buckets })
    }
}

/// One output matrix under construction. Stores no documents or token strings.
pub struct DocumentHasher {
    options: HashingOptions,
    buckets: Buckets,
}

impl DocumentHasher {
    pub fn push(&mut self, doc: &str) {
        self.options
            .visit(doc, |word| self.buckets.add(word.as_bytes(), 1.));
        self.end_row();
    }

    /// Hash one document's final tokens exactly as supplied. No case
    /// conversion, tokenization, stop-word removal, or window generation
    /// is performed. Each token occurrence contributes once, and the
    /// stream's sign, binary and normalization settings still apply.
    ///
    /// An empty iterator adds an empty row. The input can be reused as soon
    /// as this method returns.
    ///
    /// ```
    /// use sklearn_rust::feature_extraction::{HashingOptions, HashingVectorizer};
    /// let options = HashingOptions { binary: true, norm: None, ..Default::default() };
    /// let mut stream = HashingVectorizer(1).stream(options)?;
    /// stream.push_tokens(["dog", "cat"]);
    /// stream.push_tokens([] as [&str; 0]);
    /// assert_eq!(stream.finish()?.into_parts(), (vec![0, 1, 1], vec![0], vec![1.]));
    /// # Ok::<(), sklearn_rust::Error>(())
    /// ```
    pub fn push_tokens(&mut self, tokens: impl IntoIterator<Item = impl AsRef<str>>) {
        for token in tokens {
            self.buckets.add(token.as_ref().as_bytes(), 1.);
        }
        self.end_row();
    }

    fn end_row(&mut self) {
        let row = self.buckets.end_row();
        if self.options.binary {
            row.fill(1.);
        }
        // Counts are bounded by the number of emitted terms. Use the same
        // column-order division as sparse text normalization, including zeros.
        let scale = match self.options.norm {
            None => return,
            Some(Norm::L1) => row.iter().map(|v| v.abs()).sum(),
            Some(Norm::L2) => row.iter().map(|v| v * v).sum::<f64>().sqrt(),
            Some(Norm::Max) => row.iter().fold(0_f64, |m, v| m.max(v.abs())),
        };
        if scale > 0. {
            for value in row {
                *value /= scale;
            }
        }
    }

    pub fn finish(self) -> Result<CsrMatrix> {
        self.buckets.finish()
    }
}
