# Which word gets the only column?

You have four notes and space for one word in the index. One writer
repeats **red**. Two other writers each mention **blue**. The last
note is blank. Which word would help you find more notes?

| Note | Red mentions | Blue mentions | Red present | Blue present |
|---|---:|---:|---:|---:|
| red red red | 3 | 0 | 1 | 0 |
| blue | 0 | 1 | 0 | 1 |
| blue | 0 | 1 | 0 | 1 |
| *(blank)* | 0 | 0 | 0 | 0 |
| **Column sum** | **3** | **2** | **1** | **2** |

`max_features=1` keeps **red** by total count. `binary=True` gives a
word at most one vote per note **before** ranking, so **blue** wins.
Clipping the red column afterwards would never bring blue back.

Try [lesson 107 in Rust or Python](https://dmoliveira.github.io/scikit-learn-in-rust/#playbook).
In [Lean](../proofs/Baselines.lean), `term_frequency_split` separates
first mentions from repeats. `binary_budget_flip` shows exactly when a
less widespread word wins by count: its advantage in repeats has to
exceed its deficit in first mentions. Here, two extra repeats beat a
deficit of one. This argument assumes natural counts and strict wins.

## Does a blank note count?

Set `min_df=0.5`. A word now needs to occur in at least two of four
notes. Only blue qualifies, even without binary counting. Add one more
blank note and neither word meets the threshold of 2.5. The fit reports
an empty selection. A count of `1` and a fraction of `1.0` mean very
different things: one note versus every note.

Rust can keep just the training statistics. Use `true` for the third
argument to `VocabularyBuilder::new` when you also need the training
matrix, as in the lesson. Each document is read once. The builder
counts terms in provisional columns, filters them by document frequency,
then remaps the stored rows into final column order.

```rust
use sklearn_rust::feature_extraction::{
    DocumentFrequency::Fraction, HashingOptions, TermIndex, TfidfOptions,
    VocabularyBuilder,
};

fn main() -> sklearn_rust::Result<()> {
    let windows = HashingOptions::default();
    let mut train = VocabularyBuilder::new(None, false, false)?;
    for note in ["red red red", "blue", "blue", ""] {
        train.push(note, &windows)?;
    }
    let fit = train.finish(Fraction(0.5), Fraction(1.), Some(1))?;
    assert_eq!(fit.terms(), ["blue"]);
    assert_eq!(fit.document_frequencies(), [2]);
    let idf = fit.weighting(TfidfOptions::default())?;
    assert_eq!(idf.idf()[0], 1. + (5_f64 / 3.).ln());
    let (terms, counts) = fit.into_parts()?;
    assert!(counts.is_none());

    let index = TermIndex::new(terms)?;
    let mut query = index.query(false);
    for note in ["green", "blue blue", ""] {
        query.push(note, &windows)?;
    }
    let (offsets, columns, values) = query.finish()?.into_parts();
    assert_eq!(offsets, [0, 0, 1, 1]);
    assert_eq!(columns, [0]);
    assert_eq!(values, [2.]);
    Ok(())
}
```

The first and last query both have empty rows. One contains only an
unknown word; the other contains no words. The offsets preserve their
positions. Neither query changes the training count of four notes.
Smoothed inverse document frequency (IDF) for blue stays
`1 + ln((4 + 1) / (2 + 1))`.

## What if the first column must mean green?

Declare the columns before fitting. This bypasses the frequency cutoffs
and the budget, even when a word has never appeared. IDF still comes
from the training notes. Turn off normalization to see the weights.

```python
import numpy as np
from sklearn_rust import TfidfVectorizer

notes = ["red red red", "blue", "blue", ""]
order = {"green": 0, "blue": 1, "red": 2}
words = TfidfVectorizer(vocabulary=order, max_features=1, norm=None)
words.fit(iter(notes))
assert words.get_feature_names_out().tolist() == ["green", "blue", "red"]
np.testing.assert_allclose(words.idf_, 1 + np.log(5 / np.array([1, 3, 2])))
print(words.transform(["blue green", "yellow"]).round(3))
# [[2.609 1.511 0.   ]
#  [0.    0.    0.   ]]
```

If you transfer `idf_` to another vectorizer, give it the **same column
order**. A width check cannot detect a swap. With `smooth_idf=False`,
green has infinite weight. It contributes nothing while absent; when
present, the unnormalized result can contain infinity. Normalization and
finite Rust CSR reject that result.

## Where does the first word after a blank block go?

Take two columns, **blue** and **red**. Send 256 notes containing no
known words, then one with two mentions of red. How many rows should
the encoder advance before writing its first count?

```python
from sklearn_rust import CountVectorizer

words = CountVectorizer(vocabulary=["blue", "red"])
notes = ["", "yellow"] * 128 + ["red red"]
dense = words.transform(notes)
assert dense.shape == (257, 2)
assert dense[:256].sum() == 0
assert dense[-1].tolist() == [0, 2]
assert dense.nbytes == 257 * 2 * 8

csr = words.set_params(sparse_output=True).transform(notes)
assert csr.nnz == 1
assert csr.indptr[-2:].tolist() == [0, 1]
assert csr.toarray().tobytes() == dense.tobytes()
```

The first block has **zero stored entries but 256 rows**. The next
block starts at element `256 × 2 = 512`, so red lands at index 513.
Advancing by the number of hits would overwrite the first blank row.
[Lean's `query_block_offset`](../proofs/Baselines.lean) proves that
each local position lands in its block and agrees with the global
row-major index, including in a short final block.

For dense Python queries on a built-in list or tuple, the
[Rust binding](../bindings/src/features/vocabulary.rs) can count up to
256 documents at a time and write directly into an `int64` or `float64`
result. The trained weights are fixed and normalization uses only one
row. A callback can change the length of the list, so the final shape
uses the number of documents actually read. Generators still work in a
single pass. Normalized, unsmoothed TF-IDF consumes the whole input before
weighting so an earlier unseen term cannot hide a later input error.

**Try a larger width on paper.** A dense `2048 × 8192` array of eight-byte
values has 128 MiB of elements even when every row is blank. Requesting
zeroed storage can let the operating system defer committing pages.
Explicitly writing every zero can make the entire array resident.
`nbytes` counts elements in bytes; process RSS includes resident pages
from the rest of the program, too. Use `sparse_output=True` if the dense
result itself is too large.
[Compare the two ways to allocate the result](../BENCHMARKS.md#how-much-memory-does-a-dense-query-need).

## Which details matter in a comparison?

- Learned columns are sorted by name. At a tied cutoff Rust favors the
  earlier name; Python uses NumPy's `argsort` on the negated totals of
  the sorted survivors. For a portable tie decision, declare the terms.
- Python returns dense arrays by default. Use `sparse_output=True` for
  SciPy CSR. New counts use `int64`; older pickles retain floating-point
  counts. With a narrow dtype, a single count can wrap before the column
  sum. Binary `uint8` counts of one can still sum to more than 255.
- `inverse_transform` returns a term when its entries in that row add
  to a nonzero value. Two stored `uint8` counts of 129 and 127 at the
  same position still mean the word is present. A count of 1 and a
  correction of −1 cancel. Supply the original entries: once two counts
  have been stored as a single wrapped zero, the word cannot be recovered.
- Inspect `build_analyzer()` before fitting. The vectorizers share
  [word and character windows](hashing.md#inspect-the-windows-before-hashing);
  the [Indic word boundary example](../README.md#check-word-boundaries-before-training)
  shows a difference from scikit-learn.

[Replay the upstream tests](../CONTRIBUTING.md#replay-the-encoder-suite) ·
[Check training and query rows](reliability/runs/vocabulary-62131dc.txt) ·
[Compare fit and transform](../BENCHMARKS.md#which-part-of-learning-a-vocabulary-gets-faster)
