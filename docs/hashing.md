# Can two words disappear?

Imagine counting the animals in two photos. One photo contains a cat and
a dog. The other is empty. With a single signed hash column, both rows
read **zero**. Can you tell them apart?

| Photo | Cat | Dog | Signed column | Column without sign changes |
|---|---:|---:|---:|---:|
| Both animals | 1 | 1 | +1 − 1 = 0 | 2 |
| Empty | 0 | 0 | 0 | 0 |

`FeatureHasher` uses signed 32-bit MurmurHash3 with seed zero. The
magnitude modulo the width selects a column. The sign multiplies the
value. There is no training vocabulary: a new name can arrive at any
time. Different names can share a column.

```rust
use sklearn_rust::feature_extraction::FeatureHasher;

fn main() -> sklearn_rust::Result<()> {
    let rows = [[("cat", 1.), ("dog", 1.)], [("cat", 0.), ("dog", 0.)]];
    let one = FeatureHasher(1);
    let signed = one.transform_pairs(rows, true)?;
    assert_eq!(signed.to_dense().sum(), 0.);
    let (offsets, columns, values) = signed.into_parts();
    assert_eq!(offsets, [0, 1, 1]);
    assert_eq!(columns, [0]);
    assert_eq!(values, [0.]);
    assert_eq!(one.transform_pairs(rows, false)?.into_parts().2, [2.]);
    Ok(())
}
```

The first row has one **stored** zero because two nonzero readings
cancelled. The second emitted nothing. A dense row or a linear score
cannot distinguish these cases. A sparse consumer counting entries
can, until it drops explicit zeros. Neither form recovers the names.

**Try it:** change the width to 10. The cat lands in column 9 and the
dog in column 3. Turning off sign changes keeps those columns; it does
not take the absolute value of a negative input.

## Why keep the signs?

Compare the first photo with a third containing two cats. Their original
dot product is 2. Under a collision it is 4 with equal signs and 0 with
opposite signs. The mean across those two possibilities is still 2.
[Lean's `signed_bucket_average`](../proofs/Baselines.lean) proves this
identity for any two integer-valued rows with two features. It says
nothing about the accuracy of any one fixed hash.

## Does a cancelled word still count as present?

Caption the two photos `cat dog` and `""`. A search for **any** animal
should find just the first photo. What happens if you test whether its
signed count is nonzero?

```rust
use sklearn_rust::feature_extraction::{HashingOptions, HashingVectorizer};

fn main() -> sklearn_rust::Result<()> {
    let captions = ["cat dog", "", "dog dog"];
    let hash = HashingVectorizer(1);
    for (binary, expected) in [(false, [0., -2.]), (true, [1., 1.])] {
        let options = HashingOptions { binary, norm: None, ..Default::default() };
        let x = hash.transform_sparse_with(captions, options)?;
        let (offsets, _, values) = x.into_parts();
        assert_eq!(offsets, [0, 1, 1, 2]);
        assert_eq!(values, expected);
    }
    Ok(())
}
```

The middle row starts and ends at position 1: there is no entry to fill.
The first row has an entry, so binary mode replaces its **stored zero**
with one. The last row also gets one, even though the word occurred twice.
For a column receiving `p` positive and `n` negative hits, the two tests
are `p + n > 0` and `p − n ≠ 0`. [Lean proves](../proofs/Baselines.lean)
they disagree exactly when `p = n > 0`.

**Try it:** use width 10 and `norm: Some(sklearn_rust::preprocessing::Norm::L1)`.
In binary mode the two hit columns of `cat dog` now share one unit of
mass. `dog dog` puts its whole unit in one column. Normalization comes
last, so a binary transform can contain fractions.

### Inspect the windows before hashing

| Analyzer | Input | Length | Emitted windows |
|---|---|---|---|
| `word`, skip `and` | `Red and blue` | 2 | `"red blue"` |
| `char` | `A猫!` | 2 | `"a猫"`, `"猫!"` |
| `char_wb` | `A猫!` | 2 | `" a"`, `"a猫"`, `"猫!"`, `"! "` |
| `char_wb` | `猫` | 4 to 6 | `" 猫 "` once |

Use `HashingOptions::analyze` in Rust or `build_analyzer()` in Python
to inspect one document. Default [Unicode word boundaries](../README.md#check-word-boundaries-before-training)
match our fitted vectorizers. A callable analyzer receives decoded input
and takes over all preprocessing and window selection.

For a stream, pass an iterator to `transform_sparse_with` or reuse a
buffer with `stream`, `push` and `finish`. The Rust path keeps the output
and scratch space for the current document. Python uses that path for
the built-in windows with float64 output. Custom token streams and other
dtypes use `FeatureHasher`, which also buffers the contributions until
they can be cast and combined.

## Where does rounding happen?

Python defaults to numeric mappings and CSR output. With `input_type="pair"`
each row supplies `(name, value)` pairs, so a name can repeat. With
`input_type="string"` each row supplies names, each worth one. A mapping
or pair with a string value such as `("pet", "cat")` contributes one
under `pet=cat`. Unicode uses UTF-8 without normalization. A byte key
is hashed as supplied. `fit` checks settings without reading the stream.

For two occurrences of `("cat", 1.9)` with `dtype=np.int32` and
`alternate_sign=False`, each contribution truncates to 1. The result
is **2**, not `int(3.8)`. Use float output for fractional counts.
Rust accumulates `f64` in input order. Python CSR uses SciPy's duplicate
reduction; NumPy-only dense output (`sparse_output=False`) adds in
input order. Floating-point addition can depend on that order.

### What can a row tell you after the values round to zero?

Compare two encoders on three rows. The first row has a small reading, the
second a literal zero and the third two readings that cancel.

```python
import numpy as np
from sklearn_rust import DictVectorizer, FeatureHasher

rows = [{"cat": .25}, {"cat": -0.}, {"cat": 1., "dog": 1.}]
hashed = FeatureHasher(1, dtype=np.int32).transform(iter(rows))
assert hashed.indptr.tolist() == [0, 1, 1, 2]
assert hashed.data.tolist() == [0, 0]

known = DictVectorizer(dtype=np.int32).fit([{"cat": 1.}]).transform(iter(rows))
assert known.indptr.tolist() == [0, 1, 2, 3]
assert known.data.tolist() == [0, 0, 1]
```

The hash skips the literal zero **before** casting. Both `.25` and the
signed collision leave stored zeros. The dictionary keeps every reading
of `cat`, including `-0.`, and ignores the unknown `dog`. Comparing dense
rows alone would miss the difference on row two. [Lean checks](../proofs/HashRows.lean)
when filtering again after casting would remove a column from a row.

The encoder reads each record before resuming a generator. This includes
nested tag lists: `{"pet": ["cat", "cat"]}` contributes two to
`pet=cat` even if the producer clears the list at its next yield. With
`sort=False`, the [first-seen order](../proofs/FeatureRows.lean) determines
both names and values. Changing a hash encoder's settings mid-stream
affects the next call. For example, switching `sparse_output` while the
analyzer runs cannot change how the current batch is normalized.

## Check the sparse result

Run `cargo xtask reference hashing_reference`. The [recorded comparison](reliability/runs/hashing-a70feef.txt)
checks the two signs at widths 1, 257 and 262,147 on the same 65,539
rows. The wide output alone would take over 128 GiB as dense `f64`.
The [test](../benchmarks/tests/hashing_reference.rs) compares all row
boundaries, columns and value bits, including raw non-UTF-8 bytes,
empty rows, repeated names and exact cancellations.

The [text comparison](reliability/runs/documents-b531ef6.txt) checks
six more configurations on 65,539 documents. At width one, signed
counts store 7,005 zeros among 55,455 entries. Binary mode stores
the same coordinates with no zeros. The [float32 test](../tests/test_hashing_vectorizer.py)
uses 4,097 repetitions: the square 16,785,409 rounds before it enters
the double-precision sum for L2 normalization.

After `cargo xtask proofs`, run `python benchmarks/check_feature_rows.py --lean`.
The [comparison](../benchmarks/check_feature_rows.py) supplies an independent
hash table to Lean and checks every sequence of up to five tokens from a
six-word vocabulary. A separate order-sensitive reduction records the
sequence within each bucket, even when summing would hide a swap.

[Replay the Python suites](../CONTRIBUTING.md#replay-the-encoder-suite) ·
[Explore the evidence](https://dmoliveira.github.io/scikit-learn-in-rust/reliability/?model=feature_extraction.FeatureHasher) ·
[Compare dictionaries](../BENCHMARKS.md#does-streaming-feature-names-help) ·
[Compare mixed and repeated words](../BENCHMARKS.md#what-if-every-word-repeats)
