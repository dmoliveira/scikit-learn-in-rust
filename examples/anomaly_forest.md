# Isolation forest on a local dataset

Run `cargo run --locked --example anomaly_forest -- /path/to/numeric.csv` on
an existing local dataset. The CSV must have a header and only numeric
features. Write `NaN` for missing readings. Blank fields, infinities,
labels and quoted fields are not supported. Remove
identifiers and label columns beforehand. The example prints up to ten rows
with the lowest scores and uses the whole file in memory; use a small file.
It requires no network. Results are exploratory rankings, not verified anomaly
labels, and depend on the choice and representation of features.

Here each isolation tree samples without replacement (default min(256, n)), chooses
a random nonconstant feature and a uniform split between its observed extremes,
and stops at ceil(log2(sample size)). The score is
`-2^(-mean(depth + c(leaf size))/c(sample size))`; for n > 2,
`c(n) = 2(ln(n-1) + Euler's constant) - 2(n-1)/n`, with c(1)=0 and c(2)=1.
The singleton score is defined as -0.5. Automatic contamination uses offset
-0.5; a specified contamination uses the linearly interpolated training-score
quantile. A decision below zero is an outlier; ties are inliers.

RandomTreesEmbedding encodes each row with one CSR indicator per tree.
Its uniformly chosen random splits are not scikit-learn's random-target
ExtraTrees fitting procedure. Both algorithms use Rust's seeded RNG, so neither
is expected to reproduce scikit-learn's exact trees or numeric outputs.

Why is the dot product of two encoded rows a similarity measure? Each
tree's block contributes one if both points reach the same leaf and zero
otherwise. [`shared_leaf_count`](../proofs/Baselines.lean) checks that
count given the two leaf IDs per tree. [Rust tests](../tests/anomaly_forest.rs)
check the actual CSR offsets, paths and contamination ties. The proof does
not cover sampling, the path-length approximation or anomaly quality.

## Can a missing reading be an outlier?

Train one tree on `1, 0, 0, 0`. Ask about an unknown reading. Now replace
the **training** 1 with a missing value and repeat. What changes?

```python
from pickle import dumps, loads
import numpy as np
from scipy.sparse import csr_array
from sklearn_rust import IsolationForest

query = [[0.], [1.], [np.nan]]
for first in [1., np.nan]:
    x = csr_array([[first], [0.], [0.], [0.]])
    tree = IsolationForest(n_estimators=1, random_state=0).fit(x)
    saved = loads(dumps(tree))
    print(saved.predict(query).tolist(), saved.score_samples(query).round(6).tolist())
# [1, -1, 1]  [-0.43766, -0.687744, -0.43766]
# [1, -1, -1] [-0.43766, -0.687744, -0.687744]
```

For this seed the sample has three zeros and one exceptional reading.
In the first fit no missing value was observed. A new NaN joins the
larger child, the three zeros (right on a size tie). Its path length
is `1 + c(3)`. In the second fit a split at 0 sends all missing values
right. The NaN reaches a singleton at depth **1**, just like a new 1.
The shorter path puts its score below the −0.5 offset.

When a candidate feature contains NaNs, the tree draws a side for them
together. Sending the missing row left in the second example would leave
no right child, so that candidate fails. An all-missing column cannot
split. An unstored CSR entry always means **observed zero**.

### Does the storage format matter?

Hold the four readings fixed and vary only how they are stored. Here
is the number of one-tree **scikit-learn 1.10.0** fits that split the
root across seeds 0–31:

| Training column | Dense | CSR | CSC |
|---|---:|---:|---:|
| 1, 0, 0, 0 | 32 | 32 | 32 |
| NaN, 0, 0, 0 | 12 | 0 | 0 |

The reference accepts both formats, but its [sparse partitioner](https://github.com/scikit-learn/scikit-learn/blob/1.10.0/sklearn/tree/_partitioner.pyx#L549-L557)
does not count missing values. Switching **query** format left all scores
unchanged. The Rust implementation keeps the same fitted partitions
for equivalent dense and CSR training data, including stored NaNs. Keep
this difference in mind when comparing scores across implementations.
Run `python -m pytest -q tests/test_isolation_forest.py` to reproduce
the [storage comparison](../tests/test_isolation_forest.py).

Rust's `fit` and `fit_sparse` shuffle rows and features without replacement.
Python uses those paths with `bootstrap=False`. The default `bootstrap=True`
draws exactly `max_samples_` rows with replacement and tries up to twice the
width in feature draws at each split. It preserves seeded Python fits and
is the default for older pickles. Both paths use Rust's `StdRng`.
Python accepts `"auto"` or a positive integer for `max_samples`, capped at
the training size. A fraction in `(0, 1]` rounds down and must select at
least one row. Set `bootstrap=False` to use the same
row sampling policy as scikit-learn's default. Equal seeds need not select
the same rows or splits.

CSR lookup uses sorted row indices. The feature draws still include
columns with no stored values, so very wide sparse tables may take many
tries. The [restart test](../tests/isolation_state.rs) checks identical
serialized trees across formats. The [reference test](../benchmarks/tests/anomaly_reference.rs)
compares the possible scores of Rust and scikit-learn without replacement,
allowing their choices of missing direction to differ at a given seed.

## Which columns can each tree use?

Here each tree sees ten rows and three of the seven features. The indices
refer to the original input. Pass all seven columns when scoring new rows.

```python
import numpy as np
from sklearn_rust import IsolationForest

x = np.arange(140.).reshape(20, 7)
forest = IsolationForest(n_estimators=2, max_samples=.5, max_features=.5,
                         bootstrap=False, random_state=42).fit(x)
assert forest.max_samples_ == 10
assert [ids.tolist() for ids in forest.estimators_features_] == [[5, 6, 0], [0, 2, 1]]
```

`max_features=1` selects one column. The default `1.0` selects all columns
and preserves the original seeded fits. Fractions round down to at least
one column. For integer seeds the feature subsets match scikit-learn’s
draw order. A separate random stream controls row draws and splits.

Rust’s `fit_with_options(&x, false, Some(3))` and `fit_sparse_with_options`
take a column count. `feature_subsets()` returns `None` at full width.
The tree stores original column indices, so neither training nor scoring
needs a copy of each tree’s input matrix.
See [how half-width trees ranked anomalies on AnnThyroid and Shuttle](../docs/research/isolation-sampling.md#what-if-each-tree-sees-half-the-columns).

## Which tree owns column three?

Train two depth-two trees on the four readings `0, 1, 2, 3`. Both seeds
below give **seven** output columns. Which tree owns column 3, counting
from zero? Read the node numbers from left to right. A split gets a node
number, but only leaves get columns.

| Seed | Tree 0 leaf nodes | Tree 1 leaf nodes | Column 3 | Active columns for 0 | Active columns for a new 1.25 |
|---:|---|---|---|---|---|
| 4 | 2, 3, 5, 6 | 1, 3, 4 | tree 0, node 6 | 0, 4 | 1, 5 |
| 5 | 1, 3, 4 | 2, 3, 5, 6 | tree 1, node 2 | 0, 3 | 1, 5 |

Even the **same** active columns can mean different things. For 1.25 the
second active feature is `randomtreesembedding_1_3` with seed 4, but
`randomtreesembedding_1_5` with seed 5. Swapping fitted encoders under a
linear model would silently change what its sixth coefficient measures.

```sh
cargo test --locked --test anomaly_forest the_same_seven_columns
```

Rust's `columns()` yields the fitted `(tree, node)` pairs. `apply_nodes()`
returns the node IDs reached by each row; `apply()` gives the compact
zero-based rank within each tree. [Lean checks](../proofs/Baselines.lean)
that looking up that rank recovers the reached node (`leaf_column_node`).
Python's `apply()` reports node IDs, just like the names. Supply **one**
input name to `get_feature_names_out` here because there was one sensor.

Fit on a sparse column, reload, and query a dense row. The implicit zero
at the start of training is a reading, so the seed-4 columns above still
describe the same two leaves.

```python
from pickle import dumps, loads
from scipy.sparse import csr_array
from sklearn_rust import RandomTreesEmbedding

rows = csr_array([[0.], [1.], [2.], [3.]])
fit = RandomTreesEmbedding(2, max_depth=2, random_state=4).fit(rows)
saved = loads(dumps(fit))
active = saved.transform([[1.25]]).indices
print(active.tolist(), saved.get_feature_names_out()[active].tolist())
# [1, 5] ['randomtreesembedding_0_3', 'randomtreesembedding_1_3']
```

Sparse inputs must be finite. At training time, the index of nonzero
columns lets a tree skip a scan when a drawn feature is always zero.
The draw still counts toward the limit of twice the input width. A very
wide, nearly empty matrix can therefore require many draws. The shuffled
Rust method also stores a permutation of all features. Neither method
stores the training matrix in the fitted model. Reloading validates node
links, feature indices, leaf counts and ranks before rebuilding the column
offsets.

These draws use `fit_with_replacement`: all rows participate, but a split
can try the same feature twice. This is the Python binding's historical
sampling policy. Rust's `fit` shuffles the candidate features instead.
The previous Python backend, `ferrolearn-tree` 0.5.0, exposed only the
total width. A read-only iterator over `leaf_maps`, yielding `(tree, node)`
in leaf-position order, would suffice upstream. The native implementation
reads its own fitted nodes. Run `cargo test --locked --features full --test
anomaly_forest feature_draws` to compare the actual indicators against the
previous backend, including repeated features and missing readings.

## Can a single row carry half the weight?

For readings `0, 0, 0, 1`, a cut can only separate the last reading.
With `min_weight_fraction_leaf=0.5` and unit weights the tree stays
at its root. Give the last reading a weight of 3. Both children now
have weight 3, so the split is allowed. Set `min_samples_leaf=2` and it
is blocked again: the right child contains just one row.

Rust's `RandomTreesEmbedding::fit_with_options` accepts `EmbeddingOptions`
and optional sample weights. The limits work with either feature sampling
policy. Python accepts both settings in the constructor and `sample_weight`
in `fit` and `fit_transform`. Weights must be finite and nonnegative with
a finite, positive sum. A zero-weight row is encoded but cannot set a
threshold or count toward a split. Fractional sample limits in Python
round up using the original input size. [Try the boundary cases](../tests/test_tree_embedding.py).

## Bundled digits reference

The ignored Rust/PyO3 reference test can be reproduced in the repository's
configured reference environment with `cargo xtask reference anomaly_reference`.
It uses scikit-learn's bundled digits data (no download): scanning a prefix in
dataset order, it trains on the first 300 non-9 rows, then evaluates the next
100 non-9 rows and 30 digit-9 rows, all disjoint from training. Digit 9 is
treated as the novelty class. With 100 trees, 128 samples per tree, and seed
42, a local run measured ROC AUC of **0.665667** for native and **0.729667**
for scikit-learn, using negative `score_samples` as the anomaly score. AUC is
the fraction of anomaly/normal pairs correctly ranked, counting ties as half.
This is one bounded, ordered split, not a general performance estimate.

On the same holdout, 10 depth-4 embedding trees produced native shape
130 × 143 and scikit-learn shape 130 × 141; each had 1,300 stored entries.
Different tree-building procedures need not produce the same columns or scores.
To check the encoding separately, the reference fits scikit-learn's
`OneHotEncoder` on the **training** leaf IDs from each Rust split policy.
It compares every column label, row offset and active index on the holdout.
