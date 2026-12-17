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

RandomTreesEmbedding uses all training rows and one CSR indicator per tree.
Its uniformly chosen random splits are not scikit-learn's random-target
ExtraTrees fitting procedure. Both algorithms use Rust's seeded RNG, so neither
is expected to reproduce scikit-learn's exact trees or numeric outputs.

Why is the dot product of two encoded rows a similarity measure? Each
tree's block contributes one if both points reach the same leaf and zero
otherwise. [`shared_leaf_count`](../proofs/Baselines.lean) checks that
count given the two leaf IDs per tree. For fixed splits,
[`flat_hit` and `path_reads`](../proofs/PartitionPaths.lean) connect the
preorder walk to the number of decisions and the count of sampled rows
reaching the same leaf. A row drawn three times counts three times.
[Rust tests](../tests/anomaly_forest.rs) check the actual offsets and scores.
Sampling, the path-length approximation and anomaly quality are separate.

### How many outliers does a fraction request?

With four sorted scores `[-0.8, -0.6, -0.6, -0.4]` and contamination
`0.5`, the rank is `1.5`. Both neighbors are `-0.6`, so just **one**
score falls strictly below the cutoff. For any interpolated cutoff
inside its rank bracket, the number of outliers is at most the upper
zero-based index. If the cutoff exceeds the lower score, the count
equals that upper index. [`contamination`](../proofs/PartitionPaths.lean)
uses the **computed** rank and cutoff. The [rounding example](../docs/fitted-state.md#can-a-cutoff-move-past-both-neighbors)
shows why that qualification matters.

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
Python uses `fit_with_replacement` or `fit_sparse_with_replacement`:
draw exactly `max_samples_` rows with replacement and try up to twice
the width in feature draws at each split. Both use Rust's `StdRng`.
Python keeps the original `ferrolearn-tree` 0.5.0 draws and score
rounding. When subtracting two finite endpoints overflows, replacement
draws now interpolate as `min * (1-u) + max * u` with the same `u`.
The percentile rank uses `(100 * contamination) / 100` before multiplying
by `n - 1`. Its `max_samples` takes `"auto"` or a positive
integer, capped at the training size. Unlike Python here, scikit-learn
defaults to sampling **without** replacement. Equal seeds need not select
the same rows or splits.

CSR lookup uses sorted row indices. The feature draws still include
columns with no stored values, so very wide sparse tables may take many
tries. The [restart test](../tests/isolation_state.rs) checks identical
serialized trees across formats. The [reference test](../benchmarks/tests/anomaly_reference.rs)
compares the possible scores of Rust and scikit-learn without replacement,
allowing their choices of missing direction to differ at a given seed.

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

The [partition proofs](../proofs/PartitionPaths.lean) extend this lookup
across trees. If every leaf has a training occurrence, sorting the distinct
training node IDs per tree recovers the column names (`training_catalog`,
`leaf_order`). Each query activates one increasing address per tree,
offset by the previous trees' **leaf counts** (`column_at`, `csr_order`).
Run `python benchmarks/check_partition_paths.py` to reconstruct those
columns from `apply()` and check both dense and CSR output. Python
`fit_transform` and isolation `fit_predict` use one snapshot of the
training readings, even for objects that change between conversions.

These draws use `fit_with_replacement`: all rows participate, but a split
can try the same feature twice. This is the Python binding's historical
sampling policy. Rust's `fit` shuffles the candidate features instead.
The previous Python backend, `ferrolearn-tree` 0.5.0, exposed only the
total width. A read-only iterator over `leaf_maps`, yielding `(tree, node)`
in leaf-position order, would suffice upstream. The native implementation
reads its own fitted nodes. Run `cargo test --locked --features full --test
anomaly_forest feature_draws` to compare the actual indicators against the
previous backend, including repeated features and missing readings.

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
