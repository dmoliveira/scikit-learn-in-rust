# Why can two trees go right and disagree?

Start with the [house-price comparison](benchmarks/README.md). Keep the
scikit-learn forest fixed. What if each Rust tree had trained on exactly
the rows its counterpart drew, with exactly the same multiplicities?

| Forest | RMSE against 2,000 targets ↓ | RMSE against scikit-learn predictions ↓ |
|---|---:|---:|
| Rust, original draws | 26.4844 | 6.8699 |
| Rust, scikit-learn draws | 26.7371 | 2.1503 |
| scikit-learn, original draws | 26.6318 | 0 |

Matching the draws narrowed the prediction gap but **increased** Rust's
test error on this split. This is one intervention
at seed 42. It does not rank the implementations or estimate how much
variation to expect across seeds.

## Predict the next branch

In tree 0, both engines reach a node at depth 8 with only two distinct
training rows left. Rust splits at **column 7 ≤ −1.75964**. Scikit-learn
splits at **column 4 ≤ 0.65933**. Each split gives two pure leaves.
Which target will each tree predict for query 4?

| Row | Times drawn | Column 7 | Column 4 | Target |
|---|---:|---:|---:|---:|
| 4653 | 1 | −1.87917 | 0.66427 | 211.95941 |
| 9346 | 3 | −1.64010 | 0.65439 | 208.89480 |
| Query 4 | — | −1.45205 | 1.74971 | ? |

Both go **right**. The Rust right leaf contains row **9346**. The
scikit-learn right leaf contains **4653**. The partition of the training
rows is identical up to a swap. The two cuts extend that partition to new
points differently. The three copies of 9346 still give one leaf value.
Row IDs and columns start at zero; the table rounds the
[recorded values](profiles/forest-actual-draws.json).

Across 16 trees × 2,000 queries, **1,147** individual tree predictions
differed by more than `1e-10`. For each of these pairs the first difference
was a new query taking a different group of training rows at a split that
partitioned the training data identically, allowing a left/right swap.
**296** of those differences occurred with just two distinct rows left.
These counts are tree–query pairs, so the same query can contribute more
than once. The prediction gap in the table is computed **after** averaging
the 16 tree predictions per query.

## Reproduce the intervention

From the repository root with Rust and `uv` installed, choose a fresh
output path:

```sh
SKLEARN_FOREST_REPORT="$PWD/target/forest-replay.json" cargo xtask reference forest_reference
```

The [test](../benchmarks/tests/forest_reference.rs) at `9319066` uses the
[original split generator](../benchmarks/src/data.rs): 10,000 synthetic
training rows, eight features, depth at most 10. The recorded run used
the `reference` feature, one thread, macOS 26.4.1 on Apple M5 Pro,
rustc 1.100.1, CPython 3.12.16, scikit-learn 1.10.0, NumPy 2.3.5 and
SciPy 1.18.1. This checks predictions, without timing the replay.

1. Replay Rust's `StdRng` pairs (bootstrap seed, split seed) in tree order.
   Refit from the counts. Check every held-out leaf ID against the actual
   Rust tree and recover each original forest's predictions exactly from
   its members.
2. Replace only the Rust count vectors with frequencies from scikit-learn's
   `estimators_samples_`. Keep Rust's split seeds. All eight features are
   eligible; feature traversal order and floating-point gain calculations
   can still differ. Hash each count vector and the concatenated training
   features, targets, test features and targets as little-endian `f64`.
3. Trace each disagreeing pair from the root using the same `f32` feature
   rounding as the fitted trees. Compare positive-weight row membership
   before following the query. Stop at a different partition, a leaf versus
   a split, or a different query assignment. For the two-row example,
   verify both predictions directly against the selected targets.

## Can two forests agree on a probability for different reasons?

Try a smaller example: seven classification trees, seed 42, classes
`3` and `41`. The three queries are `[2, 1]`, `[5, 1]` and `[8, 2]`.
Both forests predict **3, 3, 41**. On the first query both give class 41
probability **1/7**. Did the same tree supply the one positive vote?

No. It's tree **2** in Rust and tree **6** in scikit-learn, counting from
zero. Two changes cancel in the average. In all, **6 of 21** tree–query
pairs disagree. The forests average leaf probabilities; counting votes
works here because every reached leaf is pure.

Now exchange just the bootstrap counts. Keep each splitter’s original
seeds. Each cell below counts trees voting for class 41; divide by seven
for the corresponding probability.

| Splitter | Bootstrap counts | `[2, 1]` | `[5, 1]` | `[8, 2]` |
|---|---|---:|---:|---:|
| Rust | Rust | 1 | 2 | 7 |
| Rust | scikit-learn | 0 | 3 | 6 |
| scikit-learn | Rust | 2 | 2 | 7 |
| scikit-learn | scikit-learn | 1 | 3 | 6 |

Giving Rust the scikit-learn counts removes the last two probability gaps
but **opens a gap on the first query**. On each of the last two queries,
two individual votes still differ in opposite directions.

### Trace the first split in tree 4

Use scikit-learn's counts in both trees. Training row `i` is `[i, i % 3]`.
Only these seven distinct rows were drawn:

| Row ID | 3 | 6 | 7 | 8 | 9 | 10 | 11 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Times drawn | 3 | 3 | 1 | 2 | 1 | 1 | 1 |
| Class | 3 | 41 | 3 | 41 | 3 | 41 | 41 |

With two features, `max_features="sqrt"` gives a budget of **one**
nonconstant feature. Rust splits on **column 0 ≤ 4.5**, scikit-learn
on **column 1 ≤ 1.5**. Query `[5, 1]` goes right in Rust and ultimately
lands with row 6 (class 41). It goes left in scikit-learn and lands with
row 7 (class 3). These roots are not tied on impurity: the sum of child
mass times Gini impurity is `2 × 2 × 7 / 9 = 28/9` in Rust and
`2 × 5 × 4 / 9 = 40/9` in scikit-learn. Neither root compared both cuts.

What if the feature were fixed too? At each internal node in the seven
scikit-learn trees, give a depth-one Rust tree **only** that node's chosen
feature and positive bootstrap mass. All **28 of 28** thresholds agree.
This checks cut selection conditional on those rows and features. It
doesn't imply identical random sequences or accuracy on new data.

[Raw votes, leaf rows, seeds and cuts](profiles/forest-votes.json) ·
[Reference test](../benchmarks/tests/forest_reference/classification.rs)

```sh
SKLEARN_FOREST_VOTES_REPORT="$PWD/target/votes.json" cargo xtask reference forest_reference
cmp target/votes.json docs/profiles/forest-votes.json
```

The classifier run used `17c5f355b98d85678710a723c7c01be61be653fc`
with the same environment as the regression replay above. The test hashes
the compact, key-sorted JSON fixture (`e10142a9…`), refits both original
forests tree by tree, checks training and query leaf IDs, and reconstructs
both probability columns. The two exchanged-count rows are interventions,
not production predictions.
