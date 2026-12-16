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
