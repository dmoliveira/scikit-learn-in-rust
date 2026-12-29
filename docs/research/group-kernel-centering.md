# Centering kernels within training groups

`GroupKernelCenterer` separates training contrasts from independently
transformed queries. It accepts a finite symmetric training Gram matrix `K`
and one group key for each training row. The keys are used to form groups
but are not retained in fitted state.

For rows in the same group, let `P[i,j]` be the reciprocal of that group's
size; all other entries are zero. With `H = I - P`:

* `transform_training(&K)` returns `H K H`.
* `transform_targets(&Y)` returns `H Y`, for one or more training targets.
* `transform_query(&R)` returns `(R - 1 mean_rows(K)) H`, where `R` has
  one column per training row.

Every training row contributes to `mean_rows(K)`, including singleton
groups. A singleton has a zero training contrast and a zero query column.
Each query is transformed on its own; no query-group ID, batch mean or other
query is used.

The query rule centers the query against the global training reference, then
contrasts training columns within their groups. Thus `transform_query(&K)`
need not equal `transform_training(&K)`: even training rows passed as
queries use the query rule. Use the same training kernel for `fit` and
`transform_training` when pairing those contrasts with transformed queries.
The fitted object does not retain the original kernel or test its identity.

Subtracting a rounded mean can erase a contrast: the mean of `2^52` and
`2^52 + 1` rounds to `2^52`, even though the centered values are `−0.5`
and `0.5`. The implementation subtracts a local origin within each group
before averaging. For queries it evaluates the equivalent expression
`R H − 1 mean_rows(K H)`. The fit keeps this projected reference alongside
the ordinary `column_mean()` values.

## Small example

```rust
use sklearn_rust::{array, preprocessing::GroupKernelCenterer, Result};

fn main() -> Result<()> {
    let x = array![[1., 2.], [3., 2.], [0., 3.], [4., 5.], [7., 3.]];
    let q = array![[5., 8.]];
    let k = x.dot(&x.t());
    let r = q.dot(&x.t());
    let fitted = GroupKernelCenterer::fit(&k, &[8, 8, 4, 4, 9])?;
    let training_contrasts = fitted.transform_training(&k)?;
    let query_contrasts = fitted.transform_query(&r)?;
    let targets = fitted.transform_targets(&array![[1.], [3.], [2.], [6.], [20.]])?;
    assert_eq!(training_contrasts.dim(), (5, 5));
    assert!((query_contrasts[[0, 0]] + 2.).abs() < 1e-12);
    assert!((query_contrasts[[0, 2]] + 9.).abs() < 1e-12);
    assert_eq!(targets.column(0).to_vec(), [-1., 1., -2., 2., 0.]);
    Ok(())
}
```

The full query row is `[-2, 2, -9, 9, 0]` up to floating-point rounding.
The [tests](https://github.com/dmoliveira/scikit-learn-in-rust/blob/main/tests/group_kernel.rs)
compare explicit feature subtraction, an independent dense projector and
nonlinear RBF kernels, including interleaved groups, permutations, singleton
groups and query independence.

The [deterministic projector check](https://github.com/dmoliveira/scikit-learn-in-rust/blob/main/tests/group_kernel_generated.rs)
also exercises 96 small symmetric matrices of sizes 1–12, with varied
groups, queries and targets. A local one-thread run had maximum absolute
error `3.553e-15` against the dense formulas, below the `1e-12` test
tolerance, under both default and full+serde features. These invented cases
are checks of the formulas, not evidence of model quality.

## Limits and costs

Training must be nonempty and square; all inputs must be finite. Symmetric
training entries are accepted within `1e-12` relative to the greater of 1
and the two absolute entry magnitudes. Accepted pairs are averaged. A matrix
need not be positive semidefinite. A dimension mismatch, asymmetric training
matrix or nonfinite intermediate returns an error; no partial result is
returned. Floating-point subtraction may overflow even when individual
inputs are finite.

Fit and training transformation take O(n²) time, query transformation takes
O(mn) time for `m` queries, and fitted state takes O(n) space. The algorithm
uses group accumulators rather than a dense projector, and returned matrices
occupy their usual dense output space. These are complexity properties, not
measured speedup claims. With the `serde` feature, a checkpoint validates
group indices and the length and finiteness of both reference vectors.
Older JSON checkpoints with only `column_mean` still load and use their
stored precision. Refit to recover small contrasts from the original kernel.

Run the focused checks with:

```sh
cargo test --locked --test group_kernel --test group_kernel_generated
cargo test --locked --features full,serde \
  --test group_kernel --test group_kernel_generated
```
