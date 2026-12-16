# Can we put the original columns back?

```python
import sklearn_rust as r

model = r.ColumnTransformer([("scaled", r.StandardScaler(), [2, 0])],
                            remainder="passthrough")
model.fit([[1., 3., 10.], [3., 2., 20.]])
z = model.transform([[5., 4., 35.]])
print(model.lineage_)             # inputs (2, 0) → [0:2], (1,) → [2:3]
print(model.get_feature_names_out(["a", "b", "c"]))
# ['scaled__c' 'scaled__a' 'remainder__b']
print(model.inverse_transform(z)) # [[5.0 4.0 35.0]]
```

Rust [`ColumnTransform::lineage`](../../src/compose/lineage.rs) separates
numeric from categorical indices. Python uses the original table indices.
Both APIs report output ranges in fitted concatenation order. `inverse_transform`
requires all fields. Floating-point scaling can round; the contract is
restoration of units and input order, not byte identity. CSR is materialized
on this explicit inverse path.

* A dropped field has no source. A repeated selection has no agreed choice
  of authoritative copy. Both are rejected even when copies happen to agree.
* With `drop="first"` and `handle_unknown="ignore"`, a new city and the
  baseline city **both** produce an all-zero block. Assigning either name
  would invent information. Known active indicators in other rows survive.
* Numeric imputation can replace a missing value with the very same number
  as a genuine reading. Target encoding can map two names to the same mean.
  A branch without a verified inverse is treated as lost, even if its output
  width matches its input width.

Use `inverse_partial(&z)` in Rust for optional cells and per-column loss
reasons. In Python request `inverse_transform(z, partial=True)` for `values`,
`missing` and `reasons`. Inspect the mask: `None` can itself be a category.
The Python allowlist comprises passthrough, the four native affine scalers
and OneHotEncoder. This is a conservative capability check.

`get_feature_names_out` follows the fitted branches, including a fitted
remainder, through nested pipelines. It skips empty selections and
dropped levels. A one-level category with `drop="first"` contributes
zero names but still has an input to recover. With unknowns ignored there
is no way to distinguish a new level. A branch can supply names without
providing an inverse; an unnamed branch raises rather than guessing.

## What if a step changes rows?

[`Rows::fit_resample`](../../src/compose/sampling.rs) partitions first.
The callback sees only the training rows and returns original IDs, with
repeats allowed. Features, labels, group IDs, sample weights and provenance
use one selection. Unknown and validation IDs fail. Validation stays in the
original split order, including an outlier at 1,000 in the leakage test.
The API cannot prevent a callback from using external, already-leaked data.

```sh
cargo test --locked --test column_recovery --test compose
python -m pytest -q tests/test_column_recovery.py
```
