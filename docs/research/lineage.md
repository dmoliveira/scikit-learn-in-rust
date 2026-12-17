# Can we put the original columns back?

The first output below comes from the **last** input. A fitted slice tells
us where to look. It takes a second question to decide whether we can put a
value back: could two inputs have produced that same output?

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
requires all fields. Floating-point scaling can round; this restores units
and input order, not byte identity. For example, a scaled `−1` comes back
as `−0.9999999999999998` in [one three-row test](../../tests/column_recovery.rs).

## Which city was it?

```python
from sklearn_rust import ColumnTransformer, OneHotEncoder

cities = ColumnTransformer([
    ("city", OneHotEncoder(drop="first", handle_unknown="ignore",
                           sparse_output=False), [0])
]).fit([["A"], ["B"]])
z = cities.transform([["A"], ["B"], ["C"]])
print(z.ravel().tolist())  # [0.0, 1.0, 0.0]
part = cities.inverse_transform(z, partial=True)
print(part.values.ravel().tolist())   # [None, 'B', None]
print(part.missing.ravel().tolist())  # [True, False, True]
print(part.reasons)  # {0: 'unknown or ambiguous all-zero category'}
```

* A dropped field has no source. A repeated selection has no agreed choice
  of authoritative copy. Both are rejected even when copies happen to agree.
* With `drop="first"` and `handle_unknown="ignore"`, a new city and the
  baseline city **both** produce an all-zero block. Assigning either name
  would invent information. Known active indicators in other rows survive.
* Numeric imputation can replace a missing value with the very same number
  as a genuine reading. Target encoding can map two names to the same mean.
  A branch without a verified inverse is treated as lost, even if its output
  width matches its input width.
* A scaler fitted to an all-NaN field can turn **both** 7 and 2 into NaN.
  The mask checks only the fitted statistics actually applied. With
  `StandardScaler(with_mean=False)`, a [missing mean](../fitted-state.md#can-a-missing-mean-still-give-a-usable-scale)
  can coexist with a usable divisor. An ordinary NaN passing through defined
  units remains a recoverable NaN.
* With `clip=True`, `MinMaxScaler` and `MaxAbsScaler` can map an outlier
  and a boundary reading to [the same endpoint](../fitted-state.md#which-clipped-fields-can-a-column-transformer-restore).
  The partial inverse masks those cells while keeping interior readings.
  Keep the clipping settings used to produce the matrix.
* Joining integer passthrough columns to floating indicators can turn
  `2**53 + 1` into `2**53`. Python rejects a lossy join while it still has
  both values. Supply a correctly typed input array: rounding **before**
  transformation cannot be diagnosed from the array.

Use `inverse_partial(&z)` in Rust for optional cells and per-column loss
reasons. In Python request `inverse_transform(z, partial=True)` for `values`,
`missing` and `reasons`. Inspect the mask: `None` can itself be a category.
The Python allowlist comprises passthrough, the four native affine scalers
and OneHotEncoder. The mask is `True` at unavailable cells. The standalone
encoder's `inverse_transform` still interprets an all-zero block as its
dropped baseline. Rust's `OneHotEncoder::inverse_partial` applies the
composition's rule directly: return `None` for a blank if unknowns were
allowed, and the dropped key if they were forbidden. Both inverses reject
malformed inputs, including two active positions in the same field.

### How can we check a recovered category?

Group possible input rows by their **entire encoded row**. An input field
is determined if every row in the group agrees there. For example, with
two unseen cities and no dropped level, a blank tells us the city was
unseen, but either name could be right. Changing just the city leaves
every other field's indicators untouched.

For a one-hot branch with distinct fitted keys, [Lean](../../proofs/ColumnRecovery.lean)
shows that any key returned by the partial inverse agrees with every
admissible row. With at least two possible unseen keys for the field,
the converse also holds: each masked cell has a different explanation.
The extra assumption matters in a closed vocabulary with just one
possible unseen key. The composition separately requires a unique source
for the field. Neither claim covers rounding in numeric branches.

The [enumeration](../../benchmarks/check_column_recovery.py) groups rows
without consulting the decoder. Across 162 layouts with one to three
levels per field, it checked dense, CSR, CSC and COO input. Of 93,312
cells, 55,296 were determined and 38,016 had another explanation. Every
value and mask agreed, including fields with no output columns.

In Python a [repeated sparse coordinate](../fitted-state.md#do-two-entries-at-the-same-coordinate-count-twice)
is checked within its own branch. Converting COO to CSR first could
combine two `True` entries into a single `True`, or round away a small
residual. The decoder sees the original contributions, so it rejects
both `True + True` and `1 + 2⁻⁶⁰` at a single position.

`get_feature_names_out` follows the fitted branches, including a fitted
remainder, through nested pipelines. It skips empty selections and
dropped levels. A one-level category with `drop="first"` contributes
zero names but still has an input to recover. With unknowns ignored there
is no way to distinguish a new level. A branch can supply names without
providing an inverse; an unnamed branch raises rather than guessing.
Changing an output width would move the next slice, so both names and
queries must match the fitted boundaries. Earlier Python copies without
`lineage_` still support transformation and naming. Refit before inverting.
See [the typed return values](../../benchmarks/pipeline_types.py) and
[the dense and sparse cases](../../tests/test_column_recovery.py).

The [independent layout check](../../benchmarks/check_column_recovery.py)
crosses four scalers, three dropping rules, two unknown policies, two
output policies and six seeds. All 288 reloaded models matched scikit-learn
1.10.0's names, layout and transformed values within `1e-13` relative and
absolute tolerance. The checker derives which values are ambiguous from
the original levels, independently of either decoder. Of 22,464 cells,
2,624 were unavailable. Maximum absolute error on the rest was `1.43e-14`
or less.

## How much does a wide inverse allocate?

The [example](../../examples/recover_columns.rs) puts a 4,096-level field
between two numeric columns in reverse order. A single dense copy of the
4,096 × 4,098 output takes 128.06 MiB. Rust now visits just the fitted
range of each row. Python slices sparse indicator blocks and densifies
numeric and passthrough blocks separately. Both reconstruct dense original
fields. The following measurements cover the **native** example only.

| Output | Median process peak, MiB | Median inverse, ms |
|---|---:|---:|
| CSR | 259.03 → 2.76 | 45.314 → 0.133 |
| Dense | 386.56 → 258.46 | 40.039 → 23.876 |

[24 fresh processes](columns-375e0a81.json), Apple M5 Pro, one Rayon
thread, release defaults. Six alternating pairs per layout, library
`47f01fc0` then `375e0a81` or the reverse, using identical example source.
Each run checked all 12,288 original values. Peak RSS covers the whole
process, including forward transformation. Only the inverse is timed.
The dense path still holds the dense transformed input. These figures
describe this layout on a shared machine.

To repeat, copy `examples/recover_columns.rs` into each revision and build
in separate target directories. On macOS:

```sh
cargo build --release --locked --example recover_columns
RAYON_NUM_THREADS=1 /usr/bin/time -l target/release/examples/recover_columns sparse
RAYON_NUM_THREADS=1 /usr/bin/time -l target/release/examples/recover_columns dense
```

## What if a step changes rows?

[`Rows::fit_resample`](../../src/compose/sampling.rs) partitions first.
The callback sees only the training rows and returns original IDs, with
repeats allowed. Features, labels, group IDs, sample weights and provenance
use one selection. Unknown and validation IDs fail. Validation stays in the
original split order, including an outlier at 1,000 in the leakage test.
The API cannot prevent a callback from using external, already-leaked data.

In [the six-row counterexample](../../tests/fit_only_sampling.rs) the
selector keeps values below 10. It drops the training value 2,000, leaving a
constant classifier. Validation ID 20 is correct (weight 1), ID 15 is
wrong (weight 3). Accuracy is **1/2**, or **1/4** with evaluation weights.
Filtering the entire table first makes the wrong row disappear and yields
a misleading **1/1**. Passing the global selection to the training callback
is rejected, as is a pre-split duplicate ID.

```sh
cargo test --locked --test column_recovery --test fit_only_sampling --test compose
python -m pytest -q tests/test_column_recovery.py
python benchmarks/check_column_recovery.py
python -m mypy --follow-imports=silent benchmarks/pipeline_types.py
```
