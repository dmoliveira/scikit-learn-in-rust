# Why do two blank fields get different codes?

Imagine two forms with two fields each. In the first field we read `4`
and a blank. In the second we read `7` and `8`. A third form arrives
with **both fields blank**. What should an ordinal encoder report?

| Field | Learned vocabulary | Code for a blank | Why? |
| --- | --- | ---: | --- |
| First | `4, NaN` | −2 | A blank occurred during training. |
| Second | `7, 8` | −1 | A blank is new to this field. |

Here we chose −2 for observed missing values and −1 for unknowns.
Python defaults to preserving a learned NaN and raising an error for
unknowns. In Rust, supply a rule for recognizing a blank. The rule
can also match a string such as `"?"`.

```rust
use sklearn_rust::{array, preprocessing::OrdinalEncoder};

let x = array![[4., 7.], [f64::NAN, 8.]];
let enc = OrdinalEncoder::fit_with_missing(&x, |v| v.is_nan(), -2.)?
    .with_unknown_value(-1.)?;
let z = enc.transform(&array![[f64::NAN, f64::NAN]])?;
assert_eq!(z, array![[-2., -1.]]);
```

Try lesson 102 in the [playbook](https://dmoliveira.github.io/scikit-learn-in-rust/#playbook).
Replace `8` with a blank, refit, and check which code changes. Fitting on
the test forms too would erase the distinction the example is measuring.

## Why do S and XL both decode as S?

A shop sells **S, M, L**, in that order. This week's orders contain
only M and L. Can you keep a column for each size without looking at
next week's orders? Yes: use the shop's catalog. Now try dropping the
first column and ignoring unknown sizes.

| Next order | Ordinal code | Kept bits `[M, L]` | Decoded bits |
|---|---:|---|---|
| S | 0 | `[0, 0]` | S |
| M | 1 | `[1, 0]` | M |
| L | 2 | `[0, 1]` | L |
| XL | −1 | `[0, 0]` | S |

**S is known but absent. XL is unknown.** Dropping S makes the two
orders indistinguishable from their bits. You can still tell them
apart during the forward pass:

```rust
use sklearn_rust::{array, preprocessing::{DropCategory, OneHotEncoder, OrdinalEncoder}};

fn main() -> sklearn_rust::Result<()> {
    let catalog = vec![vec!["S", "M", "L"]];
    let orders = array![["M"], ["L"]];
    let next = array![["S"], ["XL"]];
    let sizes = OrdinalEncoder::from_declared_categories(catalog.clone())?
        .with_unknown_value(-1.)?;
    sizes.validate_input(&orders)?;
    assert_eq!(sizes.transform(&next)?, array![[0.], [-1.]]);

    let bits = OneHotEncoder::from_declared_categories(catalog, DropCategory::First, true)?;
    bits.validate_input(&orders)?;
    let mut unknowns = 0;
    let z = bits.transform_sparse_with_unknowns(&next, |_| unknowns += 1)?;
    assert_eq!(unknowns, 1);
    assert_eq!(z.to_dense(), array![[0., 0.], [0., 0.]]);
    assert_eq!(bits.inverse_transform(&z)?, array![[Some("S")], [Some("S")]]);
    Ok(())
}
```

**Try it:** append XL to the catalog. The second ordinal code becomes
3 and the second row gains a 1 in the new column. The unknown count
falls to zero. What if you insert XS at the front instead? Every old
code now identifies a different size. The [Lean proof](../proofs/Baselines.lean)
`declared_code_stability` shows that **every** old ordinary code keeps
its meaning exactly when the original list is a prefix of the new one.
This applies to one ungrouped field. Widening its one-hot block shifts
the columns of later fields.

In Python, try `OneHotEncoder(categories=[["S", "M", "L"]], drop="first",
handle_unknown="ignore")`. It warns once about columns with unknowns.
Without a drop policy, use `"warn"` to get the same warning. With no
frequency grouping, `"infrequent_if_exist"` encodes unknowns as zeros.
The default `"error"` rejects unknowns during both fit and transform.
Use `OrdinalEncoder(categories=[["S", "M", "L"]],
handle_unknown="use_encoded_value", unknown_value=-1)` for the codes.

Declare one nonempty list of distinct categories per field. Python
numeric arrays require increasing values. String and object columns
can use catalog order. Put NaN last to reserve a missing value even
if none occurs during training. Without that declaration or an observed
NaN, a blank follows the unknown policy.

The [large comparison](../benchmarks/tests/ordinal_reference/declared.rs)
permutes 131,073 adjacent IDs ending at `u64::MAX`. After validating
32,768 training rows, it checks 32,769 new rows and **independently**
builds 4,097 inverse probes. The one-hot comparison checks every CSR
offset, index and value after reloading each of the three drop policies.
The widest dense result would take over 32 GiB in doubles.
Run `cargo xtask reference ordinal_reference` or inspect the
[recorded run](reliability/runs/categories-dfcad86.txt) in the
[one-hot](https://dmoliveira.github.io/scikit-learn-in-rust/reliability/?model=preprocessing.OneHotEncoder)
and [ordinal](https://dmoliveira.github.io/scikit-learn-in-rust/reliability/?model=preprocessing.OrdinalEncoder)
evidence panels.

## Can a training row change an absent ID?

Suppose the catalog contains two consecutive integer IDs, but the only
training row arrives as a double. Both IDs would become `2**53` if the
catalog used that row's storage. The second ID still needs its own column:

```python
import numpy as np
from sklearn_rust import OneHotEncoder, OrdinalEncoder

base = 2**53
catalog = [[base, base + 1]]
train = np.array([[float(base)]])
query = [[base + 1], [base]]
codes = OrdinalEncoder(categories=catalog).fit(train)
hot = OneHotEncoder(categories=catalog).fit(train)
assert codes.transform(query).tolist() == [[1], [0]]
assert hot.transform(query).toarray().tolist() == [[0, 1], [1, 0]]
assert hot.inverse_transform(hot.transform(query)).tolist() == query
```

Pass the integer keys before any lossy conversion. Python keeps object
storage when a declared integer would round, a byte key would be cut short
or a trailing zero would disappear. Even beside a declared integer larger
than `float64` can store, floating declarations follow the training column's
precision. `dtype=` controls the **output codes**.
Scikit-learn 1.10.0 casts this catalog to doubles and rejects the duplicate.

This also matters for ordinary decimals. On a `float32` column,
`categories=[[0.1, 0.2, None]]` keeps `None` as a separate key and compares
the two decimals at `float32` precision. `OneHotEncoder(drop=[0.2])` uses
that same precision for the baseline. Without this rule both decimals
could miss the catalog and route to a shared column. In `TargetEncoder`
the same mismatch could substitute the training mean for both groups.
The [checks](../benchmarks/check_category_pool.py) probe held-out rows and
later queries separately.

The [shared search index](../src/preprocessing/labels.rs) sorts positions,
leaving the catalog in declaration order. [Lean](../proofs/DeclaredKeys.lean)
checks both search paths: increasing keys need no extra index, and searching
the sorted positions returns the original code. At fixed width any change
of key identity changes the lookup of at least one old key. That key may be
absent from every training row, so the [checks](../benchmarks/check_declared_keys.py)
also query the unused keys and their neighbors.

## Which order did the customer place?

Two orders have consecutive IDs, `2**90` and `2**90 + 1`. The second
order comes back for a refund. If a spreadsheet has already converted
the IDs to double precision, **both look like the first order**. At
`2**90` the next larger representable double is `2**38` units away.
Keep the IDs as Python integers. The encoder only has to return small
codes, so those can still be doubles.

```python
import pandas as pd
from sklearn_rust import OrdinalEncoder

n = 2**90
assert float(n) == float(n + 1)
sales = pd.DataFrame({"order": [n, n + 1]}, index=[81, 82], dtype=object)
refund = pd.DataFrame({"order": [n + 1]}, index=[301], dtype=object)
enc = OrdinalEncoder().set_output(transform="pandas").fit(sales)
codes = enc.transform(refund)
assert codes.loc[301, "order"] == 1
assert enc.inverse_transform(codes).tolist() == [[n + 1]]
```

**Try it:** put `float(n + 1)` in the refund. The code changes to **0**.
The encoder can compare a float and an integer exactly, but cannot undo
rounding that happened before the call. The [ordering proof](../proofs/Baselines.lean)
`wide_category_order` shows why the sign alone settles a comparison
between a wide integer and a signed or unsigned 64-bit ID.

The optional `pandas` extra enables frame output. A fit remembers string
column names and requires the same order on a named query. The **query**
supplies the index, even if labels repeat. For one-hot columns use
`OneHotEncoder(sparse_output=False).set_output(transform="pandas")`.
Use `set_output(transform="default")` to override a scikit-learn
`config_context` and return to arrays or sparse indicators. Both encoders
take dense features. Only the one-hot inverse accepts sparse indicators.

The [installed-wheel checks](../tests/test_encoder_inputs.py) also try
a 16,385-bit key and a sparse inverse whose dense equivalent would take
2 GiB. In a [separate comparison](../CONTRIBUTING.md#replay-the-encoder-suite)
on the same 267 scikit-learn 1.10.0 cases, the grouping build
(`d316a8c6`) passed 243; `ee8354e4` and scikit-learn passed all 267.
Those cases don't cover every inverse: try the grouped blank below.

## Which size wins a tie?

The shop now lists **S, M, L, XL**. It sold one S, two M and one L.
You have room for **three codes**, including one for rare sizes. XL
has no orders, so it enters the pool first. S and L tie for the next
place in the pool. Which one keeps its own code?

**L keeps it.** On equal counts the earlier catalog position enters
the pool first. Then the survivors keep their original relative order:
M, L, followed by the pool. Drop M as the one-hot baseline and route
unknown sizes to the pool when one exists.

| Query | Training count | Ordinal | Bits `[L, pool]` | What the bits tell us |
|---|---:|---:|---|---|
| S | 1 | 2 | `[0, 1]` | A pooled or unseen size |
| M | 2 | 0 | `[0, 0]` | M |
| L | 1 | 1 | `[1, 0]` | L |
| XL | 0 | 2 | `[0, 1]` | A pooled or unseen size |
| XXL | outside catalog | −1 | `[0, 1]` | A pooled or unseen size |

```rust
use sklearn_rust::{array, preprocessing::{
    CategoryOptions, DecodedCategory, DropCategory, MinFrequency, UnknownCategory,
}};

fn main() -> sklearn_rust::Result<()> {
    let options = CategoryOptions {
        categories: Some(vec![vec!["S", "M", "L", "XL"]]),
        min_frequency: Some(MinFrequency::Count(1)),
        max_categories: Some(3),
    };
    let train = array![["S"], ["M"], ["M"], ["L"]];
    let query = array![["S"], ["M"], ["L"], ["XL"], ["XXL"]];
    let codes = options.clone().fit_ordinal(&train, Some(-1.))?;
    assert_eq!(codes.transform(&query)?, array![[2.], [0.], [1.], [2.], [-1.]]);
    let bits = options
        .fit_one_hot(&train, DropCategory::None, UnknownCategory::InfrequentIfExist)?
        .with_dropped_categories(&["M"])?;
    assert_eq!(bits.drop_indices(), Some(vec![Some(1)]));
    let z = bits.transform_sparse(&query)?;
    assert_eq!(z.to_dense(), array![[0., 1.], [0., 0.], [1., 0.], [0., 1.], [0., 1.]]);
    let back = bits.recover_categories(&z)?;
    assert_eq!(back[[1, 0]], DecodedCategory::Value(&"M"));
    assert_eq!(back[[4, 0]], DecodedCategory::Infrequent);
    Ok(())
}
```

**Try it:** swap S and L in the catalog alone. L now shares XL's
code, S gets code 1, and the baseline stays M. The
[selection proof](../proofs/CategoryPool.lean) shows why choosing just
the boundary gives the same answer as a stable sort. It assumes the
library puts no larger pair to the left of the pivot and no smaller
pair to the right. Each pair includes its original position, so even
equal counts have a definite order. [Two ordinary positions](../proofs/Baselines.lean)
share a code exactly when both enter the pool. Routing unknowns can add
further collisions.

In Python, use `OneHotEncoder(categories=[["S", "M", "L", "XL"]],
min_frequency=1, max_categories=3, drop=["M"],
handle_unknown="infrequent_if_exist")`. Read `infrequent_categories_[0]`
for S and XL. `drop_idx_[0]` is **1**, M's original position, even
though M got compact code 0. You may drop a retained label, but cannot
drop just one member of a shared column. `"if_binary"` looks at the
width **after** grouping. `"warn"` reports which fields sent unknowns
to a pool and which had to use zeros.

`min_frequency` accepts a positive integer count or a fraction between
zero and one, excluding both endpoints. A count exactly at the threshold
survives the minimum. Fractions use **all training rows** in the
denominator, including blanks and ignored values. The cap reserves room
for the pool when reached, even if this puts only one label in it.
An ordinal missing marker stays separate, as does the unknown code.

**A difference to check:** train on `3, 3, 1, 2, NaN` with a minimum
of two, missing code 3 and unknown code 2. For `1, NaN, 3, 0` both
encoders return `1, 3, 0, 2`. The scikit-learn 1.10.0 ordinal inverse
then tries to read position 3 from two remaining labels and raises
`IndexError`. [Our inverse](../tests/test_category_frequency.py) reads
the saved missing marker separately and returns `"infrequent_sklearn"`,
NaN, 3 and `None`. Keep distinct codes if you need to tell them apart.

**Scale it up:** the [comparison](../benchmarks/tests/ordinal_reference/frequency.rs)
fits 98,304 rows. Of 32,768 equally frequent IDs, just 8,192 keep
individual codes. Rust selects the boundary by **(count, position)**
without sorting all counts. The [recorded run](reliability/runs/frequency-8f284b0.txt)
checks membership, 65,539 query rows and 4,097 independent inverse
probes per configuration. Run `cargo xtask reference ordinal_reference`.

## Can we recover the original form?

A column with two ordinary levels uses indices 0 and 1. If it saw a
blank, NaN appears last in `categories_`, at index 2. **It doesn't use
up an ordinary output code.** A learned Python `None`, by contrast, is
an ordinary level. An all-NaN column has no ordinary levels.

Without grouping, the inverse first restores the missing position, then
checks for the unknown token. With −2 and −1 this gives `Some(NaN)` and `None`
in Rust. An unknown token cannot tell us *which* unseen value was sent.
Two other choices can discard information even earlier:

* Use −1 for both events and the inverse sees a learned blank in either case.
* Use −2 for a blank and **2** for unknowns. The inverse restores −2 to
  index 2, then treats **both** as unknown.

If the field **has a pool**, the inverse reads the saved blank directly.
The second clash disappears: unknown code 2 can safely match the original
blank position if it lies outside the compact codes. The tokens themselves
must still differ. Enabling grouping without putting a level in the pool
keeps the ungrouped rule. [Lean](../proofs/CategoryRouting.lean)
`token_boundary` checks both cases.

These are the two exceptions in the [Lean argument](../proofs/Baselines.lean)
`ordinal_roundtrip`. It models exact integer codes and a distinct NaN
token. The fitted code table also controls whether Python needs object
storage for an unknown `None`. Changing `handle_unknown` after fitting
does not change this rule, including [after saving](../tests/test_fitted_state.py).
The [compiled-package checks](../tests/test_ordinal.py) cover integer and
floating outputs, object columns, strided inputs and failed refits.

## Will every code fit?

Suppose a sensor reports `10` or `20`, and we choose `257` for a new
reading. The ordinary codes are `0` and `1`. Narrowing `257` to an
unsigned byte can produce `1`, so a new reading would decode as `20`.
Python now rejects this combination at fit time. It also checks a new
`dtype` against the **fitted** codes before transforming any rows.

```python
import numpy as np
from sklearn_rust import OrdinalEncoder

model = OrdinalEncoder(dtype=np.uint16, handle_unknown="use_encoded_value",
                       unknown_value=257).fit([[10], [20]])
assert model.transform([[30]]).item() == 257
assert model.inverse_transform([[257]]).item() is None
model.set_params(dtype=np.uint8, unknown_value=3)
try:
    model.transform([[10]])  # The old code table still reserves 257.
except ValueError as error:
    assert "unknown_value" in str(error)
else:
    raise AssertionError("expected a code outside uint8")
assert model.fit([[10], [20]]).transform([[30]]).item() == 3
```

The check needs the largest **ordinary code count after grouping**, the
configured unknown code and the missing code if any field observed or
declared a blank. With a cap, take the smallest of the vocabulary size,
the cap and one plus the number meeting the minimum. An ordinary level
absent from training can still be queried. [Every compact position](../proofs/CategoryPool.lean)
can be reached, so checking only the codes seen in training is insufficient.
With `float16`, positions `0` through `2048` all fit, so a column can
have 2,049 ordinary levels. A learned blank coded as `-1` does not use
another ordinary position. `2049` cannot be a code, but `2050` is exact
and can serve as a reserved value. Integer settings must also survive the
native `float64` conversion: `2**63` does, `2**63 + 1` does not.

[Lean](../proofs/OrdinalStorage.lean) proves the contiguous limit and
the spacing above it for binary grids, then combines the native and
output limits. The domain check is necessary and sufficient for the
modeled codes to fit. Exact casts on that domain preserve the field's
collision conditions above. The NumPy casts and the
compiled lookup are tested separately. Scikit-learn 1.10.0 can round
some of these settings or raise only when transforming an unseen value.

## What does conversion cost?

The Python binding previously converted a numeric matrix to nested lists
before passing it to Rust. For an eight-column table with 262,144 training
rows that means 2,097,152 scalar objects. The array path copies the
numeric values into one private Rust matrix. At transform time Rust
replaces values with codes in that same allocation. The caller's input
stays intact, including on errors. Mixed objects and 64-bit integer IDs
use the separate exact category path so adjacent IDs above 2⁵³ stay distinct.

| Training table | Fit, ms | Fit peak RSS, MiB | Transform, ms | Transform peak RSS, MiB |
| --- | ---: | ---: | ---: | ---: |
| Complete | 184.71 → 22.24 | 225.34 → 87.23 | 31.63 → 2.50 | 165.23 → 93.37 |
| Blanks in four columns | 177.55 → 21.12 | 225.34 → 86.27 | 30.23 → 2.68 | 165.25 → 92.14 |

These are [list → array measurements](profiles/ordinal-arrays.json) using
the same compiled extension and two frozen wrappers. Both phases were
faster and peaked lower in all six alternating pairs per table. Each
worker timed five calls after a separate memory pass. Process peaks
include Python and retained allocator pages. The additional transform
RSS fell from about 32.8 to 4.1 MiB in both cases.

The 65,537 independent queries include unseen values. All 524,296 codes
per case matched bit for bit. The second case contained 32,814 learned
blanks and 76,599 unknowns. Each worker also checked each code against
the data generator. See [reproduction commands](../BENCHMARKS.md#ordinal-encoding)
and the separate [scikit-learn comparison](../benchmarks/tests/ordinal_reference.rs).
Measurements used one thread on an Apple M5 Pro, macOS 26.4.1 arm64,
Rust 1.100.1 release, CPython 3.12.16 and NumPy 2.3.5.
