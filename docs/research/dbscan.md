# Can the same clusters take 50 times longer to find?

Change one stored zero to a one in every row. Keep the shape, storage
budget, radius, weights and **every neighbor** fixed. Will a faster
DBSCAN fit stay faster?

On the one-hot example below, filtering sparse rows before measuring
their distances cut median fit time from **8.852 to 0.156 ms**. After
the change, the filtered build took **12.908 ms**. Scikit-learn took
**6.370 ms** on that last input and won all ten rounds.

Check the [raw trials](dbscan-c7c81a3d.json) offline from the repository root:

```sh
cargo xtask dbscan-summary
```

The [Rust replay](../../tools/src/profile_summary/dbscan.rs) reads the
published report without loading either extension. It computes every
[squared distance with integers](../../tools/src/profile_summary/dbscan/graph.rs),
grows the clusters from the core rows, and rebuilds the input, weight
and component hashes. The [original checker](../../benchmarks/studies/check_dbscan.py)
offers an independent reconstruction.

**Read one row.** In `one_hot`, `old_csr / new_csr` is 51.883 and the
denominator won 10/10 pairs. On `boundary` that ratio is 0.962 and
the denominator won 4/10. The last column instead divides the earlier
launch by the later one in each round, regardless of engine. Even a
balanced schedule can give a large value here when one engine is
much faster. It does not isolate startup cost.

**Can the filter recover when a column contains a 1?** The
[two-host follow-up](dbscan-9808ff5e/README.md) tests a wider gap
and a fourth layout where removing a single neighbor changes a core decision.

## Which pairs can we skip?

Each of 192 groups contains the readings `[0, 0, 1, 2, 5]`, with weights
`[1, 1, 1, −1, 3]`. Put the readings in the last column. Use **radius 1**
and **minimum mass 3**. Count the row itself and include the boundary.

| Reading | 0 | 0 | 1 | 2 | 5 |
|---|---:|---:|---:|---:|---:|
| Neighborhood mass | 3 | 3 | 2 | 0 | 3 |
| Role | core | core | border | noise | core |
| Label in group 0 | 0 | 0 | 0 | −1 | 1 |

At 1, both zeros contribute, but the weight at 2 subtracts one. A
[border point](../sample-weights.md#can-a-missingness-flag-turn-a-border-point-into-noise)
cannot extend the cluster to 2. The point at 5 forms its own cluster.
Across groups that gives 384 clusters, 576 core points and 192 noise
points. All three layouts have 2,496 directed neighbor pairs including
the diagonal.

The first 192 columns encode the group `g`, counting from zero:

* **Axis:** store `8 × (g + 1)` in column 0 and a zero in column 1.
* **One-hot:** store 8 in column `g` and a zero in the next column,
  wrapping around to column 0.
* **Boundary:** replace that stored zero with 1. Adjacent groups still
  differ by at least 7 on one coordinate, well outside the radius.

The [original scan](https://github.com/dmoliveira/scikit-learn-in-rust/blob/b36c68b364d28955077f0ea60239e2150e951dd2/src/cluster/density.rs)
projects onto a coordinate of maximum range. A neighbor must be within
one unit on that coordinate. On the axis layout this leaves just
`192 × 5² = 4,800` ordered pairs. On the one-hot layout, 955 rows
project to zero and five to 8: `955² + 5² = 912,050` possible pairs.

The [sparse filter](https://github.com/dmoliveira/scikit-learn-in-rust/blob/c7c81a3d0bc64349e429050d668aab483188626a/src/cluster/density.rs)
looks for columns where every nonzero has magnitude **strictly above**
the radius. Two neighbors must agree on which of those columns are
nonzero. Grouping by the first such column is enough to leave only
4,800 pairs on the one-hot layout. Within each group, candidates keep
their original projection and row order, including ties at signed zeros.

On the boundary layout, each group column contains a 1. It can reach
zero, so the filter cannot use that column. All 912,050 projection
candidates survive. These counts describe possible pairs, not timed
distance calls: expansion can skip labeled rows or revisit a pair.
Neither Rust build stores the full graph.

## What changed in the measured fits?

One Apple M5 Pro, one thread per engine. Times include creating a new
Python estimator, fitting it and returning its core rows. **Before** and
**filter** are the two release bindings. The reference is scikit-learn
1.10.0 on CSR. Each entry is a median across ten fresh processes.

| Layout | Engine | Wall ms | CPU ms | RSS before MiB | Peak MiB | Growth MiB |
|---|---|---:|---:|---:|---:|---:|
| Axis | Before, dense | 1.501 | 1.510 | 135.031 | 137.312 | 2.141 |
| Axis | Filter, dense | 1.422 | 1.426 | 135.188 | 137.305 | 2.078 |
| Axis | Before, CSR | 0.201 | 0.207 | 133.547 | 134.461 | 0.906 |
| Axis | Filter, CSR | 0.184 | 0.189 | 133.602 | 134.445 | 0.859 |
| Axis | Reference | 4.603 | 4.559 | 133.664 | 141.594 | 7.938 |
| One-hot | Before, dense | 169.029 | 168.608 | 135.070 | 137.172 | 2.109 |
| One-hot | Filter, dense | 169.611 | 168.455 | 135.102 | 137.211 | 2.102 |
| One-hot | Before, CSR | 8.852 | 8.848 | 133.539 | 134.484 | 0.914 |
| One-hot | Filter, CSR | 0.156 | 0.166 | 133.844 | 134.742 | 0.898 |
| One-hot | Reference | 3.902 | 3.882 | 133.672 | 141.570 | 7.875 |
| Boundary | Before, dense | 236.926 | 232.073 | 134.969 | 137.492 | 2.281 |
| Boundary | Filter, dense | 226.230 | 220.082 | 135.445 | 137.609 | 2.086 |
| Boundary | Before, CSR | 12.537 | 12.406 | 133.734 | 134.617 | 0.906 |
| Boundary | Filter, CSR | 12.908 | 12.512 | 134.164 | 135.031 | 0.859 |
| Boundary | Reference | 6.370 | 6.287 | 134.047 | 142.000 | 7.938 |

The input buffers occupy 1,482,240 bytes dense or 38,404 bytes CSR.
Core rows occupy 889,344 or 23,044 bytes respectively. Each CSR row has
three stored entries, including any zeros. Process memory includes
imports and temporary buffers. The [measurement helper](../../benchmarks/workload_curve.py)
samples RSS at a requested 0.5 ms interval during the first fit after
input preparation. Short peaks can escape sampling. Growth is computed
within each process before taking medians.

| Layout | Before / filter, CSR | Before / filter, dense | Reference / filter, CSR |
|---|---:|---:|---:|
| Axis | 1.111 [0.992, 1.240] | 1.081 [0.849, 1.151] | 24.427 [23.577, 27.716] |
| One-hot | 51.883 [36.724, 63.114] | 1.008 [0.974, 1.115] | 25.418 [19.820, 29.637] |
| Boundary | 0.962 [0.870, 1.073] | 1.055 [1.017, 1.083] | 0.471 [0.420, 0.539] |

Above one favors the filter build. The [predeclared test](https://github.com/dmoliveira/scikit-learn-in-rust/issues/162#issuecomment-7796732003)
passed: labels, core indices and returned rows agreed, and the one-hot
CSR interval lay entirely above one. The other CSR before/after
intervals include one. The filter build lost six of ten boundary rounds
against the original. Dense controls use the same projection rule in
both builds. Their variability cautions against attributing small
timing differences to the sparse filter.

The [original runner](https://github.com/dmoliveira/scikit-learn-in-rust/blob/c7c81a3d0bc64349e429050d668aab483188626a/benchmarks/studies/dbscan.py) shuffles the five
engines with seed 42, rotates the order, and follows each rotation
with its reverse. Every engine occupies each position twice. Each
worker measures five fits after the first and checks the final fit.
Ratios divide the two worker medians **within** a round. The table
shows the median ratio and the 2.5th and 97.5th percentiles across all
`5⁵ = 3,125` ordered resamples of the five forward/reverse pairs.
This is one busy machine and three constructed layouts. The report
includes load, thermal diagnostics, compiler and extension digests.

## Repeat the two builds

Use a checkout with both historical commits. These revisions precede
the [repeated-coordinate fix](../sample-weights.md#can-a-missingness-flag-turn-a-border-point-into-noise);
all timed inputs have unique coordinates. The only change in the Rust
library, binding and wrapper sources between the builds is `density.rs`.
Use fresh directories so each worker imports its own release wheel.

```sh
root="$PWD"
git worktree add --detach target/dbscan-before b36c68b364d28955077f0ea60239e2150e951dd2
git worktree add --detach target/dbscan-filter c7c81a3d0bc64349e429050d668aab483188626a
for side in before filter; do
  (
    set -e
    cd "$root/target/dbscan-$side"
    uv venv --python 3.12 .venv
    py="$PWD/.venv/bin/python"
    uv pip install --python "$py" -r benchmarks/requirements.txt psutil==7.2.2 maturin==1.16.0
    CARGO_TARGET_DIR="$PWD/target" .venv/bin/maturin build --locked --release -i "$py" --out target/wheels
    uv pip install --python "$py" --no-deps target/wheels/*.whl
  ) || exit 1
done
(
  cd target/dbscan-filter || exit 1
  .venv/bin/python benchmarks/studies/dbscan.py \
    --before-python "$root/target/dbscan-before/.venv/bin/python" \
    --output "$root/target/dbscan-repeat.json"
)
cargo xtask dbscan-summary target/dbscan-repeat.json
```

The checker pins the published bytes. For another report it checks the
two revisions, source hashes, versions and order against that archive.
Keep the original JSON member order: each worker name records a launch.
Times, memory samples and binary hashes can vary between machines.
Pass several paths to print a separate summary for each run.
