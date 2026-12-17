# When does a cheaper fit lose the race?

**After two batches of 512 queries**, in all ten rounds of the wide CSR
comparison. On 4,096 training documents with 2,048 possible terms, the
Rust binding fitted class means in 0.290 ms against 10.958 ms for
scikit-learn. But each prediction batch took 8.247 ms against 0.266 ms.
The timing reversal does not erase the memory difference: fitting the
compressed rows in Rust grew sampled resident memory by 0.711 MiB.

These are medians from one Apple M5 Pro. [The plan](https://github.com/dmoliveira/scikit-learn-in-rust/issues/162#issuecomment-7798494154)
asked whether sparse storage reduces **fit memory** compared with the
new dense binding. At 2,048 columns it saved a paired median **63.922
MiB** of growth, with a 95% interval of **[63.898, 63.938]**. Sparse
storage used less in every pair at both widths.

Run `cargo xtask centroid-summary` from the repository root to rebuild
the inputs and replay the [raw measurements](centroid-a78092bc.json)
offline. The command uses Rust only. Start with the two rows under
**When does the cheaper fit lose?** Each entry in the last column
comes from a different pair of processes.

**Follow-up:** Does the two-batch crossover survive a faster sparse
prediction path? [Replay the count and fractional queries](centroid-grid-c71316e3/README.md#replay-the-measurements)
with `cargo xtask centroid-summary --grid`.

## Check the classification first

Each of eight classes has 512 six-term documents. One term identifies
the topic; its mean is 2.5. The other five terms vary together across
classes. Expanding the vocabulary changes how often context terms repeat
but leaves their class means equal. Only the eight topic columns can
decide the winner. Every sixteenth query is empty: all eight centers are
equidistant, so label 7 must win. The other labels are 44, 81, 118, 155,
192, 229 and 266. This tests storage and computation, not language accuracy.

The [runner](../../benchmarks/studies/centroid.py) checks every fit and
prediction, including warm-ups. The [offline replay](../../tools/src/profile_summary/centroid/fixture.rs)
instead adds integer term counts and compares distances multiplied by
512². It checks all 32 ties per width, sorted labels, input and result
hashes, launch order, trial medians and intervals. All decisions agreed.
Only the old dense running mean differed from the exact centers, by at
most `2.7755575615628914e-16` (allowed `1e-12`).

On a different input, rounding **can** change a decision. Try
[the query at 0.16](../fitted-state.md#can-an-empty-training-document-change-the-predicted-class)
or compare the [dense and sparse reference cases](../../tests/test_sparse_centroid.py).
The two layouts now use the same
compensated sums in Rust. That correction has a cost on dense input.

## Fit and predict separately

Each cell shows wall time / process CPU time in ms. The values are
medians of ten worker medians, five timed calls per stage per worker.
Model construction is included in fit. Prediction uses the last fit.
Inputs are prepared before measurement. The binding includes conversion
into native storage. scikit-learn also computes within-class deviations
and other fitted statistics that Rust's unshrunk classifier omits.

| Binding or reference | 128 fit | 128 predict | 2,048 fit | 2,048 predict |
|---|---:|---:|---:|---:|
| Previous dense | 0.892 / 0.883 | 0.344 / 0.310 | 9.959 / 9.802 | 9.405 / 9.073 |
| New dense | 1.653 / 1.615 | 0.311 / 0.309 | 12.914 / 12.364 | 9.651 / 9.340 |
| New CSR | 0.340 / 0.326 | 0.804 / 0.774 | 0.290 / 0.287 | 8.247 / 8.088 |
| scikit-learn dense | 3.243 / 3.208 | 0.413 / 0.411 | 19.198 / 18.982 | 1.226 / 1.163 |
| scikit-learn CSR | 3.838 / 3.771 | 0.572 / 0.561 | 10.958 / 10.825 | 0.266 / 0.264 |

Ratios below divide wall times **within each round**. Above 1 favors
the denominator. Brackets give the 95% paired interval.

| Columns | Numerator / denominator | Fit | Predict |
|---:|---|---:|---:|
| 128 | Previous / new dense | 0.592 [0.537, 0.644] | 1.008 [0.877, 1.089] |
| 128 | New dense / new CSR | 4.801 [4.593, 5.280] | 0.359 [0.288, 0.475] |
| 128 | scikit-learn / new dense | 2.150 [1.882, 2.669] | 1.378 [0.886, 1.440] |
| 128 | scikit-learn / new CSR | 11.903 [10.927, 13.105] | 0.644 [0.496, 0.819] |
| 2,048 | Previous / new dense | 0.724 [0.683, 0.801] | 1.006 [0.924, 1.042] |
| 2,048 | New dense / new CSR | 41.829 [40.491, 46.330] | 1.124 [1.099, 1.282] |
| 2,048 | scikit-learn / new dense | 1.612 [1.422, 1.691] | 0.131 [0.121, 0.144] |
| 2,048 | scikit-learn / new CSR | 35.763 [31.810, 36.822] | 0.035 [0.030, 0.045] |

The previous dense binding fitted faster in **20/20** rounds. The new
fit groups row IDs by class and compensates each feature sum, so the
comparison cannot assign that cost to compensation alone. With CSR,
training visits stored entries and divides by the full class size.
Prediction still [walks the dense centers](../../src/metrics/pairwise/distance.rs)
to subtract coordinates directly. On the wide input that's 8,388,608
coordinates per batch, although only 2,880 query values are stored.

For each round compare `fit + batches × predict` for the two CSR
implementations, using the measured medians in that round. These are
projected totals, not a second end-to-end measurement. Use integer
nanoseconds: if fitting saves 20 and each batch costs 10 more, two
batches tie and the third is the first loss. The replay prints `0` if
the reference fit already costs less and `never` if the reference
starts behind or tied and cannot catch up.

At 128 columns
the first cheaper scikit-learn batch was **5, 112, 28, 55, 6, 18, 12,
1, 17, 6** in launch order. There is no stable cutoff there. At 2,048
it was **2** every time.

## Where did memory go?

Inputs include training and query rows and labels. At 2,048 columns the
dense buffers take 75,530,240 bytes versus 380,680 bytes compressed.
The two representations store the same 24,576 training counts. Each
fitted centroid table uses 131,072 bytes at that width. In scikit-learn
1.10.0 the [variance calculation](https://github.com/scikit-learn/scikit-learn/blob/1.10.0/sklearn/neighbors/_nearest_centroid.py#L230-L234)
subtracts one dense centroid per training row even for sparse input.

Sampled RSS during the first fit, in MiB: **baseline / peak / growth**.
Each statistic is a separate median. Sampling every 0.5 ms can miss
short peaks. Baseline includes imports and the prepared inputs.
Prediction memory in the raw file starts after fitting and can include
allocations retained by the process.

| Path | 128 | 2,048 |
|---|---:|---:|
| Previous dense | 156.352 / 160.758 / 4.391 | 224.219 / 288.609 / 64.391 |
| New dense | 156.039 / 160.703 / 4.656 | 223.094 / 287.742 / 64.641 |
| New CSR | 151.734 / 152.430 / 0.703 | 151.938 / 152.641 / 0.711 |
| scikit-learn dense | 155.727 / 164.617 / 8.641 | 223.242 / 359.938 / 136.680 |
| scikit-learn CSR | 151.867 / 164.305 / 12.438 | 152.297 / 344.773 / 192.500 |

## Reproduce

The [Rust checker](../../tools/src/profile_summary/centroid.rs) pins the
published bytes. Supply one or more fresh reports from the same study
to get a separate table for each host:

```sh
cargo xtask centroid-summary
cargo xtask centroid-summary target/fresh.json
```

Keep the JSON keys in launch order. The checker matches the study and
binding revisions, source hashes, reference versions and seed-42 order
against the archive. Two rebuilt extensions may have new digests but
must still be distinct. Each of the 100 workers contributes separate
fit and prediction samples. The replay checks five wall and CPU times
per stage and recomputes all 32 recorded ratio endpoints. The earlier
[independent checker](../../benchmarks/studies/check_centroid.py) is
also available for comparison.

[Raw trials](centroid-a78092bc.json) · SHA-256
`0762badeccbd14783825eb26bce35c718ccb6a121588a9c8221efa491a574658`.
The [measurement revision](https://github.com/dmoliveira/scikit-learn-in-rust/tree/a78092bc50c97d501ed5a394313cd2735d16de71)
contains the new binding from `335fcf72` and the runner. The previous
binding is `0830d656`. To collect a fresh run, use separate build
directories and Python 3.12 environments; the example uses `uv`:

```sh
git worktree add --detach ../centroid-before 0830d656a95b98c1426bcb37fc45a0f353fe06bc
git worktree add --detach ../centroid-study a78092bc50c97d501ed5a394313cd2735d16de71
for tree in ../centroid-before ../centroid-study; do
  (cd "$tree" && uv venv --python 3.12 &&
   uv pip install -r benchmarks/requirements.txt psutil==7.2.2 maturin==1.16.0 &&
   .venv/bin/maturin build --locked --release --interpreter .venv/bin/python &&
   uv pip install --no-deps target/wheels/*.whl)
done
cd ../centroid-study
.venv/bin/python benchmarks/studies/centroid.py --before-python ../centroid-before/.venv/bin/python --output target/fresh.json
cd -
cargo xtask centroid-summary ../centroid-study/target/fresh.json
```

The run used macOS 26.4.1 arm64, rustc 1.100.1, CPython 3.12.16 and
the [pinned libraries](../../benchmarks/requirements.txt) with one
thread per engine. Seed 42 shuffles five rotations and their reverses.
Each engine occupies each launch position twice. Each round uses fresh
processes. We resample each forward/reverse pair together, enumerating
all 3,125 draws of five pairs and interpolating percentiles of the
medians. Intervals describe variation within this run only.

The host was shared. One-minute load averages at the endpoints were
25.35 and 17.81. `pmset` reported no thermal warnings. At 128 columns,
28/250 prediction calls took over twice their process CPU time; one
new dense prediction took 13.613 ms wall versus 0.424 ms CPU. At 2,048
columns this happened on 3/250 calls. All trials are retained.
