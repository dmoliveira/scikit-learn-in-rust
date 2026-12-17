# Can the same forest split the same rows and still disagree?

**Yes.** Give scikit-learn the same housing rows, targets, bootstrap
samples and seed. On Linux and macOS, every training row ended up with
the same neighbors in its leaf. Yet **22 of 2,000 test predictions
changed**. Two columns can split the training data equally well and
disagree about a new house.

[Trace one query](#follow-query-1) · [Replay the trees](#replay-the-trees) ·
[Repeat the timed workloads](#did-the-timing-reversals-repeat) ·
[First two-host study](../curves-d9d3ceb/README.md)

## Start with the input bytes

The [second workload run](https://github.com/dmoliveira/scikit-learn-in-rust/actions/runs/49926791770)
matched all 31 timed inputs. The separate **untimed** housing control
used the same generator on both machines. Compare its [Linux](x86_64/forest.f64le)
and [macOS](arm64/forest.f64le) buffers: 3,978 of 108,000 binary64 values
differed (3,182 training features, 136 training targets, 640 test features
and 20 test targets). The largest change was `1.14e-13` or less. All
values agree after conversion to binary32.

Hold the data fixed instead. The second row below replays the **Linux
bytes** on an M5 Pro. All three columns report median RMSE across seeds
42–49. The first two compare with the test targets. The third compares
the two prediction vectors directly.

| Run | Rust vs truth | scikit-learn vs truth | Rust vs scikit-learn |
|---|---:|---:|---:|
| [Linux generated](x86_64/forest.json) | 26.78925 | 26.99754 | 6.79229 |
| [M5 replay](m5-replay.json) | 26.78925 | 26.98012 | 6.77779 |
| [Virtual M1 generated, different bytes](arm64/forest.json) | 26.76597 | 26.99520 | 6.77501 |

All eight Rust target scores and all 28 within-Rust seed-pair distances
agreed exactly on the matched bytes. The largest change in scikit-learn
target RMSE was 0.03274. Sharing separate PCG64 bootstrap counts between
engines brought their gap down to 2.36629 on Linux and 2.37381 on the M5.
That experiment measures **agreement**, not a gain in predictive quality.
The following trace isolates scikit-learn alone, using its own draws.

## Follow query 1

Use zero-based indices. Start at the root of tree 5, seed 42, and take
`RRRRLRLR` (right four times, then left, right, left, right). Only three
training rows remain. Repeated bootstrap draws give their weights.

| Training row | Weight | Column 0 | Column 1 | Target |
|---|---:|---:|---:|---:|
| 4033 | 3 | 1.95877 | 0.95699 | 440.49107 |
| 4453 | 3 | 1.75986 | 1.37454 | 478.97394 |
| 8807 | 2 | 1.76230 | 0.46871 | 448.13808 |
| Test query 1 | — | 1.52851 | 0.66174 | hidden |

Linux asks **column 0 ≤ 1.76108**. macOS asks **column 1 ≤ 1.16577**.
Each cut isolates 4453. Before continuing, which side contains that row
on each machine? Where does the query go?

<details>
<summary>Reveal the routes and the change in the forest average</summary>

4453 goes left on Linux and right on macOS. The query goes left on
both. It gets 478.97394 on Linux. On macOS a further split on column 6
leads to 4033 and 440.49107. All other trees give the same answer for
this query, so the forest difference is `(478.97394 − 440.49107) / 16`
or **2.40518**. The predictions are 451.02958 and 448.62440.

</details>

### Is either cut worse on the training rows?

For each side let `S` be its weighted target sum and `W` its total
weight. Minimizing squared error is equivalent to maximizing
`S_left² / W_left + S_right² / W_right`. Swapping sides leaves this
quantity unchanged. At this node **six of 16** midpoints maximize it.

The [Rust replay](../../../benchmarks/src/forest_replay.rs) aligns children
by training membership, reversing them where necessary. It checks the
weighted mean at **every** node, including leaves no test query reaches.
At each different cut it enumerates every midpoint between distinct
binary32 feature values and scores it with exact fractions of the
original binary64 targets. Both cuts were optimal at **all 39** changed
nodes, across 2,224 candidates. This enumeration tests mathematical
optimality; it does not simulate the splitter's near-constant tolerance.

**Why check a square?** Let the two children have masses `a, b` and
weighted target sums `l, r`. Subtract the unsplit score `(l+r)²/(a+b)`
and multiply by the fixed parent mass. The [Rust ranking](../../../benchmarks/src/forest_replay/ties.rs)
is `(b·l − a·r)²/(a·b)`. Reversing the two children flips the sign
inside the square. If the gain is nonzero, the two means `l/a` and `r/b`
differ, so a query routed left by both **stumps** gets different answers.
[Lean: `split_gain_swap`](../../../proofs/Baselines.lean) proves the
identity after clearing denominators. In a deeper tree we still have to
follow both routes to their leaves.

* The first difference in tree and depth-first order was tree 2,
  `RRRLRRR`. Columns 2 and 3 gave the only two optimal cuts among 248.
  They sent queries 765 and 1405 to different training groups.
* Across 16 trees, 13 had different cuts. Of the 39 changed cuts, 17
  exchanged left and right, and 11 were below an earlier change.
  Stopping at the first change misses query 1081 in tree 9.
* All 9,557 leaves matched by training membership. The 22 switched
  tree–query pairs account for exactly the 22 changed predictions.
  Their largest absolute change was 12.46903; RMSE **between the two
  scikit-learn prediction vectors over all 2,000 rows** was 0.51888.

### Can one rounding step change the winner?

Reduce the example to a depth-one tree on the two columns above, with
the same three rows and weights. The [probe](../../../benchmarks/forest_portability.py)
emulates `sum + weight × target` with exact fractions. Round the product
first and then the addition, or round the complete expression once.

| Arithmetic | Best column 0 score | Best column 1 score |
|---|---|---|
| Separate | `0x1.982fa921ca6e0p+20` | `0x1.982fa921ca6dfp+20` |
| Fused | `0x1.982fa921ca6e0p+20` | `0x1.982fa921ca6e0p+20` |

The first row favors column 0 by one representable step. The second
ties. In scikit-learn 1.10.0, the [weighted update](https://github.com/scikit-learn/scikit-learn/blob/1.10.0/sklearn/tree/_criterion.pyx#L842-L870)
feeds the [split score](https://github.com/scikit-learn/scikit-learn/blob/1.10.0/sklearn/tree/_criterion.pyx#L965-L973).
The [strict comparison](https://github.com/scikit-learn/scikit-learn/blob/1.10.0/sklearn/tree/_splitter.pyx#L464)
keeps the first winner on a tie. With stump seed 0, Linux chose 0 and
macOS chose 1; with seed 2 both chose 0. The stump stops one split
earlier than the forest, so its macOS seed-0 prediction is the two-row
mean, 443.54988. This demonstrates a sufficient rounding mechanism.
The experiment did not inspect the instructions executed by either wheel.

**Change only training precision.** Round the training targets to
binary32 and promote them back to binary64. Keep features, test truth
and bootstrap samples fixed. The maximum target perturbation is
`3.05e-5` or less. Both arithmetic variants now tie, and both machines
choose column 1 with seed 0 and column 0 with seed 2.

| Different across hosts, out of eight forest seeds | Bootstrap hashes | Split hashes | Prediction hashes | Target RMSEs |
|---|---:|---:|---:|---:|
| Original training targets | 0 | 8 | 8 | 8 |
| Rounded training targets | 0 | 0 | 0 | 0 |

Rounding also changed individual Linux target RMSEs by up to **0.09059**
in absolute value. Treat it as a diagnostic. It changes the fitted
problem and does not guarantee portable forests on other data.

## Replay the trees

From the repository root, choose a zero-based test row from 0 to 1,999.
The Rust command uses the checked-in files. Once Cargo dependencies are
cached, it runs offline without Python, a dataset download or a fresh fit.

```sh
cargo xtask forest-replay
cargo xtask forest-replay 1081
cargo xtask forest-replay 0
```

The default is [query 1](#follow-query-1). Before explaining a row, the
command checks the split and snapshot hashes, every node mean, both
prediction hashes and the complete [comparison](traces/comparison.json).
It scores all 2,224 candidate midpoints at the 39 changed cuts.

Try **1081**. Why do the paths differ even *before* the query switches
training groups? Tree 9 exchanged two children higher up. At `RLRRLLL`
on Linux and `RLRRLLR` on macOS, all eight cuts tie on two training rows.
The query goes left on both hosts but lands in different groups:
`(389.88553 − 277.19530) / 16 ≈ 7.04314`. In contrast, **query 0**
reaches matching groups in all 16 trees.

<details>
<summary>Independent reference and fresh captures</summary>

The [reference replay](../../../benchmarks/compare_forest_traces.py)
uses Python 3.12 with the [pinned requirements](../../../benchmarks/requirements.txt).
It checks the two trees together, following corresponding children in
each. Rust routes them independently and joins nodes by training rows.

```sh
traces=docs/research/curves-e3e5f13/traces
python benchmarks/compare_forest_traces.py "$traces/linux" "$traces/apple" > comparison.json
diff -u "$traces/comparison.json" comparison.json
```

The [comparison](traces/comparison.json) uses numeric arrays from
[Linux](traces/linux/seed42.npz) and [macOS](traces/apple/seed42.npz)
for seed 42. It verifies actual bootstrap indices, tree structure and
predictions reconstructed by routing every query. Other seeds and the
rounded control use the recorded [Linux](traces/linux/summary.json)
and [macOS](traces/apple/summary.json) fingerprints. The [trace workflow](../../../.github/workflows/forest-portability.yml)
fits both hosts on the Linux input. To repeat locally, choose a new
output directory and compare runs made from the same revision:

```sh
python benchmarks/forest_portability.py target/my-trace
```

To repeat the separate **cross-engine** experiment, first build the
[release binding](../performance.md#reproduce), then run:

```sh
data=docs/research/curves-e3e5f13/x86_64
python benchmarks/forest_gap.py --replay-split "$data/forest.f64le" --match "$data/forest.json"
```

</details>

## Did the timing reversals repeat?

Yes, with different magnitudes. This [second build](https://github.com/dmoliveira/scikit-learn-in-rust/tree/e3e5f13ad257c8899f28d340451be045316b5242)
ran on a different EPYC model. Keep it separate from the
[first run](../curves-d9d3ceb/README.md). The 62 host–workload records
matched the first run's inputs, engine orders and quality checks. The
table shows the median **scikit-learn default / native Rust prediction**
ratio and its 95% interval. Above one favors Rust.

| Data | Train | Queries | [Linux · EPYC 9V74](x86_64/images.jsonl) | [macOS · virtual M1](arm64/images.jsonl) |
|---|---:|---:|---:|---:|
| Digits | 1,437 | 1 | 3.183 [2.704, 3.358] | 1.640 [1.634, 1.755] |
| | 1,437 | 32 | 1.164 [1.152, 1.181] | 1.448 [1.384, 1.587] |
| | 1,437 | 360 | 0.788 [0.785, 0.793] | 1.348 [1.312, 1.436] |
| | 1,437 | 4,096 | 0.711 [0.709, 0.713] | 1.241 [1.205, 1.253] |
| MNIST | 60,000 | 32 | 0.594 [0.592, 0.597] | 1.284 [1.248, 1.390] |
| Fashion-MNIST | 60,000 | 32 | 0.591 [0.588, 0.594] | 1.320 [1.161, 1.479] |

On the M1, the 60,000-row MNIST fit cost Rust an extra 44.87 ms.
Saving 27.75 ms per prediction batch covered it in two batches in the
median projection, and in six of ten individual rounds at that point.
Median prediction peak RSS was 769.94 vs 482.47 MiB, growth from
phase baseline 45.30 vs 0.18 MiB. On EPYC the native fit and prediction
both cost more (768.03 vs 494.20 MiB peak, 44.97 vs 1.64 MiB growth).

For regular 8,192 × 64 logistic regression, use the
[offline summary](../../../BENCHMARKS.md#how-many-prediction-batches-repay-a-slower-fit)
to recompute both the projected first batch that repays the native fit
and the fraction of rounds that actually broke even at that count:

```sh
data=docs/research/curves-e3e5f13
cargo xtask curve-summary "$data/arm64/linear.jsonl" "$data/x86_64/linear.jsonl"
cargo xtask curve-summary --rss "$data/arm64/images.jsonl" "$data/x86_64/images.jsonl"
```

| Host | Queries | Extra fit (ms) | Saved per batch (ms) | First batch [95%] | Rounds recovered there |
|---|---:|---:|---:|---:|---:|
| [EPYC](x86_64/linear.jsonl) | 32 | 3.33448 | 0.08357 | 40 [40, 41] | 4/10 |
| | 4,096 | 3.52152 | −0.15170 | Never | — |
| [M1](arm64/linear.jsonl) | 32 | 2.80238 | 0.05613 | 50 [42, 56] | 6/10 |
| | 4,096 | 3.25125 | −0.10915 | Never | — |

The first run projected **27 and 66** at 32 queries. At 4,096 none
of this run's 3,125 whole-pair resamples on either host recovered.
Both runs used ten balanced rounds and seven calls per phase per
worker, one thread, rustc 1.100.1 release, NumPy 2.3.5, SciPy 1.18.1
and scikit-learn 1.10.0. [Linux](x86_64/libraries.json) used OpenBLAS,
Python 3.12.16 and four visible CPUs; [macOS](arm64/libraries.json)
used Accelerate, Python 3.12.10 and three. At the linear start, one-minute
load was 4.32 and 30.25. Linux reported only an NVMe temperature,
macOS no thermal warning. The intervals describe these shared runners.

## Artifact provenance

Original ZIP digests for [timings and housing buffers](https://github.com/dmoliveira/scikit-learn-in-rust/actions/runs/49926791770)
at `e3e5f13` and [two-host traces](https://github.com/dmoliveira/scikit-learn-in-rust/actions/runs/49933967831)
at [`e41f274`](https://github.com/dmoliveira/scikit-learn-in-rust/tree/e41f274ba22eb0dfd6501d7f0470b5288bd50f20):

| Artifact | ID | SHA-256 |
|---|---:|---|
| Linux workloads | 17059267267 | `8e4fdea762972d4c275068d25f36d7e7aa3a2f53cd0f4566cca18c868d1811c8` |
| macOS workloads | 17061107973 | `e5b7882b38a595bbe317a5dda0d746d96ecd788f4d540aaec6fd3bf7dfcb6011` |
| Linux trace | 17062805204 | `098a0ee5a08409d9b19c40b7c3ffff5efd2d4dd4bba38979f2b45c5509632db4` |
| macOS trace | 17062171456 | `3c221316eddb681f6d3bb2541c4bbda5e80263a3ee8235d7ca4a81d7269084f2` |

The [earlier trace](https://github.com/dmoliveira/scikit-learn-in-rust/actions/runs/49933324142)
without the three-row probe produced byte-identical tree archives on
each host. A local M5 Pro with macOS 26.4.1 and Python 3.12.16 also
reproduced the hosted macOS tree archive. The M5 cross-engine replay
used the default-feature release binding at `e3e5f13`, SHA-256
`63a07846c303d79481eb7954a31375928c58488e4a3081d3f928d61db765c38c`.
