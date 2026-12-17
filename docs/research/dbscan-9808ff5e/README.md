# Can a column containing 1 still rule out a neighbor?

At radius 1, **0 and 1 can be neighbors**. What if the other value
in the column is 8? A row with an 8 cannot reach either of them.
The [first sparse filter](../dbscan.md) missed that distinction.
On the same boundary input, the new gap test cut median CSR fit time from
**9.948 to 0.211 ms** on Linux and **13.731 to 0.261 ms** on macOS.
The simpler single-axis CSR case got slower on both machines.

[Linux trials](x86_64/dbscan.json) · [macOS trials](arm64/dbscan.json) ·
[Decision rule](https://github.com/dmoliveira/scikit-learn-in-rust/pull/467#issuecomment-7797271688) ·
[Measurement jobs](https://github.com/dmoliveira/scikit-learn-in-rust/actions/runs/49993533471)

Replay both hosts offline from the repository root:

```sh
cargo xtask dbscan-summary --gap
```

The [Rust checker](../../../tools/src/profile_summary/dbscan/gap.rs)
verifies the reports, compiler records and library inventories, rebuilds
the signed neighborhoods with integers and checks the labels, core
indices and component bytes. It then recomputes all 64 interval
endpoints from 2,000 timed fits. Without `--gap` the command replays
the earlier three-layout study. The [original checker](../../../benchmarks/studies/check_dbscan.py)
provides an independent calculation.

## Try to break the shortcut

In each column let `inner` be the largest absolute value at or below
`eps`, and `outer` the smallest above it. Only use columns with values
on both sides and **`outer − inner > eps`**. For any pair on opposite
sides, `|b − a| ≥ |b| − |a| ≥ outer − inner`. One coordinate alone
rules out a Euclidean neighbor, even when the signs differ.
The [Lean proof](../../../proofs/Neighbors.lean) `radius_strict_gap`
derives this for integer coordinates from the squared distance bound.

Bucket each row by the first usable column above the radius, or by
one shared ID if there is none. Neighbors must have the same ID.
Within a bucket, visit candidates in the original widest-coordinate
order, breaking ties by row index. This preserves the addition order
of signed weights. The same rule applies to dense rows and CSR;
implicit zeros count. The Rust fit stores no neighborhood graph.

Each layout has 192 groups of five rows, 193 columns and 2,880 stored
CSR entries. The [first three encodings](../dbscan.md#which-pairs-can-we-skip)
keep readings `[0, 0, 1, 2, 5]` in the last column. For **chain**,
start with one-hot, move the reading to the next group column (wrapping
around) and store zero in the last column. Each group still has an 8
in its own column. No other group comes closer than 3 on that coordinate.
All four encodings have the same 2,496 directed neighbors including self.

| Layout | Projection alone | Old CSR filter | Strict gap, dense or CSR | Directed edges lost if equality allowed |
|---|---:|---:|---:|---:|
| Axis | 4,800 | 4,800 | 4,800 | 384 |
| One-hot | 912,050 | 4,800 | 4,800 | 0 |
| Boundary | 912,050 | 912,050 | 4,800 | 0 |
| Chain | 908,238 | 908,238 | 908,238 | 2 |

These are possible ordered pairs before the distance test, not counts
of calls. On chain the widest column has 952 zeros, five 8s, and one
each of 1, 2 and 5. The 952 zeros and the 1 can all reach one another
on that projection. Add the pairs among the 8s, the two remaining
self pairs and the two directions of the 1–2 edge: `953² + 5² + 2 + 2`.

**Why insist on a strict gap?** In the last chain group the next
column is column 0. Cutting at equality would give the reading 2
bucket 0, but leave the reading 1 in bucket 191. The reading 1 would
lose its neighbor of weight −1. Its neighborhood mass would rise
from 2 to 3, turning a border point into a core point. The incorrect
cut would change one core flag here and 192 on the axis layout.
The [boundary test](../../../tests/cluster.rs) moves the inhibitory
point one representable step either side of 2 and repeats with both signs.

## Where does the extra work pay?

**Old** is the [zero-only CSR filter](https://github.com/dmoliveira/scikit-learn-in-rust/tree/e3d55e0aea668782f3a76e1b47048d9f916f6948)
with dense projection alone. **Gap** is the [strict cut](https://github.com/dmoliveira/scikit-learn-in-rust/blob/9808ff5e4c8989f3743152e0ace7c6cc726ee723/src/cluster/density.rs)
on both representations. Times are medians in milliseconds, including
creation of a Python estimator, fitting and gathering its core rows.
Ratios are paired within rounds. **Above one favors the gap build.**
Wins count rounds in which it took less wall time.

| Host | CSR layout | Old | Gap | scikit-learn | Old / gap [95%] | Wins | scikit-learn / gap [95%] | Wins |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| EPYC | Axis | 0.247 | 0.276 | 6.552 | 0.889 [0.872, 0.947] | 0/10 | 23.919 [23.157, 24.680] | 10/10 |
| EPYC | One-hot | 0.192 | 0.211 | 5.424 | 0.919 [0.855, 0.941] | 0/10 | 25.595 [24.912, 26.743] | 10/10 |
| EPYC | Boundary | 9.948 | 0.211 | 5.450 | 46.969 [42.476, 47.739] | 10/10 | 25.630 [23.323, 26.197] | 10/10 |
| EPYC | Chain | 9.977 | 10.449 | 5.575 | 0.949 [0.930, 0.976] | 2/10 | 0.531 [0.520, 0.541] | 0/10 |
| M1 | Axis | 0.351 | 1.015 | 10.138 | 0.967 [0.338, 0.993] | 2/10 | 11.430 [8.702, 22.038] | 8/10 |
| M1 | One-hot | 0.276 | 0.254 | 7.973 | 1.095 [0.878, 1.204] | 7/10 | 32.116 [12.939, 33.326] | 9/10 |
| M1 | Boundary | 13.731 | 0.261 | 7.236 | 52.591 [50.627, 54.565] | 10/10 | 27.301 [26.129, 29.336] | 10/10 |
| M1 | Chain | 13.010 | 13.147 | 6.823 | 0.989 [0.962, 1.013] | 4/10 | 0.517 [0.504, 0.527] | 0/10 |

**Decision: keep the strict rule.** Both boundary CSR lower bounds
exceed one. Every worker agreed on the partition, 576 core rows and
their representation-specific buffers. The cutoff does extra work
even where no additional pair can be excluded. All three other CSR
intervals on Linux favor the old build. Scikit-learn won every chain
round on both hosts. The quadratic worst case remains.

Do not divide the time columns to reconstruct a paired ratio. On the
virtual M1, in axis round 9 the gap worker's median was **10.280 ms**
of wall time but **0.749 ms** of process CPU. The two builds' separate
wall medians give a much larger apparent regression than the paired
ratios. The archive retains every trial, including these pauses.

| Host | Dense layout | Old | Gap | Old / gap [95%] | Wins |
|---|---|---:|---:|---:|---:|
| EPYC | Axis | 1.705 | 1.204 | 1.387 [1.323, 1.456] | 10/10 |
| EPYC | One-hot | 141.357 | 1.222 | 116.405 [108.609, 117.745] | 10/10 |
| EPYC | Boundary | 146.959 | 1.251 | 115.849 [115.422, 118.770] | 10/10 |
| EPYC | Chain | 146.183 | 127.724 | 1.131 [1.109, 1.167] | 9/10 |
| M1 | Axis | 3.233 | 2.265 | 1.041 [0.288, 2.216] | 6/10 |
| M1 | One-hot | 272.774 | 2.015 | 130.270 [85.240, 139.040] | 10/10 |
| M1 | Boundary | 246.669 | 1.849 | 133.615 [125.624, 138.570] | 10/10 |
| M1 | Chain | 236.979 | 235.802 | 1.004 [0.987, 1.021] | 6/10 |

The dense scan changed too. It now finds both extrema in one pass
and skips zeros when updating them. Dense axis and chain had the
same candidate counts in both builds, so their timing changes cannot
be explained by excluding more pairs.

### Boundary CPU and process memory

| Host | Engine | CPU ms | RSS before MiB | Peak MiB | Growth MiB |
|---|---|---:|---:|---:|---:|
| EPYC | Old CSR | 9.989 | 143.422 | 145.596 | 2.172 |
| EPYC | Gap CSR | 0.223 | 143.184 | 145.170 | 1.986 |
| EPYC | scikit-learn CSR | 5.447 | 143.406 | 151.469 | 8.092 |
| EPYC | Old dense | 146.985 | 144.727 | 147.691 | 2.973 |
| EPYC | Gap dense | 1.265 | 144.498 | 147.396 | 2.902 |
| M1 | Old CSR | 13.747 | 126.414 | 127.219 | 0.820 |
| M1 | Gap CSR | 0.272 | 126.227 | 127.039 | 0.789 |
| M1 | scikit-learn CSR | 7.216 | 125.828 | 134.422 | 8.562 |
| M1 | Old dense | 246.619 | 127.773 | 130.117 | 2.484 |
| M1 | Gap dense | 1.860 | 127.836 | 129.906 | 2.023 |

These are separate process medians. The first fit samples RSS with a
requested 0.5 ms interval after input preparation. Brief peaks can
escape sampling. Growth is peak minus baseline **within** each process.
The offline command prints all four layouts.

## Reproduce the comparison

The [workflow](../../../.github/workflows/dbscan.yml) builds two
isolated release wheels at the linked commits. Of the library, binding
and wrapper sources only `src/cluster/density.rs` differs. Both include
the repeated-coordinate correction; all measured coordinates are unique.
Run **Matched DBSCAN radius graphs** manually or use the
[two-worktree instructions](../dbscan.md#repeat-the-two-builds) with
`e3d55e0aea668782f3a76e1b47048d9f916f6948` for `before` and
`9808ff5e4c8989f3743152e0ace7c6cc726ee723` for `filter`. Keep the
runner in the second checkout. For the last step run
`cargo xtask dbscan-summary --gap target/dbscan-repeat.json` from
this checkout. A fresh report gets its own summary. Only the two
published hosts supply the decision.

The [runner](https://github.com/dmoliveira/scikit-learn-in-rust/blob/9808ff5e4c8989f3743152e0ace7c6cc726ee723/benchmarks/studies/dbscan.py)
uses one thread per engine, scikit-learn 1.10.0, NumPy 2.3.5 and
SciPy 1.18.1. Per layout it shuffles five engines with seed 42,
rotates them and immediately reverses each order. Every engine
occupies each position twice. Each of 400 fresh workers times five
fits after warm-up and checks the last fit. For each ratio take the
median of ten within-round ratios of worker medians. The interval
uses the 2.5th and 97.5th percentiles across all 3,125 ordered
resamples of the five forward/reverse pairs. These intervals describe
variation within a host and a constructed input, not across datasets.

Both hosts used Rust 1.100.1 ([Linux](x86_64/toolchain.txt),
[macOS](arm64/toolchain.txt)). The AMD EPYC 9V45 ran CPython 3.12.16
with [two OpenBLAS libraries](x86_64/libraries.json); its temperature
reading is for NVMe. On the virtual Apple M1, CPython 3.12.10,
[threadpoolctl](arm64/libraries.json) reported only OpenMP. macOS
reported no recorded thermal warning. Neither gives CPU temperature.
The reports include load before and after each run.

| Original archive | Artifact ID | ZIP SHA-256 |
|---|---:|---|
| Linux x86-64 | 17087239142 | `68ebeb7fdb6bb71673e5d4be3e80d00c0ab8e38a69b7b82ee7f83cdd39b325cb` |
| macOS arm64 | 17088692727 | `6b606c1f44489c41bc14f72182d431989d4387f9c58cdf472b4fb03fe1f71fe1` |
