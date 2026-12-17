# What if only the axes turn?

The **same horizontal line** catches 80 unusual points with no false
alarms on the left. After a 45° turn, how many points above the line
belong to the ordinary cloud?

![Two views of 800 test points, with a horizontal line at 0.14. At left the line separates the clouds. At right it flags 51 shifted and 324 normal points.](rotation-cloud.svg)

The distances between pairs of points are unchanged. The rule `y > .14`
still uses the second coordinate, which now mixes the long and narrow
directions. In the right panel use `(x′ + y′) / √2 > .14` instead.
That turns the line with the cloud and restores all 800 answers.
This [illustration](../../benchmarks/studies/rotation_cloud.py) uses
seed 42 and half the known shift as a threshold. The forests below
never receive that threshold.

**Does letting the tree cut at any angle help?** Sometimes. The
random directions gave up most of the original advantage on this cloud.
On two real tasks, neither prototype met the conditions for further work.

[Experiment](../../benchmarks/studies/rotations.py) ·
[All 256 forests and timings](rotations-0be50352.json) ·
[Independent tree traversal](../../benchmarks/studies/check_rotations.py)

## Decision rule for the repeat

Retain the [original decision rule](https://github.com/dmoliveira/scikit-learn-in-rust/blob/22ab0a9a36e62dfc1d6669f24277f606c6ea25d9/docs/research/pilots.md)
for each real task. Compare oblique with axis-aligned splits. Require:

1. A mean improvement of at least **.01** in balanced accuracy for
   Wisconsin diagnostic classification or average precision for detecting
   unseen nines. Weight both orientations and each seed equally.
2. A positive mean difference separately before and after rotation.
3. At least **half** the axis prediction throughput. Use the ratio of
   the two median throughputs across seeds and views, as in the original
   study. Also report the median paired ratio: the two summaries can fall
   on opposite sides of .5.

Require all three in **both** the original seed panel (42–49) and the
next panel (50–57), using the corrected streams. Report both panels
regardless of outcome. The two synthetic tasks illustrate mechanisms;
they cannot pass a real-data gate. Both real datasets recur across seeds.
This checks sensitivity on those datasets, not generalization to new ones.

### What changes in the repeat?

* Freeze data generation, splitting, rotation and the 16-tree, depth-eight,
  256-row budget. Keep up to four candidate projections per classification
  node and one per isolation node. The original seed vector `[seed, 0, 0]`
  starts the same PCG64 stream as `seed`. Separate sampling from data
  generation and fix the samples, directions and cut fractions by tree
  and node position before traversing either orientation.
* Fit both families on the same rows. Use ten paired prediction calls per
  case, five in each order, after warm-up. Time array traversal and scoring
  separately from quality metrics. For the axis implementation gather
  only the chosen column. Include node counts: a constant feature can end
  an isolation branch early.
* Hold directions fixed in the displayed coordinates for the primary
  comparison. For a separate control, rotate the normals of an already
  fitted forest with the points. If points and normals move together,
  their dot products are unchanged in exact arithmetic. Compare routing
  before averaging the predictions.

## What changed when the points turned?

Each score is a mean over 16 seeds. The change column averages the
**absolute** difference within a seed, so gains and losses cannot cancel.
Fit and prediction columns give medians over seeds and both views.

| Task | Cuts | Original → rotated | Mean absolute change | Fit ms | Thousand queries/s |
|---|---|---:|---:|---:|---:|
| Noisy boundary | Axis | .9654 → .9550 | .0106 | 8.72 | 666.2 |
| | Oblique | .9639 → .9652 | .0030 | 9.56 | 398.7 |
| Thin cloud | Axis | .8289 → .2480 | .5810 | 12.31 | 141.7 |
| | Oblique | .3803 → .3706 | .0886 | 12.03 | 110.4 |
| Wisconsin diagnostic | Axis | .9489 → .9497 | .0145 | 12.76 | 175.5 |
| | Oblique | .9555 → .9550 | .0105 | 14.15 | 112.0 |
| Unseen nines | Axis | .1384 → .1512 | .0588 | 7.48 | 232.1 |
| | Oblique | .1614 → .1475 | .0635 | 12.71 | 76.1 |

For classification, use balanced accuracy (mean recall of the two
classes). For isolation, use average precision, the area obtained by
weighting precision by each increase in recall. Admit tied scores
together. If you connect the precision–recall points with straight
lines instead, the **trapezoidal PR-AUC** on the cloud is .8210 → .2426
for axis cuts and .3725 → .3625 for oblique cuts. On digits those
figures are .1335 → .1461 and .1567 → .1426, respectively.

The cloud's standard deviations are 1 and .055. The last 80 test
points move .28 along the narrow direction. Across the 16 splits,
oblique cuts beat axis cuts **once** in the original orientation and
**15 times** after the turn. A smaller response to rotation can come at
the cost of missing a useful alignment. For the classification control,
take two standard-normal coordinates and add independent Gaussian noise
with standard deviation .1 to the first before thresholding at zero.
Both synthetic tasks have 800 training and 800 test rows.

### Do the real tasks justify the cost?

| Task | Seeds | Original gain | Rotated gain | Mean gain | Throughput ratio | Median paired ratio |
|---|---|---:|---:|---:|---:|---:|
| Wisconsin | 42–49 | +.0145 | +.0022 | +.0083 | .610 | .637 |
| Wisconsin | 50–57 | −.0013 | +.0083 | +.0035 | .630 | .629 |
| Nines | 42–49 | +.0088 | −.0325 | −.0118 | .350 | .388 |
| Nines | 50–57 | +.0372 | +.0250 | +.0311 | .331 | .376 |

**Stop at the lesson.** On the [Wisconsin diagnostic data](https://doi.org/10.24432/C5DW2B)
neither panel reached .01 mean gain. Fit a standard scaler on the 369
training rows and test on 200 (35% stratified holdout). For the
[digits](https://doi.org/10.24432/C50P49) experiment, divide by 16 and
hold out 40% by class. Remove nines from training, leaving 970 rows.
Rank 719 test points, including 72 nines. The second panel cleared both
quality thresholds, but managed only a third of the axis throughput.
Real-data rotations compose eight rounds of random plane rotations
applied to training and test after the split.

Some of the timing difference reflects the trees themselves. On the
original digits an axis tree can select a pixel that is constant within
a node. That ends the branch. The mean number of internal nodes per
forest was **357** for axis cuts and **1,057** for oblique cuts. After
rotation it was **1,086** and **1,071**. The ratio of median throughputs
went from .213 to .536 across these views. Equal depth and sample limits
need not give equal numbers of dot products or memory reads.

## How does the experiment work?

One projection kernel gathers a coordinate or takes a dot product with
a normalized Gaussian vector. At a classification node, evaluate all
distinct splits for each candidate and minimize weighted binary Gini.
Identical values travel together. Equal costs favor the
smaller left child, then the earlier candidate. If the floating-point
midpoint rounds to the upper value, use the lower value instead.
Values equal to the cutoff go left. Average positive-class fractions
over leaves and call .5 positive.

At an isolation node, draw a cut uniformly over the projected range.
A leaf with `n` training rows adds `c(n) = 2 × (1/2 + … + 1/n)` to
its depth, with `c(1) = 0`. The anomaly score is
`2^(−mean adjusted depth / c(256))`. These are Python prototypes of
axis and random-projection isolation, with no claim of matching a
particular Extended Isolation Forest implementation.

For each seed, use PCG64 children `(task, 0)` through `(task, 4)` for
samples without replacement, distinct coordinates, Gaussian normals,
cut fractions and timing order. Task indices 0–3 follow the first
table. Allocate 255 possible split positions per tree in breadth-first
order. For a one-based position `k` the children are `2k` and `2k+1`.
A constant projection can end one branch without changing any other
branch's draws. Refit from scratch after rotation.

In the **transport control**, keep each fitted partition and turn its
normal with the test points. Of 2,579,456 query–tree paths, seven
changed leaf, all from the original Wisconsin axis forests. Three
points had been exactly on a cut. For example, seed 42, tree 0, test
row 176, depth 5 went from distance zero to `+3.33e−16` above the cut.
The largest change in signed distance at a first disagreement was
`5.00e−16`. No final class label or isolation score changed. The
archive includes each affected row and both margins. The tolerance
used to check the rotation matrix does not override tree comparisons.

### Why repeat the first timing result?

The [original run](rotations-1309b8e.json) gave digits a mean gain
near .016 but a throughput ratio of **.494**. Its median of paired
ratios was **.526**. Repeating that implementation gave **.541** in
an [unversioned dry run](rotations-preflight.json) and **.487** in
a [revision-bound replay](rotations-89528037.json). All 32 input
hashes and 128 scores matched. The [old chart](rotation.svg) shows
the original eight-seed cloud results. The old code copied every
feature before selecting one coordinate. It also drew directions in
traversal order. Changing several controls together prevents attributing
the timing difference to just one change.

The repeat uses one thread on a shared M5 Pro. Fit times cover tree
growth after generating the plan. After one warm-up, divide the query
count by the median time of ten calls including traversal and aggregation.
Check outputs after each timed call. These Python measurements describe
one host. Split variation, machine load and the choice of denominator
all matter near a decision boundary.

## Reproduce

From the repository root with Rust and `uv` installed:

```sh
cargo xtask rotations
```

Rust prepares the pinned Python 3.12 environment. Both real datasets
come with scikit-learn. The command redraws the 800 points, compares
the SVG, checks the three earlier reports and replays the published
forests. Look at **unseen nines, seeds 50–57**. The mean gain passes,
but the throughput ratio of .331 misses the .5 requirement. The median
of paired ratios appears alongside it for comparison.

To time a fresh experiment, choose a new output path. Then check it:

```sh
cargo xtask rotations --output target/rotation-repeat.json
cargo xtask rotations --check target/rotation-repeat.json
```

The checker shares fixture loading, rotation
and numeric hashing. It regenerates schedules by stream address, checks
the original 32 inputs, ranks candidate costs by integer cross-products,
and routes both sets of query IDs while growing each tree in heap order.
It verifies all 160,564 splits through the resulting paths and outputs,
checks the path correction against harmonic sums, recomputes both PR
areas and rebuilds the decisions from the recorded times. Input and
prediction hashes are byte-exact: different math libraries can change
the last bits. A new timing result need not match the archived ratio.
