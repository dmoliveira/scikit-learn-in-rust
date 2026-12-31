# Repeated readings: what is the independent unit?

Use a group ID to describe what two rows share. A bench can shift all its
measurements. Repeated measurements of one device should travel together
across folds. A cluster bootstrap draws a whole group at a time. These
Rust APIs are opt-in and work with the default features. For fixed-class
classification, see the [paired balanced-accuracy example](balanced-bootstrap.md).

## A shared offset on each bench

`linear_model::GroupedRidge` fits a population intercept and slopes.
Supply the residual variance `v > 0`, shared intercept variance `u >= 0`
and penalty `alpha >= 0`. The error covariance for a bench with `m`
readings is `v I + u 11ᵀ`. Different benches are independent. For residuals
`r` on a bench, its contribution to the loss is

```text
sum((r - mean(r))²) / v + m * mean(r)² / (v + m * u).
```

Add `alpha * sum(slopes²)` **once**. The intercept is free. Center the
bench means with weights `m / (v + m * u)`. Dividing by group size alone
would give a different answer on unequal groups. Each feature and the
response supply one scaled deviation per reading and one scaled, centered
mean per bench. The design has `n + groups` rows. It needs no sample-by-sample
covariance matrix, even for one long bench.

For `x = [0,1,2,3]`, `y = [0,1,5,6]` and groups `[A,A,B,B]`, setting all
three parameters to one gives slope 1.30 and intercept 1.05. Setting `u`
to zero recovers ordinary Ridge at unit residual variance, slope 11/6.
At zero penalty the dense solver returns minimum-norm slopes at its
numerical rank. The returned `LinearModel` predicts new groups without
estimating their offsets. Choose variance settings using training groups
only. The [Ridge tests](../../tests/grouped_ridge.rs) also compare the
coefficients against explicit Cholesky whitening with an intercept column.

### Future readings from known devices

At `x = 4` the population forecast above is 6.25. If device A is still
in service, its two training residuals sum to −2.4. The conditional
forecast adds `u * sum(residuals) / (v + m * u)`, here −0.80. Device B
gets +0.80. A new device has no observations to condition on.

```rust
use sklearn_rust::{array, linear_model::GroupedRidge};

fn main() -> sklearn_rust::Result<()> {
    let gls = GroupedRidge { alpha: 1., residual_variance: 1., shared_variance: 1. };
    // A time split: only the first four readings are available at fit time.
    let fit = gls.fit_conditional(&array![[0.], [1.], [2.], [3.]],
                                  &array![0., 1., 5., 6.], &[19, 19, 81, 81])?;
    let (later, seen) = fit.predict_conditional(&array![[4.], [4.]], &[19, 81])?;
    assert_eq!(seen, [true, true]);
    assert!((later[0] - 5.45).abs() < 1e-12 && (later[1] - 7.05).abs() < 1e-12);

    // Whole-device holdout: every reading of device 22 was excluded.
    let q = array![[4.], [5.]];
    let (new, seen) = fit.predict_conditional(&q, &[22, 22])?;
    assert_eq!(seen, [false, false]);
    assert_eq!(new, fit.predict_population(&q)?);
    Ok(())
}
```

Split first and fit again inside each fold. Estimating adjustments on
the full table leaks future targets. Queries never update the offsets.
`offsets()` lists the key, training count and offset for each observed
device in ascending order. With zero shared variance the mask still
distinguishes known devices and all predictions use the population trend.

The fitted state adds one record per group. The adjustment uses exact
binary sums of the training targets and fitted population predictions,
then rounds the ratio to `f64`. This avoids overflowing either `m * u`
or the residual sum. The population fit and forecasts must themselves
be finite. The [joint fit checks](../../tests/conditional_grouped_ridge.rs)
use a separate indicator column per device in a small reference solve.

## A device disappears during observation

`survival::RiskSet::new` takes aligned durations, failure flags and strictly
increasing positive cut points. Each subject starts working at time zero.
For `(start,end]`, a failure in the interval supplies a one, and a device
still working through `end` supplies a zero. Censoring inside the interval
leaves its label unknown. Censoring at zero omits the observation; failure
at zero is invalid. Failure after the last cut gives zeros at every cut.

`rows()` yields a source index, interval index and failure flag. For the
[six sensors](../../tests/survival.rs) there are 12 records at cuts 2, 5
and 9. The usable counts are 6, 4 and 2, with one failure each. Endpoint
support is 6, 5 and 4 because earlier failures still have a known cumulative
outcome. An empty interval has `hazard() == None`. Inspect `omitted_partial`
and `omitted_observations()` before fitting. Discarding partial exposure
can bias these fractions. Kaplan–Meier uses event times and risk sets
defined at those times.

For cumulative failure scores, first predict for every held-out device.
Then use `endpoint_rows(index)` on the held-out risk set to pair each
source row with its known status at that cut (indices start at zero).
An earlier failure still counts as a failure. At time 3, for instance,
two failures at times 1 and 3 and one device still working give a Brier
score of `11/48` for a constant 0.75 forecast. Filtering `rows()` to the
last interval would discard the first failure. The iterator yields
`endpoint_support` pairs. With zero support, leave the score undefined.
These scores describe devices with known status and can be biased by
censoring.

The grouped prediction example in the test splits device IDs first, fits
the feature mean and logistic model on training rows only, and predicts
all three intervals of each query in order. Only the centered reading
and horizon enter the model. Changing held-out durations to NaN leaves
the fit and predictions unchanged. `survival_curve` sums `ln(1-h)` using
`ln_1p` and evaluates cumulative failure with `exp_m1`. The observed
fractions above give survival 5/6, 5/8 and 5/16. A hazard of one makes
survival zero at that and all subsequent horizons.

## Do risks rank events within each fleet?

`survival::harrell_concordance` compares fixed predictions for an observed
event with later observations. An event and a censor at the same time are
also comparable; two events at the same time are not. Equal predictions,
including the two signs of zero, receive half credit. Select
`RiskDirection::HigherIsEarlier` when larger predictions mean earlier events,
or `LowerIsEarlier` for the opposite convention. Durations must be finite and
nonnegative and predictions finite. Unlike `RiskSet`, this ranking statistic
also accepts an event at time zero.

`within_stratum_concordance` reports each fleet in ascending key order,
including fleets with no comparable pairs. Its macro mean gives each
**supported** fleet one vote; its pair-weighted mean gives every comparable
within-fleet pair one vote. Neither compares pairs across fleets. Call
`require_complete()` to reject a report with any unsupported fleet. Counts
use `u128`; reported scores are rounded to `f64`.

In the [checked example](../../examples/stratified_concordance.rs), the first
fleet has seven comparable pairs, five concordant and one tied, for 11/14.
The second has two comparable pairs and scores zero. The supported-only
mean is 11/28, while the pair-weighted score is 11/18. A third fleet has
no pairs, so the example reports the supported-only mean but rejects it
when complete coverage is requested.

The implementation sorts and sweeps tied times using a rank-count tree:
O(n log n) time and O(n) storage, with no pair matrix. The
[direct pair tests](../../tests/survival_concordance.rs) include 2,000
heavily tied generated cases. An optional
[independent check](../../benchmarks/check_concordance.py), using lifelines
0.30.0, compared 4,307 supported strata from another 2,000 generated
cases against direct pairs within 1e-12.

The [scale example](../../examples/concordance_scale.rs) generates 100,000
rows in memory: 4,999,950,000 pooled pairs and 4,950,000 pairs within
1,000 strata. One unoptimized local run took 0.046 seconds of wall time for
the pooled sweep and 0.058 seconds for the stratified sweep; peak process RSS
was 14,532,608 bytes including inputs and both reports. These are single-run
sanity checks, not portable speed or memory guarantees.

With lifelines 0.30.0 installed in an isolated Python environment, replay
the checks without saving the generated rows:

```sh
cargo build --locked --example concordance_probe --example concordance_scale
python benchmarks/check_concordance.py target/debug/examples/concordance_probe
target/debug/examples/concordance_scale
```

On macOS, run the last command under `/usr/bin/time -l` to inspect peak
process RSS; the example itself reports the two sweep times.

Concordance describes the order of fixed predictions on the observed
comparable pairs. It does not correct for censoring bias or capture
uncertainty from training or choosing a checkpoint.

## Two rankings on the same groups

For average precision, `metrics::PairedAveragePrecisionBootstrap` caches both
descending score orders and resamples whole groups with the same
multiplicities. Ties enter together, including signed zeros. It reports
first minus second, exact rational win/tie/loss signs and undefined draws
without positives; the scalar AP function retains its separate zero
convention. The [worked example](../../examples/paired_average_precision.rs)
replays 256 ordered draws. A [matched synthetic study](paired-ap-matched.md)
reports both repeated-draw savings and the higher one-time setup cost.

`groups()` gives the sorted key order for explicit multiplicities; every vector
must sum to the number of groups. `sample(draws, seed)` instead draws that
many group indices per attempt using seeded MT19937. `quantile(p)` interpolates
the sorted valid `f64` differences; `is_degenerate()` also compares at `f64`
precision. Both return `None` when no draw is valid. An exceptionally small
nonzero exact difference may round to zero in those values while still
counting as a win or loss. Neither method refits a model.

`metrics::PairedAucBootstrap::new` accepts binary labels, two finite score
vectors and group IDs. The larger label is positive. Ties earn half credit.
The difference is **first minus second** over all pooled positive-negative
pairs. With `G` groups, `sample(draws, seed)` draws `G` group indices with
replacement per attempt using MT19937 and masked rejection sampling.
`resample` accepts an iterator of multiplicity vectors in the ascending
key order returned by `groups()`. Each sums to `G`. A selected group
contributes all its readings each time it is drawn.

The plan sorts each ranking once. A pass over the cached tie blocks
counts twice the wins in integers and subtracts before converting to
floating point. Storage scales with rows, groups and valid draws. The
[three-group fixture](../../tests/cluster_bootstrap.rs) has an observed
gap of +5/9 but drawing A three times gives −1/2. Its 27 ordered draws
give 23 wins, three ties and one loss. Unequal groups give 12 wins, six
ties and nine undefined draws. Single-class draws count toward attempts
and are never redrawn. Quantiles interpolate sorted valid differences
at `(valid - 1) * p`; `None` signals no valid draws. `is_degenerate()`
distinguishes that case from a constant distribution.

To compare the two metrics on each attempt, check that both plans return
the same `groups()` and pass those sorted keys to `metrics::group_bootstrap_draws`.
The callback receives a borrowed count slice. Call each plan's `difference`
inside the callback and retain the two `Option` results together. The
sampler reuses a single count vector. An all-positive draw can give a
defined AP and an undefined AUC, so discarding missing results separately
can misalign the draws. In the [six-row example](../../tests/group_draws.rs),
seed 42 gives 21 AUC wins in 46 valid draws and 25 AP wins in 48. Both
improve together in 16 of the 50 attempts. These comparisons use the
returned `f64` differences; the separate AP report counts signs exactly.

Treat groups as independent sampling units. The win fraction describes
sensitivity to group composition with **fixed predictions**. It excludes
training and model-selection uncertainty and has no significance-test
or competition-win interpretation.

### What changed within and between groups?

The pooled AUC can improve even when within-group rankings worsen. For
three invented validation folds, compare the new score with the old score:

```rust
use sklearn_rust::{array, metrics::PairedAucBootstrap};

fn main() -> sklearn_rust::Result<()> {
    let labels = array![1,1,0,0, 1,1,0,0, 1,1,0,0];
    let fold = [0,0,0,0, 1,1,1,1, 2,2,2,2];
    let old = array![4.,3.,2.,1., 8.,7.,6.,5., 12.,11.,10.,9.];
    let new = array![4.,3.,2.,1., 4.,2.,3.,1., 4.,2.,3.,1.];
    let plan = PairedAucBootstrap::new(&labels, &new, &old, &fold)?;
    let report = plan.decompose();
    assert_eq!((report.within.pairs, report.within.double_credit_change), (12, -4));
    assert_eq!((report.between.pairs, report.between.double_credit_change), (24, 16));
    assert!((report.total.conditional_change.unwrap() - 1. / 6.).abs() < 2e-15);
    Ok(())
}
```

| Pair partition | Pairs | Conditional AUC change | Contribution to pooled change |
|---|---:|---:|---:|
| Same fold | 12 | −1/6 | −1/18 |
| Different folds | 24 | +1/3 | +2/9 |
| All | 36 | +1/6 | +1/6 |

The direction is always **first minus second**. Double credits count a
strict win as two and a tie, including signed zero, as one. Conditional
changes divide by twice that partition's pair count; contributions divide
by twice the total pair count. An empty partition has `None` for its
conditional change and zero contribution. Single-class groups still
participate in between-group pairs. Pairs, not folds, are weighted equally.
Integer differences are exact; the reported quotients are `f64`, so summed
contributions can differ from the total by rounding. Dividing every score
above by 16 puts them in (0, 1) without changing any comparisons.

`decompose` scans the cached orders with per-group scratch; it does not
prepare a square table. If a bounded table is already useful for repeated
draws, `table.group_pairs()` iterates its ordered cells, including empty
ones, in positive-group then negative-group key order. Each cell exposes
both group IDs, its pair count and its signed double-credit change.
[The independent checker](https://github.com/dmoliveira/scikit-learn-in-rust/blob/main/benchmarks/check_auc_decomposition.py)
enumerates pairs without using the sorted sweep.

This explains fixed predictions on the observed pairs. Cross-fold scores
from separately fitted models may or may not be comparable at inference;
the report does not decide that question or quantify future-fit uncertainty.

### When does a group-pair table pay off?

For repeated draws from relatively few groups, call
[`prepare_draws`](https://dmoliveira.github.io/scikit-learn-in-rust/api/sklearn_rust/metrics/native/struct.PairedAucBootstrap.html#method.prepare_draws)
on the fitted AUC plan. The resulting `AucDrawTable` has the same `groups`,
`difference`, `resample` and `sample` methods. It owns the group counts and
the table, so you can drop the sorted plan if you no longer need it.

Each cell counts twice the credit for positives in one group against
negatives in another, first ranking minus second, including within-group
pairs on the diagonal. A draw multiplies each cell by the two group
multiplicities and sums the result before dividing by twice the resampled
positive-negative pair count. The result matches the scan bit for bit.

Building the table takes O(rows × groups) work. It keeps one signed count
per ordered group pair and takes O(groups²) work per draw. Preparation
rejects more than 128 groups or more than 16 million row-group
combinations per ranking. For single draws and large group counts, use
the original sorted plan. It remains the default.

One synthetic release run on an Apple M5 Pro (Rust 1.100.1) compared both
paths on the same labels, scores and seeded draws. The test checked table
support and warmed each path, then ran six alternating-order rounds with
three timed calls per round.
Preparation includes sorting both rankings and, for the table, counting
the group pairs. Draw time includes sampling and building the report.
Each cell is median **process CPU / elapsed milliseconds**; totals are
timed directly. All 54 paired reports agreed.

| Rows / groups / draws | Scan preparation | Scan draws | Scan total | Table preparation | Table draws | Table total |
|---|---:|---:|---:|---:|---:|---:|
| 1,000 / 32 / 1 | 0.110 / 0.108 | 0.027 / 0.026 | 0.140 / 0.139 | 0.196 / 0.194 | 0.009 / 0.008 | 0.208 / 0.207 |
| 50,000 / 16 / 500 | 4.572 / 7.631 | 80.972 / 220.738 | 85.320 / 234.108 | 7.184 / 22.756 | 0.189 / 0.200 | 7.391 / 22.943 |
| 50,000 / 128 / 500 | 5.021 / 15.889 | 80.674 / 282.987 | 85.594 / 313.618 | 17.181 / 47.240 | 5.892 / 17.790 | 22.998 / 66.554 |
| 50,000 / 512 / 500 | 4.935 / 11.814 | 80.243 / 269.288 | 85.196 / 274.984 | — | — | — |

For 16 groups, the median paired scan-to-table total ratio was 11.831×
CPU (range 11.441–12.404×) and 10.760× elapsed (5.368–24.558×).
For 128 groups it was 3.689× CPU and 3.621× elapsed. Host contention
varied, especially for elapsed time. The 32-group single-draw case took
longer with the table, and 512 groups exceeded the preparation limit.
These timings compare two Rust execution paths on invented inputs.

Repeating with the same release executable gave 11.639× CPU
(10.822–12.193×) and 11.928× elapsed (8.309–21.282×) for 16 groups.
All six CPU pairs and four of six elapsed pairs reached 10× in that
repeat. At 128 groups the paired medians were 3.771× CPU and 4.446×
elapsed. The single draw again favored the scan.

Reproduce on Linux or macOS. The test prints one JSON record per call
with preparation, draws and total in `[process_cpu_ns, elapsed_ns]` order.
Take the median of three calls within each round, then the median across
rounds. For paired speed ratios, divide scan time by table time within
each call before taking these medians.

```sh
RAYON_NUM_THREADS=1 cargo test --locked --release --lib profile_paired_draw_table \
  -- --ignored --nocapture
```

## Two errors on the same items

One item can change both conclusions. In the [ten-reading
example](../../src/metrics/regression_bootstrap/tests.rs), the candidate
reduces MAE by 0.350000 and RMSE by 0.598665. Exclude the one reading
from item 2 and the changes become −0.055556 and −0.249339. Keeping
each item's readings together makes this sensitivity visible.

```rust
use sklearn_rust::{array, metrics::PairedRegressionBootstrap};

fn main() -> sklearn_rust::Result<()> {
    let y = array![-5., -4., -3., -2., -1., 0., 1., 2., 3., 4.];
    let incumbent = array![1., -5., -2., -3., 1., -3., 2., 1., 4., 3.];
    let candidate = array![-7., -2., -5., 0., -2.5, 2., 1., 2., 3., 7.];
    let keys = [2, 17, 17, 17, 42000, 42000, 97, 97, 97, 97];
    let plan = PairedRegressionBootstrap::new(&y, &incumbent, &candidate, &keys)?;
    assert_eq!(plan.groups(), [2, 17, 97, 42000]);
    assert!(plan.observed().mae > 0.);
    assert!(plan.leave_one_out(2)?.rmse < 0.);
    let report = plan.sample(2_000, 42)?;
    assert_eq!((report.items, report.attempted, report.defined), (4, 2_000, 2_000));
    assert_eq!(report.joint[2][2], 1_294);
    Ok(())
}
```

The sampling unit is an item. For `G` items, sample `G` keys independently
and uniformly with replacement. Each occurrence contributes all the
item's rows to **both** models and **both** losses. An explicit draw
`[2, 1, 0, 1]` in ascending key order pools seven readings: two from
item 2, three from item 17 and two from item 42000. Divide by seven in
this draw, then take each square root. Averaging the four item RMSEs
would give a different result. A positive change means lower candidate
loss: **incumbent minus candidate**.

All 256 ordered draws from these four keys are defined. The rows and
columns below follow `report.joint`. The test expands every selected
item into its original rows and checks each paired result.

| Candidate MAE | RMSE worse | RMSE tied | RMSE better |
|---|---:|---:|---:|
| Worse | 33 | 0 | 28 |
| Tied | 4 | 0 | 0 |
| Better | 29 | 0 | 162 |

MAE improved in 191 draws, RMSE in 190, and both in 162. The central
95% empirical ranges across these 256 draws are [−0.615385, 1.857143]
for MAE and [−0.732051, 2.301163] for RMSE. `quantile(p)` uses the
inverse empirical CDF separately for each loss: select the value at
one-based rank `max(1, ceil(p × defined))`. At a jump we compare `p`
directly with `rank / defined` in `f64`. The two endpoints in a
returned pair may come from different draws. Use `draws()` to keep
the original pairing. `sample` uses the same MT19937 group sampler
as AUC. The 2,000 seeded draws above give 1,294 joint improvements.

With one item, all draws repeat the observed changes. Omitting the
only item or an unknown key is an error. Nonfinite data, incomplete
keys, invalid multiplicities, zero draws and unrepresentable changes
fail the operation. No draw is discarded. With only four observed
items these figures describe sensitivity to item composition for
two fixed prediction vectors. They cannot establish a population
win rate or capture uncertainty from fitting or choosing a model.

The [implementation](../../src/metrics/regression_bootstrap.rs)
converts finite inputs to a common binary unit and pools row counts,
absolute-error differences and two squared-error sums per key.
`num-bigint` totals preserve small residuals alongside large offsets
and make row permutations reproducible. For squared-error totals
`A` and `B` and `n` sampled rows, the RMSE reduction is
`((A − B) / n) / (sqrt(A / n) + sqrt(B / n))`, or zero for equal
totals. The final divisions and roots
round in `f64`. Sign counts use these returned changes. A change
below the representable range can round to zero.

For `N` readings, `G` items and `B` draws, construction takes two
passes and `O(N log(G + 1))` work. The plan retains `O(G)` totals.
Integer widths depend on the range of input exponents and the number
of readings. Sampling takes `O(BG)` work, one `G`-entry count buffer
and `B` pairs of changes. A quantile query uses a temporary copy of
the pairs so the original draw order survives.

### How does the MSE margin change?

`difference_mse` uses \((A-B)/n\), with the sampled row count \(n\).
For two items with three and one rows, suppose the first improves by 1
per row and the second worsens by 3. Taking both items once gives
\((3-3)/4=0\). Taking only the larger item improves MSE by 1; taking
only the smaller item worsens it by 3. Positive still means lower
candidate loss, measured in squared target units.

```rust
use sklearn_rust::{array, metrics::PairedRegressionBootstrap};

fn main() -> sklearn_rust::Result<()> {
    let y = array![0., 0., 0., 0.];
    let incumbent = array![1., 1., 1., 1.];
    let candidate = array![0., 0., 0., 2.];
    let plan = PairedRegressionBootstrap::new(&y, &incumbent, &candidate, &[7, 7, 7, 10])?;
    assert_eq!(plan.observed_mse()?, 0.);
    assert_eq!(plan.leave_one_out_mse(7)?, -3.);
    assert_eq!(plan.resample_mse([[2, 0], [1, 1], [0, 2]])?, [1., 0., -3.]);
    Ok(())
}
```

The changes from `resample_mse` line up with `resample` on the same
explicit draws. `sample_mse` and `sample` use the same draws for a given
seed. MSE methods round the exact difference after pooling and can fail
if that difference is out of range even when MAE and RMSE are available.

### What if a draw has a narrower target range?

Use `PairedRegressionBootstrap::new_with_r2` to retain the target moments
needed for the paired R² gain. Taking the incumbent's squared error minus
the candidate's, divide by the centered target sum of squares **of the same
draw**. Unlike MSE, the denominator can change when the sampled target
range changes with no corresponding change in forecast errors.

For targets `[0, 2, 10, 102]`, item keys `[9, 9, 11, 13]`, an incumbent
always one unit high and a perfect candidate, every draw has MSE gain 1.
The R² gain is `4/7259` on the original sample, `4/83` for multiplicities
`[1, 2, 0]`, and `1` for `[3, 0, 0]`. With `[0, 3, 0]` the targets are
constant and the R² gain is undefined. `sample_r2` and `resample_r2` keep
that position as `None`. Quantiles use the same inverse empirical CDF
as MAE/RMSE, with only defined draws in the denominator.

The opt-in plan pools exact target moments and subtracts the squared mean
before converting the ratio to `f64`. Thus a common offset cancels even
when the uncentered sums of squares are large. The [native tests](../../tests/paired_r2.rs)
compare aligned draws with explicit row expansion.
All of these comparisons describe fixed forecasts and exclude variability
from fitting or model selection.

### How can six minutes give eight readings?

Suppose two evaluation windows each contain three observed minutes.
Minute 10 has two simultaneous readings. Every other minute has one.
To keep neighboring minutes together, draw blocks of length two within
each window. Give each window two starts: take the full first block and
only one minute from the second.

| Window | Minute keys in order | Start positions | Minutes drawn |
|---|---|---|---|
| First | 10, 11, 12 | 2, 0 | 12, 10, 10 |
| Second | 20, 21, 22 | 3, 4 | 20, 21, 21 |

The starts are zero-based positions across both windows. Position 2
wraps to position 0 within the first window. Sampling minute 10 twice
brings in four readings, so six minute slots contribute eight rows.
The incumbent's absolute errors sum to 27 and its squared errors to 123.
The candidate is exact.

```rust
use sklearn_rust::{
    array, metrics::PairedRegressionBootstrap, model_selection::StratifiedCircularBlocks,
};

fn main() -> sklearn_rust::Result<()> {
    let keys = [21, 10, 22, 11, 20, 12, 10];
    let first = array![6., 1., 7., 3., 5., 4., 2.];
    let zero = array![0., 0., 0., 0., 0., 0., 0.];
    let plan = PairedRegressionBootstrap::new(&zero, &first, &zero, &keys)?;
    assert_eq!(plan.groups(), [10, 11, 12, 20, 21, 22]);
    let blocks = StratifiedCircularBlocks::new(&[3, 3], 2)?;
    let mut counts = Vec::new();
    blocks.counts_into(&[2, 0, 3, 4], &mut counts)?;
    assert_eq!(counts, [2, 0, 1, 1, 2, 0]);
    let gain = plan.difference(&counts)?;
    assert_eq!(gain.mae, 27. / 8.);
    assert!((gain.rmse - (123_f64 / 8.).sqrt()).abs() < 1e-14);
    let report = plan.resample([counts, blocks.counts(&[0, 2, 3, 5])?])?;
    assert_eq!(report.draws(), &[gain, plan.observed()]);
    Ok(())
}
```

Choose one key per observed `(window, minute)` pair. Check that ascending
`plan.groups()` matches the intended chronology, even when rows arrive
out of order. Recode the keys first if necessary. The design treats
successive positions as neighbors regardless of gaps in the key values.

For a bootstrap, sample starts independently and uniformly with replacement
from each window. Record the starts to replay the same draws in another
language. `counts_into` can reuse a single vector across calls to
`difference`. Each draw takes linear time in the number of groups.

Choose the block length based on the dependence you expect in the errors.
Circular sampling treats the end and beginning of each window as adjacent.
Check whether that assumption and approximate stationarity within a
window are reasonable. A full-window block always selects every minute
once, so it contributes no variation to these pooled losses.

### Measure unequal items

The [example](../../examples/regression_bootstrap.rs) gives half of
the items one reading each and divides the remaining rows equally
among the other half. Each call constructs the plan and makes 2,000
paired draws with seed 42. The [driver](../../benchmarks/regression_bootstrap.py)
starts six fresh one-thread processes per size, reversing order on
alternate rounds. Each process times three calls without a warm-up.
Elapsed time is the median of those round medians, with their range.
CPU and peak RSS are medians over whole processes, including input
creation, all three calls and exit.

These 24 release processes ran on an Apple M5 Pro with rustc 1.100.1.
At 16,384 readings, raising the item count from 16 to 1,024 increased
median elapsed time from 4.7 to 93 ms and peak RSS by 0.53 MiB.
The final row holds the item count at 128 and quadruples the readings.
Peak RSS includes the input arrays. The timings measure the cost of
this diagnostic on one busy host.

| Readings | Items | Readings per item | Both better / 2,000 | Elapsed ms [range] | CPU ms per process | Peak RSS MiB |
|---:|---:|---:|---:|---:|---:|---:|
| 16,384 | 16 | 1 or 2,047 | 890 | 4.744 [4.327, 5.000] | 20.610 | 6.547 |
| 16,384 | 128 | 1 or 255 | 901 | 15.270 [14.439, 16.516] | 51.579 | 6.602 |
| 16,384 | 1,024 | 1 or 31 | 968 | 92.953 [92.708, 96.203] | 279.090 | 7.078 |
| 65,536 | 128 | 1 or 1,023 | 872 | 26.488 [26.021, 27.451] | 84.116 | 8.117 |

For an independent check, sum `abs(a) − abs(b)` and `a² − b²` by
item using the example's residuals scaled by 16: `a = (37i mod 101) − 50`
and `b = (59i mod 101) − 50` for zero-based row `i`. Generate item
indices with NumPy `RandomState(42).randint(G, size=(2000, G))` for
each size. Both sums are positive on precisely the joint improvements
above because the two models share the row count in each draw and
the square root is increasing.

```sh
cargo test --locked --release --lib metrics::regression_bootstrap
cargo test --locked --release --test cluster_bootstrap
cargo build --locked --release --example regression_bootstrap
python3 -SB benchmarks/regression_bootstrap.py "$OUT" --binary target/release/examples/regression_bootstrap
python3 -SB benchmarks/regression_bootstrap.py docs/research/regression-bootstrap.jsonl
```

Use macOS or Linux, set `OUT` to a fresh private file and adjust the
executable path for a custom Cargo target directory. The last command
checks the [published recording](regression-bootstrap.jsonl) offline.

## One sign per item

After comparing several candidates, how often does **any** of them
reach the largest observed gain if each item's results can reverse
together? In this [eight-item example](../../tests/sign_flip.rs),
candidate A reaches its observed mean in 9 of 256 assignments.
Allowing A, B or C to reach the same threshold raises the count to 27.
Replacing B and C with copies of A leaves the count at 9.

Use one row per independent item and one column per fixed candidate.
Each cell gives the reduction in the **same loss, in the same units**,
relative to a common incumbent. Positive is better. If an item has
several readings, decide how to combine them into one change per
candidate before running this comparison. Each item gets one vote.

```rust
use sklearn_rust::metrics::SignFlipReport;

fn main() -> sklearn_rust::Result<()> {
    let changes = [
        [1., -1., 1.], [1., -1., 1.],
        [1., 1., -1.], [1., 1., -1.], [1., 1., -1.],
        [1., 1., 1.], [1., 1., 1.], [-1., 1., 1.],
    ];
    let report = SignFlipReport::from_rows(&changes)?;
    assert_eq!((report.global, report.assignments), (27, 256));
    assert_eq!(report.individual, [9, 37, 93]);
    assert_eq!(report.maximum, [27, 99, 193]);
    Ok(())
}
```

| Candidate | Observed mean | Own column ≥ mean | Any column ≥ mean |
|---|---:|---:|---:|
| A | +0.75 | 9 | 27 |
| B | +0.50 | 37 | 99 |
| C | +0.25 | 93 | 193 |

For each assignment, multiply a whole row by +1 or −1. This keeps
the candidates paired within each item. Count ties and include the
original assignment. `global` counts assignments whose maximum meets
or exceeds the largest original mean, even when all means are negative.
Divide a count by `assignments` for its one-sided reference fraction.
To check the first row by hand, at most one entry can be negative to
reach +0.75. There are nine such sign patterns per column, and these
three sets are disjoint.

**Assumptions.** Under the joint null, item vectors must be independent,
and the distribution of each vector must be invariant under reversing
all its signs. Zero mean alone is insufficient. Related folds, overlapping
training data, asymmetric changes and unrecorded tuning can invalidate
the interpretation. The diagnostic conditions on the supplied predictions.
It gives no guarantee on a new sample and does not establish strong
family-wise error control under arbitrary partial nulls.

`SignFlipReport::exact(&matrix)` also accepts a Rust `Matrix`.
Both entry points require 1–16 rows and at least one column. Ragged
rows, nonfinite inputs or a column whose absolute values sum beyond
`f64::MAX` fail before enumeration. That sum is attainable by choosing
the signs to align that column. The [implementation](../../src/metrics/sign_flip.rs)
uses exact binary sums to compare thresholds. Only the displayed means
round to `f64`. A Gray code changes one item's sign per step, so `G`
items and `K` candidates take `O(K × 2^G)` arithmetic operations
and `O(GK)` storage. The largest run has 65,536 assignments.

```sh
cargo test --locked --release --test sign_flip
```

## Rank a reference sample against an unlabeled mixture

`semi_supervised::SourceRanking::cross_fit` uses `Source::Reference` and
`Source::Pool` to learn observed membership. Pass explicit splits or make
them with `group_k_fold`. Fit all preprocessing inside the classifier
factory. Each fit excludes every evaluation group from both sources,
then optionally samples at most `pool_cap` pool rows without replacement.
Repeated fits reuse the splits and advance a seeded MT19937 stream.
The default probability columns are pool then reference. Reversing
`columns` reverses the training codes and the selected column together.

`scores` averages held-out reference votes in input order. Rows without
votes have `None`, and training with only one source is an error. Compare
`available_pool`, `sampled_pool`, `reference` and `excluded_siblings` across
fits: changing source fractions can move the scale. Fit a separate model
for new rows. The [nearest-neighbor example](../../tests/source_ranking.rs)
has source AUC 1 on training rows and on rows with a training sibling,
but 0 on disjoint groups. Every nearest other item in this example has
the opposite origin.

Interpreting the score as a ranking of latent positives needs additional
sampling assumptions. For example, [Elkan and Noto](https://cseweb.ucsd.edu/~elkan/posonly.pdf)
study positives labeled uniformly at random. A selected reference sample
can instead identify a collection site or acquisition process. No hidden
class probability is calibrated here.

## Fixed queries when local labels go missing

For one complete held-out site, create `model_selection::support::SupportPlan`
from the outer split and stable item IDs. `SupportPool::Items` reserves
specific local items. `PerClass` samples without replacement from sorted
local IDs for every class in the data. If a requested class is absent
locally, a positive budget reports the split and missing class. To allow
uneven budgets, supply the item IDs. Choose a seed per site. Fit the global model on
`train` only. Use `mask(&[0])` to reveal just class 0 from the reserved
pool for local adaptation. Hidden readings go to `withheld` and never
enter `query`. Each partition reports both rows and distinct items by class.

The [three-site example](../../tests/support_query.rs) checks all four
availability masks per site. Each query contains six readings from four
items, three readings per class. The 12 measurements share queries within
each site. For a pair of masks, pass one pair of scores per site to
`paired_sites`. It reports the equally weighted mean of first minus
second, eligible site count and IDs lacking either score. Supply `None`
for undefined AUC on a single-class query.

## Reproduce the checks

```sh
cargo test --locked --test grouped_ridge --test survival --test cluster_bootstrap \
  --test source_ranking --test support_query
cargo build --locked --release --example grouped_costs
python3 -B benchmarks/grouped_costs.py target/release/examples/grouped_costs "$OUT/grouped.jsonl"
```

Use a new output path in an existing directory on Linux or macOS.
The [driver](../../benchmarks/grouped_costs.py) launches six fresh
single-thread processes per mode, reversing mode order on alternate rounds.
Each [process](../../examples/grouped_costs.rs) times three calls on fixed
synthetic inputs. Wall time is the median of the six within-process
medians. Process CPU includes setup, all three calls and exit. Peak RSS
is the median of the six process high-water marks. The driver checks the
returned values across rounds and the paired workload checksums.

## Measured resource use

The [60 process records](grouped-costs.jsonl) come from a release build
with rustc 1.100.1 on an Apple M5 Pro. The host was busy: for example,
the six median times for the largest multi-bench fit span 37–216 ms.
Use these results to size the experiments. The timings do not establish a
portable speedup. Each process made its first call without a warm-up.

| Work per call | Elapsed ms, median [range] | CPU ms per process | Peak RSS MiB |
|---|---:|---:|---:|
| Ridge, 4,096 rows / 1,024 benches | 1.754 [1.196, 6.809] | 12.599 | 7.930 |
| Ridge, 16,384 / 4,096 | 10.657 [5.559, 14.622] | 27.903 | 13.086 |
| Ridge, 65,536 / 16,384 | 55.303 [36.659, 215.637] | 89.968 | 32.555 |
| Ridge, 65,536 / 1 | 40.279 [25.963, 92.959] | 71.447 | 28.672 |
| Risk rows, lazy | 1.008 [0.535, 3.055] | 14.329 | 18.742 |
| Risk rows, copy all features | 24.536 [9.277, 31.007] | 64.868 | 123.891 |
| AUC, 16 levels, cached | 106.975 [74.855, 245.775] | 127.614 | 6.602 |
| AUC, 16 levels, weighted | 655.264 [433.922, 1,747.111] | 871.497 | 6.477 |
| AUC, continuous, cached | 121.007 [88.783, 421.579] | 184.766 | 6.773 |
| AUC, continuous, weighted | 1,060.608 [991.491, 2,264.915] | 1,339.377 | 6.469 |

* Ridge uses eight features and unit penalty and variances. A single
  65,536-square covariance matrix would take 32 GiB in double precision.
  The one-bench fit peaked below 30 MiB in every round.
* Both risk-set paths expand 24,576 subjects through eight complete
  intervals and sum the first feature (4,521,144). The copy path gathers
  all 64 columns, adding 96 MiB of feature values alone. This checks the
  cost of accessing one feature before fitting a model.
* Each AUC call uses 4,096 rows from 256 groups and 2,000 paired draws.
  Both paths generate the same multiplicities with `StdRng` seeded at 42.
  One builds the plan and passes them to `resample`; the other calls
  weighted AUC twice per draw. Both include sorting the differences.
  Median differences agree within `1e-12`: 0.0122331380844 with ties and
  0.0129227638245 with continuous scores. Caching took slightly more
  peak memory in both cases.
