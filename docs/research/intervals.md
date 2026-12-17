# Who gets a 90% interval?

**The interval covered 89.57% overall but only 49.63% of the noisier
group.** A good average can hide a poor prediction for a particular
group. And when the outcome distribution changed, the same interval
covered just 14.94% of the later observations.

[40 paired simulations and stream periods](intervals-bb8fd29b.json) ·
[Experiment](../../benchmarks/studies/intervals.py) ·
[Rust Ridge and pinball replay](../../benchmarks/studies/check_intervals.py)

## Pick a radius before seeing the answer

Fit a regression model, then set it aside. On 199 separate calibration
rows, sort its absolute errors. For a 90% split-conformal interval,
choose error number `ceil(.9 × (199 + 1)) = 180`, counting from one.
Use that radius on either side of the next prediction. Include ties at
the edges. With exchangeable calibration and test errors and no ties,
the next error's rank is uniform among 200 positions. Exactly 180
positions are covered. This is a **marginal** statement across draws.

What if the calibration sample has only eight rows? The rank would be
nine. No finite calibration error can supply that bound. With 19 rows,
choose the 18th, the second largest. This is also the rank used in the
[recorded forecast exercise](../streams/README.md#how-wide-should-a-forecast-be).
Updating that short window as labels arrive changes the assumptions.

To compare wide intervals with narrow ones, charge the full width
plus 20 times the distance outside. A radius of 2 around a forecast of
10 costs 4 when the answer is 12 and **24** when it is 13. Lower is
better. Always check the cost alongside coverage.

## Decision rule and matched controls

Keep the [original rule](https://github.com/dmoliveira/scikit-learn-in-rust/blob/22ab0a9a36e62dfc1d6669f24277f606c6ea25d9/docs/research/pilots.md)
and [40 published splits](intervals-4323571.json). Check both endpoints
of every exchangeable test interval against MAPIE 1.6.0 with absolute
tolerance `1e−10`. Require mean coverage between 88% and 92% across
the 40 simulations before interpreting the drift experiment. This gate
applies only to the marginal coverage of split conformal on exchangeable
data. Show subgroup results either way.

Reuse seeds 42–81, matrices, targets, train/calibration/test boundaries,
high-noise indicator, Ridge fit, shift, rounding conventions and original
methods. Compare the first and last 200 test rows of each simulation.
Score the same observations by coverage, full width and interval score.
Average each metric within simulation and then equally across seeds.

Three additional controls use the same 18th of 19 rounded absolute errors
as the rolling rule. They change one choice at a time:

* **Freeze the most recent 19 calibration errors.** Use them for all 400
  predictions. This starts at the same radius as rolling. Keep the
  historical first-19 baseline too.
* **Wait six issues for an answer** instead of one. All calibration labels
  are initially available. Answer `j` may enter the window at issue `j+6`,
  before that prediction. Keep the predictions, errors and order fixed.
* **Permute the last 200 issues together with their labels and groups.**
  Use PCG64 child `(1,)` of each seed for one permutation shared across
  the two arms. Keep one-issue feedback. Fixed-width metrics over those
  200 rows must stay the same. The change for rolling measures sensitivity
  to ordering within that period, not the effect of removing the shift.

Use 2,000 paired whole-simulation bootstrap draws (PCG64 seed 42, child
`(2,)`) to describe uncertainty in the change in late coverage, width and
score. Compare rolling with split on both arms, and each new control
with rolling after the shift. Use linearly interpolated 2.5th and 97.5th
percentiles. Keep the observational stream replay separate.

## Exchangeable overall, uneven by group

For each seed draw 1,099 independent rows of four standard-normal
features. Set `y = x₀ − 2x₁ + noise`. The independent standard-normal
noise draw is multiplied by 2.5 when `x₀ > .84` and .5 otherwise.
Use the first 500 rows to fit Ridge with intercept and penalty 1, the
next 199 to choose a radius, and the remaining 400 for testing. The
group follows from an input feature known before prediction.

| Test rows | Coverage | Width | Score |
|---|---:|---:|---:|
| Split, all | .89569 | 3.47044 | 6.47300 |
| Split, lower noise | .99670 | 3.47044 | 3.48219 |
| Split, higher noise | .49629 | 3.47044 | 18.35086 |
| Rolling, all | .90038 | 4.36121 | 7.00297 |
| Rolling, higher noise | .56929 | 4.33654 | 17.21981 |

**The control passed.** Split covered 14,331 of 16,000 test rows.
All 32,000 bounds agreed exactly with MAPIE in the Python study. An
independent native Ridge fit differed from MAPIE by at most `1.07e−14`
in the centers and `1.87e−14` in the endpoints. Continue interval
experiments, keeping the subgroup breakdown.

The high-noise group supplied 3,244 rows. Counting its 1,617 covered
rows directly gives 49.85%. The table's 49.63% weights each simulation
equally, even when the number of high-noise rows differs. Each split
interval has one radius for **both** groups. Moving to a recent window
does little to address that mismatch.

## What if outcomes shift while the forecasts stay fixed?

Keep every input, noise draw, calibration label and prediction. Beginning
at test row 201, add a serially correlated offset to the answer:
`dₜ = 3 + .85(dₜ₋₁ − 3) + εₜ`, starting from zero, with independent
Gaussian innovations of standard deviation .45. This changes both the
mean and the dependence structure. The calibration and first 200 test
rows remain identical to the exchangeable arm.

| Period and radius | Coverage | Width | Score |
|---|---:|---:|---:|
| Before shift, split | .89800 | 3.47044 | 6.45586 |
| After shift, split | .14938 | 3.47044 | 32.10612 |
| After, fixed first 19 | .19337 | 3.57733 | 32.46633 |
| After, fixed last 19 | .27263 | 4.14082 | 29.47400 |
| After, rolling 19 | .86875 | 9.15424 | 11.95152 |
| ↳ Lower noise | .91309 | 9.16195 | 10.03506 |
| ↳ Higher noise | .69372 | 9.11770 | 19.55317 |
| After, six-issue delay | .83613 | 9.00134 | 12.72384 |
| After, shuffled late rows | .88325 | 9.54982 | 12.19664 |

Rolling responds to the shift by more than doubling the width.
The extra width costs less than the misses it prevents. Delaying labels
by another five issues reduces coverage by **3.26 percentage points**.
Shuffling the late rows raises coverage yet makes the score worse:
the intervals widen. The fixed-radius rules have exactly the same late
errors and memberships in either order. This isolates an order effect
on this path; it does not establish which rate of drift to expect.

| Last 200 rows, first minus second | Change in interval score | Paired 95% range |
|---|---:|---:|
| No shift: rolling − split | +.5297 | +.4221 to +.6318 |
| Shift: rolling − split | −20.1546 | −21.6567 to −18.7300 |
| Shift: fixed last 19 − rolling | +17.5225 | +14.0205 to +21.1896 |
| Shift: delayed − rolling | +.7723 | +.6414 to +.9158 |
| Shift: shuffled − rolling | +.2451 | +.1590 to +.3365 |

The ranges describe variation across the simulated draws under this
generator. The archive also reports paired width and coverage ranges.
The 19-answer rules round calibration and feedback errors half up to
millionths before ranking. Simulated test scores use full precision.
The split rule uses full precision throughout.

## What happened on the recorded streams?

Use only the original [600-minute pilot](../streams/intervals.json).
The labels arrive at different times. Reconstruct each window from
[the timeline](../streams/timeline.json), including an answer processed
at the same millisecond as the issue. This happened on **504 of 516**
questions. Keep forecasts that have been issued but not yet answered
out of the error history.

| Online center, rolling 19 | Issue minutes | Questions | Coverage | Width | Score |
|---|---|---:|---:|---:|---:|
| Weather (°C) | 300–449 | 19 | .8421 | .9243 | 1.4400 |
| Weather (°C) | 450–599 | 19 | .8947 | .7648 | .9261 |
| Traffic (vehicles/h) | 300–449 | 97 | .8866 | 145.6639 | 228.5263 |
| Traffic (vehicles/h) | 450–599 | 91 | .8901 | 301.8047 | 428.0288 |
| Bikes | 300–449 | 150 | .8600 | 1.8587 | 2.8799 |
| Bikes | 450–599 | 140 | .8857 | 4.3300 | 6.5430 |

Traffic coverage barely moved while the width more than doubled. The
periods are descriptive slices of one recording. The exchangeable
argument does not apply to them.

**Which side owns an edge?** Here even the test error is rounded before
scoring. At weather issue minute 543, persistence predicted 16.7°C,
the answer was 16.4°C and the rolling radius was .3°C. Binary floating
point gives an absolute difference of `0.3000000000000007`. Rounding
to millionths puts it exactly on the covered boundary. Across fixed and
rolling rules for both centers, 147 of 2,064 comparisons were ties.
Dropping just the scoring round would change this one coverage decision.

## Reproduce

Run the published check first. The final two commands are optional:
generate the 40 simulations again, then check your report.

```sh
cargo xtask intervals
cargo xtask intervals --output target/interval-repeat.json
cargo xtask intervals --check target/interval-repeat.json
```

Choose a new output path. Cargo uses `uv` to prepare the pinned Python
3.12 reference packages and installs MAPIE 1.6.0 separately for this
study. Checks build and verify the local Rust extension. The first run
needs package access; the stream recordings are already in the repository.
Compare the pooled counts with the mean across simulations, then look for
the one weather forecast where the rounding rule matters.

Each seed's PCG64 stream draws the
features, noise and shift innovations in order. All 40 input hashes and
the original method summaries matched the historical run. The checker
fits MAPIE internally, rebuilds each split independently with Rust Ridge
and a full sort, then uses a queue for delayed feedback. It computes
the score as [20 times the sum of two pinball losses](../streams/README.md#which-end-missed)
with the native metric. It checks 4,320 simulation summaries, 30
bootstrap endpoints, both sets of historical centers and all 2,064
stream radii. Hashes check exact input, MAPIE and rounded radius bytes;
differences in numerical libraries can affect them. Numeric comparisons
use absolute tolerance `1e−10`.
