# Does a duplicate make the original unimportant?

On the official Adult holdout, shuffling age increased log loss by
**0.03166 nats**. Shuffling an exact copy instead cost **0.00530**.
Shuffling both together cost **0.05542**, more than their sum. When only
one column moves, the other still carries the original value. Tree split
order and feature subsampling can favor one of two interchangeable inputs.
Neither single-column result measures the value of the underlying information.
Permutation loss is model reliance under a perturbation, not causation.

| Perturbation | Official test Δ | 5-fold mean Δ [95%] | 12 synthetic datasets, mean Δ [95%] |
|---|---:|---:|---:|
| Signal | .03166 | .03290 [.02781, .03601] | .20100 [.17733, .22420] |
| Copy | .00530 | .00674 [.00493, .00982] | .04906 [.03857, .06163] |
| Both, same row permutation | .05542 | .05765 [.05606, .05922] | .48013 [.46354, .49661] |
| Independent noise | −.00002 | −.00001 [−.00004, .00001] | .00003 [−.00060, .00057] |

Use [the raw deltas](permutation-804cb09.json) and
[the runner](../../benchmarks/permutation_groups.py) at `804cb09`.
The same seven permutations per fit are used for all comparisons. Average
within fit first, then resample whole fold means or whole synthetic datasets
2,000 times, seed 42. Fold training sets overlap; their percentile ranges
describe sensitivity, not independent population replicates. Noise had a
positive mean in 2/5 folds and 7/12 synthetic runs. Synthetic positives
are Bernoulli with logit `2*x0 − x1`, training/test sizes 3,000/1,000,
seeds 100–111. Both population effects and sampling noise matter.

The [UCI Adult](https://doi.org/10.24432/C5XW20) dataset by Becker and
Kohavi is CC BY 4.0. Follow the [benchmark encoding](../../BENCHMARKS.md#adult-income-what-happens-to-missing-and-unseen-categories)
with training-only statistics per fold. Append a copy of age and standard
normal noise. This yields 110 columns on the official split. Native
histogram boosting uses 40 rounds, 15 leaves, 64 bins, L2=1, no early
stopping, and a 60% feature fraction so both copies can be used. The
32,561/16,281 fit took 0.95 s, baseline plus 28 perturbations 0.25 s,
on one Apple M5 Pro thread. Base test log loss was .30265. Training
and scoring the five development folds took 3.80 and 0.59 s respectively.

After the [binding setup](performance.md#reproduce):

```sh
cargo xtask reference histogram_reference
cargo xtask dataset fetch adult
python benchmarks/permutation_groups.py
```
