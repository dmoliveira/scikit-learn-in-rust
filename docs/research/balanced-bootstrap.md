# Balanced accuracy under whole-group resampling

[Issue #797](https://github.com/dmoliveira/scikit-learn-in-rust/issues/797)
· [Runnable native example](../../examples/balanced_bootstrap.rs)
· [Related grouped metrics](grouped-statistics.md)

`PairedBalancedAccuracyBootstrap` compares two **fixed** prediction vectors
using the same draws of whole groups. The reported difference is first minus
second. Each sampled group contributes all of its rows, repeated according to
its multiplicity; unequal group sizes are not averaged as if they were equal.
The original true classes and group IDs are kept in ascending order. Group and
class IDs may be sparse or coincide; predictions outside the true class set
are counted as incorrect. At least one row is required; one group or one true
class is allowed.

For each class, count the difference between the two numbers of correct rows
and divide by that class's sampled support. Average those changes over the
**original** class set. If any class is absent, the draw is undefined: it is
counted, not replaced. The existing scalar `balanced_accuracy_score` remains
unchanged and averages only over classes present in its input. These two
answers represent different questions.

The [19-row fixture](../../tests/balanced_bootstrap.rs) has four groups and
three classes. Taking B minus A, its ordinary accuracy change is −4/19, but
its balanced-accuracy change is +1/9. Enumerating every ordered draw of four
groups gives **194 wins, 6 ties, 38 losses and 18 undefined** draws. The
integration test also expands rows independently and checks every draw.

```sh
cargo run --locked --example balanced_bootstrap
```

The plan stores only observed group/class pairs and uses checked support
arithmetic. Ties and win/loss signs come from an exact rational sum with an
arbitrary-precision least common denominator, not subtraction of rounded
scores. The returned values and quantiles are `f64`; an extremely small
nonzero difference can round to zero even while its exact sign counts as a
win or loss. Exact integer work can grow with the number and support of
classes. Quantiles use only valid draws; if none are valid, they return
`None`. Empty or malformed multiplicities fail rather than silently changing
the draw budget.

This is sensitivity to sampling groups **conditional on fixed predictions**.
It does not include fitting, tuning or group-selection uncertainty, and the
fraction of draws favoring either prediction is not a significance test.

## What if recall ties but precision differs?

`PairedMacroF1Bootstrap` compares macro F1 on the same whole-group draws.
For each original class and each prediction, it pools the true positives,
actual labels, and predicted labels across all selected rows before computing
`2 × true positives / (actual + predicted)`. A class with true observations
but no predictions contributes zero. A draw lacking any original true class
remains undefined. This plan rejects predictions outside the original true
class set; single-sample `ClassificationStats::macro_f1` continues to use the
union of observed and predicted labels.

In the [eight-row example](../../tests/macro_f1_draws.rs), A and B have
identical balanced accuracy on all 160 valid draws. Macro F1 on the original
rows is `41/70` for A and `11/18` for B. Taking B minus A on all 256 ordered
draws gives 122 wins, 24 losses, 14 ties and 96 undefined draws.
`draws()` preserves the order and marks undefined draws with `None`.
Use the same sorted keys and seed, or call `group_bootstrap_draws` to
evaluate several plans with the same explicit multiplicities.
