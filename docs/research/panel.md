# What was knowable when the prediction was made?

Run `cargo run --locked --example panel_forecast` and
`cargo test --locked --test panel_validation`. The
[example](../../examples/panel_forecast.rs) makes six observations at
each of twelve times. Most groups reverse their labels at time 6. A rare
class belongs to one group. A one-neighbor model sees the group and time.

| Fit | Training rows | Scored rows | Excluded | Accuracy |
|---|---:|---:|---:|---:|
| Random stratified three-fold, seed 42 | 48 per fold | 24 | — | 87.5% |
| Returning entities | 30 | 24 | 18 | 25.0% |
| Unseen entities | 10 | 24 | 38 | 50.0% |

All scores use exactly the same future queries. Random folds allow nearby
**future** answers into training. In both temporal runs the test interval
is `[6, 12)`, groups 0, 1, 2 and 5. Training ends before 6 and even a
label arriving at 6 is too late. The unseen fit additionally drops those
four groups' entire histories. Its higher score here is accidental: retaining
stale neighbors hurts after this particular reversal. No training set
without group 5 can learn that rare class from examples.

[`model_selection::panel`](../../src/model_selection/panel.rs) preserves
input positions in `Split`, annotates excluded IDs with a reason, and keeps
the origin, fold, prediction time and original ID for every `out_of_fold`
value. Only features already available at that row's time belong in the
predictor. Labels with unknown availability stay out of training. Overlapping
windows produce multiple records, one per origin. Score those separately
or choose one origin per row before reporting a row average.

Choose the cohort in advance. A separate diagnostic, `group_balance`,
enumerates proper nonempty group subsets for **2–16** development groups.
It minimizes the absolute count deviations from a requested reciprocal
share, with seeded tie-breaking. Asking for half of each class gave test /
total **5/15, 5/10, 0/5**. Exact stratification is infeasible: all five
rare cases travel together. The tests also use two rare rows in one
group, so even integer-valued targets can be impossible. The diagnostic
lists deviations in the best assignment. It never consults future labels
to change the temporal cohort.

## Compare row windows

`time_series_split` and `walk_forward` reject equal timestamps; their
gaps are in **rows**. In the Python reference environment:

```python
from sklearn.model_selection import TimeSeriesSplit
for train, test in TimeSeriesSplit(n_splits=4, max_train_size=5,
                                   gap=1, test_size=2).split(range(12)):
    print(train, test)
```

The first train set has three rows, followed by three five-row fits.
`walk_forward(times, 5, 1, 2, 2)` returns just those last three complete
windows. A maximum training width and a required training width ask
different questions. Now add one row. Which tests change?

| Rows | First test rows in `TimeSeriesSplit` | First test rows in `walk_forward` |
|---|---|---|
| 12 | 4, 6, 8, 10 | 6, 8, 10 |
| 13 | 5, 7, 9, 11 | 6, 8, 10 |

The bounded Python splitter works back from the end. The Rust iterator
starts at zero and drops a partial tail. With 13 rows **no** complete
fold matches, even though three Python fits use five training rows.
`cargo xtask reference selection_reference` checks the
[actual train and test indices](../../benchmarks/tests/selection_reference.rs)
in both cases as well as three exactly aligned schedules.

For a separate one-vs-rest diagnostic,
`ClassificationStats::specificity(positive)` divides true negatives by
all actual negatives. It returns zero for no negatives and an error on
an empty stream.
