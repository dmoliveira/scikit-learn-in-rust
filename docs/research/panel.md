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

**Which answers leaked?** Of the 24 neighbors selected by the random
fits, **22** had labels unavailable at the common cutoff. Even if we
allowed a new fit before *each query*, **18** still arrived too late.
Neither temporal fit used a late answer. The example maps each neighbor
back through its training indices and checks its label against `predict`.
These counts describe a constructed reversal, not a general estimate of
the bias of random splitting.

### Check the selected rows independently

Run with [the pinned Python packages](../../benchmarks/requirements.txt).
The second feature is time; scaling group IDs by 100 makes any visit
to the same group closer than a visit to a different group. This is a
deliberate geometry for this exercise.

```python
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier

ids = np.arange(72)
time, group = divmod(ids, 6)
arrival = time + 1
X = np.c_[100 * group, time]
y = np.where(group == 5, 2, (group % 2) ^ (time >= 6))
cohort = np.isin(group, [0, 1, 2, 5])
test = ids[(time >= 6) & cohort]

def sources(folds):
    source = np.full(len(ids), -1)
    for a, b in folds:
        model = KNeighborsClassifier(1, algorithm="brute").fit(X[a], y[a])
        source[b] = a[model.kneighbors(X[b], return_distance=False).ravel()]
        np.testing.assert_array_equal(y[source[b]], model.predict(X[b]))
    assert np.all(source[test] >= 0)
    return source[test]

cv = StratifiedKFold(3, shuffle=True, random_state=42)
random = sources(cv.split(X, y))
past = sources([(ids[arrival < 6], test)])
unseen = sources([(ids[(arrival < 6) & ~cohort], test)])
assert not cohort[unseen].any()
for rows in [random, past, unseen]:
    print(sum(y[rows] == y[test]), sum(arrival[rows] >= 6),
          sum(arrival[rows] >= time[test]))
```

The three columns are correct predictions, unavailable at cutoff and
unavailable at query: `21 22 18`, `6 0 0`, `12 0 0`.

### Keep the forecast origin

[`model_selection::panel`](../../src/model_selection/panel.rs) preserves
input positions in `Split`, annotates excluded IDs with a reason, and keeps
the origin, fold, prediction time and original ID for every `out_of_fold`
value. Only features already available at that row's time belong in the
predictor. Labels with unknown availability stay out of training. Overlapping
windows produce multiple records, one per origin. Score those separately
or choose one origin per row before reporting a row average.

In the [overlap check](../../tests/panel_validation.rs), row 157 has
prediction time 4. Both `[3, 5)` and `[4, 6)` include it. The first fit
has two eligible training rows, the second three. Keying results by
row ID alone would overwrite one prediction. A prior row of a reserved
group is marked `ReservedGroup` even if its label is outstanding or
the group has no visit in that window. Other pending history is
`UnresolvedAtCutoff`; the remaining exclusions are `OutsideTestCohort`
within the interval and `AfterWindow` from its end onward.

### Can the development groups be balanced?

Choose the cohort in advance. A separate diagnostic, `group_balance`,
enumerates proper nonempty group subsets for **2–16** development groups.
It minimizes the absolute count deviations from a requested reciprocal
share, with seeded tie-breaking. Asking for half of each class gave test /
total **5/15, 5/10, 0/5**. Exact stratification is infeasible: all five
rare cases travel together. The tests also use two rare rows in one
group, so even integer-valued targets can be impossible. The diagnostic
lists deviations in the best assignment. A listed class might be divisible
on its own: consider three groups with classes `{2,3}`, `{2,7}`, `{3,7}`.
Any one class can be halved, but no single choice halves all three.
The example takes its development labels from the returning fit, without
consulting future labels to change the temporal cohort.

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
