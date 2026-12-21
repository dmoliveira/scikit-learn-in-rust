# BenchAtlas v2: a fresh three-way comparison

[Interactive recording](https://dmoliveira.github.io/scikit-learn-in-rust/benchmarks/benchatlas.html?run=v2#results)
· [Chart all 71 cases](https://dmoliveira.github.io/scikit-learn-in-rust/benchmarks/?run=v2)
· [Original 35-dataset study](../benchatlas-746357ff/README.md)
· [Roadmap](https://github.com/dmoliveira/scikit-learn-in-rust/issues/588)

Version 2 reruns the 70 frozen cases and adds an independent NYC Yellow
Taxi duration workload. The runner checks the train, query and holdout
label hashes in the original screen before timing any of those 70 cases.
The [71-case recording](screen.jsonl) measures release wheels from
[`fdfa4413`](https://github.com/dmoliveira/scikit-learn-in-rust/commit/fdfa44132d8e16ef243500d90043070a6d5f2d42)
and [`b872b275`](https://github.com/dmoliveira/scikit-learn-in-rust/commit/b872b275).
The latter contains the estimator code merged in [#606](https://github.com/dmoliveira/scikit-learn-in-rust/pull/606);
the packaged Rust, bindings, Python and dependency sources are identical
to that merge on `main`.

## Results

The two Rust builds produced byte-identical outputs on **63 of 71 cases**.
The other eight, all Ridge regressions, passed independent solve checks
in new Rust and scikit-learn. No solver warnings were recorded.

The counts below use the original 70 cases. Each triple is better /
tied / worse for new Rust; quality is compared at six decimal places.
The screen gives each case equal weight, regardless of time or size.

| Measure | vs. old Rust | vs. scikit-learn |
|---|---:|---:|
| Prediction quality | 0 / 69 / 1 | 14 / 43 / 13 |
| Fit time | 48 / 0 / 22 | 38 / 0 / 32 |
| Full response time | 39 / 0 / 31 | 35 / 0 / 35 |
| Peak worker RSS | 39 / 2 / 29 | 62 / 0 / 8 |

Energy Efficiency fold 3 is the one lower-quality Rust score at this
precision: test RMSE rose slightly even though the corrected predictions
agree with the independent Ridge solution. See the [full report](report.md)
for the per-case values and range of timed calls. Use paired evidence
below for the size of a particular timing improvement.

## Design

All engines receive the same float64 values, split and training-only
preprocessing. This is a one-round screen with a separate fit and
response warm-up followed by two timed calls per phase. Peak RSS is
sampled during the warm-up and includes the worker runtime, supplied
buffers, temporary storage and fitted model. The timed response covers
the entire query batch. Engine order varies by case; separate paired
studies reverse order to check whether a specific timing difference
repeats. The screen is descriptive and does not estimate timing variance
across independent rounds. The first pass hit its time limit during
Electricity. The recording retains the 46 cases before Electricity and
uses a second invocation for Electricity onward. Both invocations have
identical environment metadata and extension hashes. The raw Electricity
replay illustrates timing variability: new Rust's summed update time
was 0.54 s in the [first pass](electricity-first-pass.jsonl) and 5.58 s
in the retained recording, with identical predictions.

The full screen uses one thread requested per engine, release Rust
wheels and scikit-learn 1.10.0. It checks identical Rust output hashes
where the same arithmetic is expected, and checks complete signed
margins on RidgeClassifier along with its labels. For the revised Ridge
solvers it checks dense multi-output predictions against augmented
least squares and sparse indicator predictions against an independent
SciPy solve. Scikit-learn uses LSQR with `tol=1e-10` on Rossmann and
`sparse_cg` with `tol=1e-12` and a 2,000-step cap on Taxi. LSQR at
`tol=1e-12` still missed the Taxi prediction-error bound in a solver
check, whereas `sparse_cg` agreed within `3.76e-8` minutes. All three
Isolation Forests use row sampling with replacement;
scikit-learn used its default without replacement in the original screen.
Different libraries still draw different trees.

## Paired implementation checks

[Multi-output Ridge](../ridge-products.md) trained 3.65× faster and
returned 853,720 M5 forecasts 2.63× faster than the previous wheel on
macOS. Peak worker RSS fell from 120.4 to 113.5 MiB. Scikit-learn
trained slower but still returned forecasts faster. All five Energy
folds reproduced the previous Rust predictions.
[Compare M5 and Energy](https://dmoliveira.github.io/scikit-learn-in-rust/benchmarks/benchatlas.html?run=ridge#results).

[Binary logistic regression](../binary-logistic.md) returned identical
probabilities across 232,400 queries. Santander fit improved 2.39× and
response 1.63×; Adult improved 2.03× and 1.76×. Both phases improved in
all six rounds on those two datasets. Scikit-learn still had the faster
median fit and response on four of the five cases.
[Inspect the step counts and trials](https://dmoliveira.github.io/scikit-learn-in-rust/benchmarks/benchatlas.html?run=binary#results).

The [Extra Trees recheck](../extra-trees.md) repeats all nine forest
cases across six rounds. Median fit and response times improved in
each case against the previous Rust build, with identical predictions.
Against scikit-learn, Rust had the faster median fit in five cases,
faster response in seven and lower peak worker RSS in all nine.
[Compare the individual trials](https://dmoliveira.github.io/scikit-learn-in-rust/benchmarks/benchatlas.html?run=forest#results).

After this screen, [large CSR inputs](../csr-input-buffers.md) used
less peak memory on Rossmann and IMDb, and [macOS RidgeClassifier](../dense-ridge-response.md)
returned the same labels faster on Fashion-MNIST and Arxiv. A separate
[Bike Sharing experiment](../bike-calendar.md) tested calendar features
chosen on earlier training windows. On [California Housing](../housing-neighborhood.md),
a smaller forest with neighborhood prices learned outside each training
fold reduced RMSE from $56,490 to $45,224. The screen above keeps the
original inputs, models and measurements.

- [Dense multiclass logistic regression](../dense-logistic-batches.md)
  landed in [#606](https://github.com/dmoliveira/scikit-learn-in-rust/pull/606).
  On the same HAR holdout in four paired rounds against `e2b1b4cf`, fit
  improved from 4,519 to 1,543 ms and response from 12.27 to 4.12 ms.
  The probability matrices and iteration counts matched. Peak worker RSS
  was 151.5 versus 151.2 MiB; scikit-learn still fit and responded faster.
- [Direct CSR index conversion](csr-gated-paired.jsonl) preserved every
  Rust output and lowered peak RSS from 344.6 to 294.2 MiB on Rossmann
  and from 221.8 to 195.7 MiB on IMDb. On Rossmann, fit rose from 122.3
  to 171.5 ms and the candidate was slower in all four rounds. The
  prototype was superseded by the eight-round recheck in
  [#605](https://github.com/dmoliveira/scikit-learn-in-rust/issues/605).
- [#607](https://github.com/dmoliveira/scikit-learn-in-rust/issues/607) investigated
  dense RidgeClassifier response. The earlier paired Fashion-MNIST and
  Arxiv measurements put Rust at about three times scikit-learn's response
  time after their fit improvement.

## Additional dataset: NYC Yellow Taxi

The [BenchAtlas protocol](https://dmoliveira.github.io/bench-atlas/datasets/taxi/)
holds out January 25–31, 2024. Training takes only pickups before
January 25 whose drop-off was also before that date. Trip duration in
minutes is the target. The model sees pickup zone, hour and weekday,
one-hot encoded from training rows. Drop-off time supplies labels and
the embargo; distance, fare, tips and all other post-trip measurements
are excluded from the features.

| Raw trips | Training | Holdout | Pickup outside January | Invalid duration or zone | Training embargo |
|---:|---:|---:|---:|---:|---:|
| 2,964,624 | 2,255,891 | 707,156 | 18 | 886 | 673 |

Valid trips have a positive duration of at most 24 hours and a positive
pickup zone. The zone-only training median scored **7.6404 min MAE**.
A second control used a training median by zone, hour and weekday/weekend
for cells with at least 30 trips, falling back to the zone median. It
scored **7.4136 min**, compared with **7.8084 min** for additive Ridge in
all three libraries. Neither control looks at holdout durations until
scoring. Their scores describe the features and prediction rule; the
estimator fit and response timers cover Ridge.

## Coverage boundary

The original 35 workloads use all 12 prepared splits and 23 raw editions.
Taxi is the added raw edition. The other 14 catalog entries stay outside
the screen: Camelyon17, COCO, MSLR, MVTec, Speech Commands and Criteo Click
Logs lack a complete local evaluation split (the Click Logs shard is
not a time holdout); HIGGS, OTTO, RelBench, Criteo Uplift and RetailRocket
exceed this run's workload budget; GloVe, SIFT and RCV1 need separate
retrieval or multilabel protocols.

## Reproduce

Regenerate the [full report](report.md) and a CSV with one row per engine
per case. This requires Python's standard library and the recording:

```sh
python3 benchmarks/benchatlas_report.py docs/research/benchatlas-v2/screen.jsonl \
  --csv atlas-v2.csv > atlas-v2.md
```

### Rerun from source

Use Python 3.12, [the pinned benchmark dependencies](../../../benchmarks/requirements.txt),
`pandas==2.2.3`, `python-dateutil==2.9.0.post0`, `psutil==7.2.2` and
`pyarrow==23.0.1`. Put a local BenchAtlas checkout with verified archives
and prepared splits at `$ATLAS`. At each source revision in a separate
checkout and Cargo target directory, build the default-feature wheel
with `maturin build --release --locked --interpreter /path/to/python3.12`
(recorded with rustc 1.100.1 and maturin 1.16.0).
Install the candidate in the active environment and install the baseline
with `uv pip install --no-deps --target "$OLD" /path/to/baseline.whl`.
Use an absolute path for `$OLD` and set `OLD_REV` and `NEW_REV` to the
source commits above. The host record and trial records include the
runner and installed native-extension checksums.

```sh
python benchmarks/benchatlas.py "$ATLAS" --suite local --tol 1e-4 \
  --three-way --baseline "$OLD" --check-ridge --rounds 1 --repeats 2 \
  --old-revision "$OLD_REV" --new-revision "$NEW_REV" \
  --verify-screen docs/research/benchatlas-746357ff/screen.jsonl \
  --output target/benchatlas-v2.jsonl
```

Use `--suite comparable` for the original 35 datasets without the optional
Parquet dependency. Use `--datasets` for targeted rechecks and
`--profile-csr` to measure CSR construction separately from fit and
response. The archived data contains timings, scores and hashes.

To reproduce the recorded worker order, run the screen command twice
with a fresh output path each time, replacing `--suite local` with:

```text
--datasets cancer concrete bike housing bank fraud har cover fashion news imdb movies adult ames ecg energy thyroid shuttle veterans
--datasets electricity digits mnist cifar esc mol arxiv beir credit ieee porto santander olist rossmann amazon m5 taxi
```

The engine-order seed resets at the start of each invocation. Give the
report renderer both outputs in that order; it checks that the two
headers agree, that the builds match and that no case is duplicated.

To replay the CSR experiment, use baseline `e2b1b4cf` and candidate
[`f396bbf3`](https://github.com/dmoliveira/scikit-learn-in-rust/commit/f396bbf3cfc3b07a569c6720938e0ea80aea2cf9).
Replace `--suite local --rounds 1 --repeats 2` in the measurement command
with `--datasets rossmann news imdb --rounds 4 --repeats 3 --profile-csr`
and write to a fresh output path. The report renderer reads the paired
JSONL directly and includes a table for the separate CSR conversion clocks.
