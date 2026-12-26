# How much does the Extra Trees comparison depend on the seed?

[Issue #727](https://github.com/dmoliveira/scikit-learn-in-rust/issues/727)
· [Protocol](model-search.md#protocol) · [All 140 pairs](quality-forests.jsonl)
· [Earlier implementation study](extra-trees.md)

**The primary score difference changed sign on every holdout.** At
seed 42 Rust trailed on five tasks. Across seeds 42–61 the paired
median still favored scikit-learn on Bank, HAR and ECG5000. It favored
Rust on Housing and Fraud. Bank was the most consistent shortfall:
Rust scored lower on average precision and higher on log loss in
16 of 20 comparisons for each metric. These observations motivate a
closer look at Bank. They do not establish a defect in either library.

## Design

Each engine fit a fresh 32-tree forest with depth capped at 16. We
changed only `random_state` and reversed the engine order on odd
offsets from seed 42. We used the released Rust estimator and
scikit-learn 1.10.0 with the frozen [v9 inputs](benchatlas-v9/README.md)
and one thread. The [runner](../../benchmarks/benchatlas_quality.py)
checked class order, probability bounds and normalization. All 14
seed-42 output hashes and scores matched v9. No fit warned. The clocks
are diagnostics; this study measures variation in scores.

| Task | Train / test × features | Split |
|---|---:|---|
| California Housing | 16,512 / 4,128 × 13 | Random; training medians and one-hot encoding |
| Bank | 36,168 / 9,043 × 50 | Stratified; training categories |
| Fraud | 227,845 / 56,962 × 30 | Chronological; cutoff ties held out |
| Human Activity Recognition (HAR) | 7,352 / 2,947 × 561 | Official participant split |
| ECG5000 | 500 / 4,500 × 140 | Official beat split; no patient separation |
| Breast Cancer (control) | 455 / 114 × 30 | Stratified |
| Concrete (control) | 824 / 206 × 8 | Random |

The last two tasks favored Rust at seed 42. Across the prepared
splits the original audit found five test matches in training on Bank
and six on Concrete. The same observations are reused for every seed.
The variation below is conditional on these splits. No thresholds or
hyperparameters were selected on the holdouts.

## Score distributions

The entries are **median [25th, 75th percentile]** by linear interpolation
over 20 seeds. Δ is **Rust minus scikit-learn**, computed within each
seed before taking quantiles. For RMSE and log loss a negative value
favors Rust. AP is average precision. There were no exact ties. The
[report](../../benchmarks/benchatlas_quality_report.py) also prints
the minimum and maximum differences.

| Primary score | Rust | scikit-learn | Paired Δ | Δ at seed 42 | Rust wins / 20 |
|---|---:|---:|---:|---:|---:|
| Housing RMSE ↓ | 55,545 [55,357, 55,727] | 55,424 [55,306, 55,817] | −89.51 [−345.61, 309.81] | +1,379.17 | 11 |
| Bank AP ↑ | .425960 [.423800, .426886] | .428927 [.427278, .430116] | −.002475 [−.004867, −.001009] | −.000382 | 4 |
| Fraud AP ↑ | .793907 [.788230, .798968] | .794839 [.787510, .796557] | +.002521 [−.004909, .006158] | −.009974 | 13 |
| HAR macro F1 ↑ | .925898 [.923540, .927328] | .928410 [.925221, .929571] | −.001944 [−.006329, .000698] | −.002606 | 8 |
| ECG macro F1 ↑ | .551760 [.547033, .555868] | .554149 [.550760, .558599] | −.004224 [−.009901, .003672] | −.016930 | 6 |
| Cancer ROC AUC ↑ | .998512 [.997644, .998925] | .998264 [.997272, .998843] | +.000248 [−.000744, .000951] | +.001488 | 13 |
| Concrete RMSE ↓ | 5.3431 [5.2652, 5.4911] | 5.3485 [5.3151, 5.4100] | −.0592 [−.1127, .1163] | −.1900 | 12 |

For example, seed 42 gave Rust its largest Housing error and its
lowest Fraud AP in these 20 fits. On both tasks the median of the
paired differences favors Rust while the two separate medians favor
scikit-learn. Pairing equal numeric seeds supplies a reproducible
index. It does not couple the random draws, so consider both summaries.

| Log loss ↓ | Rust | scikit-learn | Paired Δ | Rust wins / 20 |
|---|---:|---:|---:|---:|
| Bank | .291583 [.291259, .292022] | .290777 [.290403, .291051] | +.000738 [+.000168, .001470] | 4 |
| Fraud | .002733 [.002651, .002754] | .002717 [.002659, .002768] | −.000014 [−.000079, .000040] | 11 |
| HAR | .282693 [.280537, .286877] | .284073 [.279102, .286885] | +.000576 [−.005524, .008043] | 10 |
| ECG | .436032 [.415571, .459221] | .443379 [.433248, .458250] | −.010636 [−.037806, .016452] | 13 |
| Cancer | .101443 [.096918, .103903] | .099836 [.095671, .102979] | +.001752 [−.002929, .007554] | 9 |

## ECG: which beats did the decision rule miss?

The ordinary rule chooses the largest mean tree probability. The
[previously explored rule](benchatlas-746357ff/README.md) divides each
probability by the square root of its **training** class count before
choosing a class. The [scorer](../../benchmarks/atlas/case.py) computes
log loss on the original probabilities in both cases. The adjusted rule
was already explored on this split; these are descriptive results.

| Label | Train / test beats | Median recall, Rust / scikit-learn | Adjusted median recall, Rust / scikit-learn |
|---|---:|---:|---:|
| 1 | 292 / 2,627 | .998858 / .998858 | .988580 / .988199 |
| 2 | 177 / 1,590 | .949057 / .949686 | .886478 / .885220 |
| 3 | 10 / 86 | .267442 / .267442 | .488372 / .505814 |
| 4 | 19 / 175 | .325714 / .331429 | .482857 / .477143 |
| 5 | 2 / 22 | 0 / 0 | .272727 / .250000 |

Both ordinary classifiers missed all 22 class-5 beats at **every seed**.
The adjusted rule recovered 4–9 per fit in each library, at the cost of
lower median recall on the two largest classes. It improved macro F1
in all 20 seeds for both engines. Adjusted macro F1 was .590486
[.586772, .597487] versus .594498 [.583975, .600730]; paired Δ was
−.001034 [−.013554, .007113], with ten wins each. With only two
training beats in class 5 and no patient-disjoint validation, these
numbers cannot establish performance on a new patient.

## What equal seeds control

Both [constructors](../../python/sklearn_rust/ensemble.py) use the full
training rows without bootstrapping. The feature budget is the square
root of the number of columns for classification and all columns for
regression. The Rust [forest](../../src/tree/forest.rs) draws per-tree
seeds from `StdRng`. The [split code](../../src/tree/split.rs) shuffles
feature indices, skips constant columns and draws a threshold between
the observed float32 extrema of each usable feature. It can examine
additional features if it found no legal split. Depth, leaf size,
purity and impurity gain constrain further growth. Predictions average
the reached leaf probabilities in estimator order. The two libraries
can choose different features and thresholds at the root despite the
same seed. The observations cannot isolate the effect of any one
implementation choice. We left the sampling and prediction rules intact.

## Reproduce

Use the [v0.14.0 environment](iteration-budget.md#reproduce) with
`pandas==2.2.3`, `OLD` pointing to the release installation, and a
verified local BenchAtlas checkout. Write new results to a fresh path.

```sh
python -B benchmarks/benchatlas_quality.py "$ATLAS" --rust "$OLD" \
  --study forests --output target/quality-forests.jsonl
python -B benchmarks/benchatlas_quality_report.py docs/research
```
