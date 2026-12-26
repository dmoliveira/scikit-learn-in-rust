# How many model searches fit in a minute?

The modified Rust wheel finished **39 and 42** Ridge searches in two
60-second runs. Scikit-learn finished **4 and 12**. Both returned the
same selected penalties on every shared split and the same first-refit
image labels. The short, controlled comparison replicated on a second
Mac; the minute counts come from one busy machine. More chances to
check a result do not establish higher predictive quality.

![Paired CPU speedups on two Macs and cumulative counts for both one-minute runs.](model-search.svg)

**Figure 2.** Left: each point is the reference time divided by the
modified Rust time in one round. Vertical bars mark medians. Right:
the solid line shows round 1 (Rust first), the dashed line round 2
(scikit-learn first). A step counts one dataset, three folds, five
penalties and the final refit. The released Rust wheel appears only in
the short comparison.

## Protocol

1. Compare the [v0.14.0](iteration-budget.md#reproduce) and modified
   `RidgeClassifierCV` and `RidgeCV` wheels with scikit-learn 1.10.0.
   Use identical explicit three-fold splits and five positive penalties,
   scoring accuracy or R². Count selection and the final refit. The
   exploratory Digits goal is a fivefold reduction in paired median CPU
   and elapsed time versus released Rust. Require the same selected
   penalty, validation scores (absolute tolerance `1e-9` for regression)
   and classification decisions. Compare the dense and fallback solvers
   on weighted, ill-conditioned and tied examples before timing.
2. Run complete searches for 60 elapsed seconds with a single thread.
   Each search varies the training folds according to a shared seed
   sequence. Keep the penalty grid fixed. Count completed searches,
   validation scores over time, process CPU and peak worker RSS. Keep
   holdouts out of selection. Score the first completed refit per dataset
   on the common holdout after timing. Compare overlapping seeds; a run
   straddling the deadline does not count. Use separate workers and
   reversed orders. No extrapolation from individual call timings.
3. Test K-means prediction on the five [frozen cases](iteration-budget.md).
   Require identical decisions and diagnostics, whole-query errors and
   ties. Target at least 20% less median paired CPU and elapsed time on
   pixels with no repeated slowdown on the narrow controls.
4. Profile histogram boosting on HAR and Fraud. Check full fits and the
   five smaller controls before accepting any change. Reject changed Rust
   predictions and repeatable regressions in response or training.
5. Extend the [HAR stopping study](har-stopping.md) to binary ranking.
   Compare unchanged penalties at `1e-4` (500 steps), `1e-6` and `1e-8`
   (2,000 steps); measure common objective, gradient, termination, ranking,
   log loss and Brier score. Use original chronological holdouts where
   applicable. Never select solver defaults from holdout results.
6. Hold the five v9 Extra Trees losses and two controls fixed while
   changing only forest seeds 42–61. Compare distributions of the primary
   score; examine ECG recall separately. Different libraries can draw
   different trees from the same seed. Replicate the cross-validation
   comparison on a second machine.

For performance changes use six paired rounds in alternating order and
report both clocks. Flag a regression above 5% on both paired medians
with at least five of six rounds slower on either clock. Independent
datasets, training seeds and timing repetitions answer different questions.
The minute-long experiment is a pilot; report all rounds separately.

## What changed in Ridge?

The previous fold loop repeated a dense singular value decomposition
(SVD) for each penalty. [The new loop](../../src/linear_model/ridge/cv.rs)
forms two products once per eligible training fold. Let A and B be
the centered features and targets, scaled by square roots of the
training weights. For each penalty it solves
`(AᵀA + λI)W = AᵀB` by Cholesky factorization, adjusting λ for weight
normalization. It never forms a full-data product to subtract validation
rows. The same guarded solve can refit the winning model.

The [guard](../../src/linear_model/ridge/press.rs) requires dense inputs,
at least two features, at least 512 training rows and at least four
training rows per feature. A penalty below `sqrt(eps) × trace(AᵀA)`,
a non-normal shift, overflow or a failed factorization leaves the original
solver available. The explicit-fold optimization leaves the dedicated
leave-one-out calculation unchanged. [Tests](../../tests/test_ridge.py)
compare all scores and the refit with independent SVD fits, including
zero weights, repeated columns, permuted folds, with and without intercept,
a weak penalty and ties. Normal equations can amplify rounding error:
the observed agreement is specific to these checks and workloads.

## Paired search and second machine

[M5 Pro recording](search-paired.jsonl) · [M1 recording](search-peer.jsonl)

Training / holdout: Digits 1,437 / 360 with 64 pixels scaled by 1/16,
stratified at seed 42; Gaussian regression 20,000 / 4,000 with 32
features, two linear responses and independent unit normal noise.
Training folds use shuffled stratified K-fold for classification and
shuffled K-fold for regression, seed 42. The penalty grid is
`[0.1, 1, 10, 100, 1000]`. The public calls include fold generation,
selection and refit. Input preparation, imports and holdout scoring are
outside the timer. Each round uses fresh processes, one warm-up and two
timed searches per engine. Order reverses within each pair of rounds.

Values read **released Rust / modified Rust / scikit-learn**. Each clock
shows the median of six round medians. RSS is the median sampled worker
peak during warm-up, including interpreter and inputs. Short peaks can
escape sampling.

| Task / CPU | Elapsed ms | Process CPU ms | Peak RSS MiB |
|---|---:|---:|---:|
| Digits / M5 Pro | 161.14 / 6.54 / 98.71 | 107.92 / 4.41 / 63.99 | 160.2 / 160.7 / 149.4 |
| Regression / M5 Pro | 556.61 / 13.99 / 79.60 | 468.05 / 13.95 / 69.75 | 188.0 / 171.1 / 167.7 |
| Digits / M1 | 66.01 / 2.20 / 25.59 | 66.02 / 2.20 / 25.61 | 156.0 / 155.8 / 144.7 |
| Regression / M1 | 315.05 / 8.99 / 38.70 | 315.07 / 9.00 / 38.70 | 181.9 / 165.9 / 157.9 |

The table below uses **ratios within each round**, then the median
and range across rounds. Both clocks cleared the fivefold target vs.
released Rust in every Digits round. Scikit-learn used less peak RSS in
all four comparisons of medians.

| Task / CPU | Elapsed speedup vs. release | CPU speedup vs. release | vs. scikit-learn, elapsed / CPU |
|---|---:|---:|---:|
| Digits / M5 Pro | 25.40× (19.03–65.44) | 24.73× (23.32–29.19) | 20.78× / 14.91× |
| Regression / M5 Pro | 39.90× (21.42–48.90) | 32.69× (22.76–43.18) | 5.39× / 5.00× |
| Digits / M1 | 30.20× (23.65–31.04) | 30.10× (23.54–30.90) | 11.64× / 11.61× |
| Regression / M1 | 35.04× (34.24–36.22) | 34.99× (34.17–36.15) | 4.35× / 4.34× |

Every engine on both hosts chose 10 on Digits, with mean validation
accuracy 0.937370 and 340/360 correct on the holdout. Prediction hashes
matched. Regression chose 0.1, with mean validation R² 0.974950 and
pooled holdout RMSE 0.996430. The peer rebuilt the inputs locally; the
input, extension, Python wrapper and runner hashes matched. Both machines
are Apple Silicon running the same wheels. This is a hardware replication,
with no independent implementation or new sample of datasets.

## One-minute pilot

[Completion times, selected penalties and scores](search-minute.jsonl)

Each worker warmed up all three tasks at seed 41. It then cycled through
Fashion-MNIST (60,000 / 10,000; 784 pixels), CIFAR-10 (50,000 / 10,000;
192 means of 4×4 blocks in three color channels) and the regression
control. Images use the official splits and fixed scaling by 1/255.
Seed 42 started the first cycle; each new cycle added one. The holdout
was scored only for the first finished model per task, after timing.
Each additional search measures sensitivity to a new fold partition.
Repeated searches share observations and the same five penalties.

| Round / engine in execution order | Complete at 20 / 40 / 60 s | Fashion / CIFAR / regression | Last completion elapsed / CPU, s | Including overrun elapsed / CPU, s | Peak RSS MiB |
|---|---:|---:|---:|---:|---:|
| 1 · modified Rust | 12 / 30 / 39 | 13 / 13 / 13 | 59.99 / 35.38 | 64.15 / 37.97 | 1,348 |
| 1 · scikit-learn | 0 / 3 / 4 | 2 / 1 / 1 | 59.05 / 17.96 | 61.42 / 19.10 | 2,493 |
| 2 · scikit-learn | 3 / 9 / 12 | 4 / 4 / 4 | 48.29 / 35.63 | 60.22 / 43.28 | 2,348 |
| 2 · modified Rust | 9 / 24 / 42 | 14 / 14 / 14 | 58.02 / 34.80 | 60.61 / 37.06 | 1,278 |

The process high-water mark here includes loading, warm-up and the last
incomplete search. A search crossing 60 seconds earns no credit. Process
CPU below elapsed time, especially during the first scikit-learn run,
shows unequal access to CPU time. The pilot fixes elapsed time; it
cannot estimate a throughput ratio under equal CPU allocation.

| Task | Seed 42 penalty | Seed 42 validation | First-refit holdout | Highest validation in round 1, Rust / scikit-learn | Round 2 |
|---|---:|---:|---:|---:|---:|
| Fashion-MNIST | 10 | 0.821133 | 0.8112 accuracy | 0.822417 / 0.821550 | 0.822417 / 0.822017 |
| CIFAR-10 | 10 | 0.408740 | 0.4082 accuracy | 0.409080 / 0.408740 | 0.409080 / 0.408940 |
| Regression | 0.1 | 0.974950 | 0.996430 RMSE | 0.974983 / 0.974950 | 0.974983 / 0.974976 |

Both engines agreed on all 20,000 first-refit image decisions. Across the
four overlapping searches in round 1 and twelve in round 2, selected
penalties were identical and validation scores agreed within `1e-9`.
Larger maxima after more attempts can arise from partition noise alone.
We did not select folds or a final model by those maxima.

## Reproduce

Use the [wheel instructions](iteration-budget.md#reproduce) with the same
software: Python 3.12.16, NumPy 2.3.5, SciPy 1.18.1, scikit-learn 1.10.0
and psutil 7.2.2. `OLD` and `RIDGE` are separate checked-hash installs
from `19ceb163` and `4d7cb7a8`. Run the first command on both hosts,
using the second host's result as `search-peer.jsonl`. The hosts ran
macOS 26.4.1 (M5 Pro) and 27.3 (M1). The minute pilot needs the verified
BenchAtlas checkout in `ATLAS`. Outputs must be fresh paths.

```sh
python -B benchmarks/benchatlas_search.py --rust "$RIDGE" --baseline "$OLD" \
  --output target/search-paired.jsonl
python -B benchmarks/benchatlas_search.py --rust "$RIDGE" --minute --atlas "$ATLAS" \
  --output target/search-minute.jsonl
# Verify the archived recordings and regenerate Figure 2 with Matplotlib 3.11.2.
MPLBACKEND=Agg python -B benchmarks/benchatlas_search_figure.py docs/research \
  --svg target/model-search.svg --pdf target/model-search.pdf
```
