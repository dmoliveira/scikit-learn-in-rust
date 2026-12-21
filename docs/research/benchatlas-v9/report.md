# BenchAtlas: old Rust / new Rust / Python

36 local datasets, 71 scored cases. Rust `fdfa44132d8e16ef243500d90043070a6d5f2d42` and `c0b779a6cea0121199a13d6cd1c3d761cd74dbd0` are release Python extensions. Python means scikit-learn 1.10.0. Apple M5 Pro, macOS-26.4.1-arm64-arm-64bit, Python 3.12.16, NumPy 2.3.5, SciPy 1.18.1, one thread requested per engine.

Workers disabled bytecode writes and verified checked-hash caches for both Rust wrappers.

## How often did new Rust win?

Counts are **better / tied / worse** for new Rust. Each case counts once, including separate folds and seeds. Quality compares the primary score at six decimal places in the direction shown below. Costs use unrounded values.

| Cases | Measure | vs. scikit-learn | vs. old Rust |
|---|---|---:|---:|
| All (71) | Quality | 14 / 44 / 13 | 0 / 70 / 1 |
| All (71) | Response | 51 / 0 / 20 | 59 / 0 / 12 |
| All (71) | Fit | 47 / 0 / 24 | 61 / 0 / 10 |
| All (71) | Peak worker RSS | 64 / 0 / 7 | 39 / 2 / 30 |
| Without Taxi (70) | Quality | 14 / 43 / 13 | 0 / 69 / 1 |
| Without Taxi (70) | Response | 51 / 0 / 19 | 58 / 0 / 12 |
| Without Taxi (70) | Fit | 46 / 0 / 24 | 60 / 0 / 10 |
| Without Taxi (70) | Peak worker RSS | 63 / 0 / 7 | 38 / 2 / 30 |

### Which cases met all four conditions?

Each column shows **equal or better quality / also faster fit and response / also lower peak RSS**. All conditions must hold on the same case against the same reference. Ties count for quality only.

| Estimator | Cases | vs. scikit-learn | vs. old Rust |
|---|---:|---:|---:|
| All | 71 | 58 / 32 / 31 | 70 / 52 / 35 |
| Without Taxi | 70 | 57 / 32 / 31 | 69 / 51 / 34 |
| ExtraTreesClassifier | 6 | 2 / 2 / 2 | 6 / 6 / 6 |
| ExtraTreesRegressor | 3 | 2 / 1 / 1 | 3 / 2 / 0 |
| GaussianNB | 2 | 2 / 2 / 2 | 2 / 2 / 0 |
| HistGradientBoostingClassifier | 4 | 4 / 2 / 2 | 4 / 3 / 1 |
| HistGradientBoostingRegressor | 3 | 3 / 2 / 2 | 3 / 1 / 0 |
| IsolationForest | 6 | 3 / 3 / 3 | 6 / 5 / 2 |
| KMeans | 5 | 5 / 0 / 0 | 5 / 5 / 1 |
| LogisticRegression | 16 | 11 / 6 / 5 | 16 / 9 / 7 |
| MultinomialNB | 2 | 2 / 0 / 0 | 2 / 1 / 1 |
| Ridge | 15 | 15 / 9 / 9 | 14 / 9 / 8 |
| RidgeClassifier | 8 | 8 / 5 / 5 | 8 / 8 / 8 |
| TfidfTransformer | 1 | 1 / 0 / 0 | 1 / 1 / 1 |

### Lower quality than scikit-learn

| Case | Metric | New Rust | scikit-learn |
|---|---|---:|---:|
| housing · ExtraTreesRegressor (32 trees) | RMSE ↓ | 56490.403819 | 55111.230519 |
| bank · LogisticRegression | AP ↑ | 0.410906 | 0.410914 |
| bank · ExtraTreesClassifier (32 trees) | AP ↑ | 0.428640 | 0.429022 |
| fraud · LogisticRegression | AP ↑ | 0.737544 | 0.740412 |
| fraud · ExtraTreesClassifier (32 trees) | AP ↑ | 0.785131 | 0.795105 |
| har · LogisticRegression | Macro F1 ↑ | 0.954473 | 0.954675 |
| har · ExtraTreesClassifier (32 trees) | Macro F1 ↑ | 0.926774 | 0.929380 |
| ecg · ExtraTreesClassifier (32 trees) | Macro F1 ↑ | 0.541781 | 0.558710 |
| thyroid · IsolationForest (64 trees) seed42 | AP ↑ | 0.285304 | 0.331932 |
| thyroid · IsolationForest (64 trees) seed43 | AP ↑ | 0.307204 | 0.350106 |
| shuttle · IsolationForest (64 trees) seed42 | AP ↑ | 0.977413 | 0.984915 |
| credit · LogisticRegression | ROC AUC ↑ | 0.737887 | 0.737893 |
| ieee · LogisticRegression | ROC AUC ↑ | 0.768767 | 0.770620 |

### Largest cost gaps behind scikit-learn

Up to five cases per measure, ranked by absolute excess for the full workload. Small differences and single-round results need repeated measurements.

| Measure | Case | New Rust | scikit-learn | Excess |
|---|---|---:|---:|---:|
| Response (ms) | ieee · LogisticRegression | 23.345 | 2.620 | 20.725 |
| Response (ms) | mnist · KMeans pixels | 12.955 | 4.471 | 8.483 |
| Response (ms) | taxi · Ridge | 5.184 | 1.754 | 3.430 |
| Response (ms) | arxiv · RidgeClassifier | 15.802 | 13.024 | 2.778 |
| Response (ms) | news · MultinomialNB | 8.492 | 6.373 | 2.119 |
| Fit (ms) | ieee · LogisticRegression | 2,510.739 | 1,350.171 | 1,160.568 |
| Fit (ms) | har · HistGradientBoostingClassifier | 3,066.411 | 2,161.722 | 904.690 |
| Fit (ms) | bike · ExtraTreesRegressor (32 trees) | 898.655 | 221.108 | 677.547 |
| Fit (ms) | fraud · HistGradientBoostingClassifier | 1,290.285 | 813.567 | 476.718 |
| Fit (ms) | har · LogisticRegression | 713.818 | 322.336 | 391.482 |
| Peak worker RSS (MiB) | santander · LogisticRegression | 626.422 | 438.484 | 187.938 |
| Peak worker RSS (MiB) | porto · LogisticRegression | 558.156 | 399.406 | 158.750 |
| Peak worker RSS (MiB) | cover · LogisticRegression | 527.375 | 436.188 | 91.188 |
| Peak worker RSS (MiB) | ieee · LogisticRegression | 376.984 | 299.312 | 77.672 |
| Peak worker RSS (MiB) | imdb · MultinomialNB | 196.719 | 189.438 | 7.281 |

### Which joint wins repeated?

Each screen compares its own candidate with the named reference. Both means the same dataset, model and variant met all four conditions in both screens. Timing variation can change membership.

| Reference | Prior | Current | Both | Prior only | Current only |
|---|---:|---:|---:|---:|---:|
| scikit-learn | 29 | 31 | 26 | 3 | 5 |
| Old Rust | 29 | 35 | 23 | 6 | 12 |

### Which time gaps persisted on both clocks?

A gap requires strictly higher elapsed **and** process CPU time for new Rust on a batch case. Repeated gaps match the dataset, model, variant, phase and reference across screens. Interleaved replays have no per-phase CPU time. These counts help prioritize paired measurements; timing variation still matters.

| Reference | Phase | Prior | Current | Repeated |
|---|---|---:|---:|---:|
| scikit-learn | Fit | 24 | 24 | 18 |
| scikit-learn | Response | 18 | 19 | 15 |
| Old Rust | Fit | 10 | 9 | 5 |
| Old Rust | Response | 13 | 9 | 4 |

All repeated gaps in milliseconds, sorted by current CPU excess within each group. Each difference uses that screen’s own candidate and reference.

| Reference | Phase | Case | Prior elapsed | Prior CPU | Current elapsed | Current CPU |
|---|---|---|---:|---:|---:|---:|
| scikit-learn | Fit | har · HistGradientBoostingClassifier | 612.385 | 610.776 | 904.690 | 899.042 |
| scikit-learn | Fit | ieee · LogisticRegression | 1107.299 | 995.249 | 1160.568 | 483.476 |
| scikit-learn | Fit | fraud · HistGradientBoostingClassifier | 367.033 | 374.088 | 476.718 | 472.770 |
| scikit-learn | Fit | har · LogisticRegression | 523.053 | 516.948 | 391.482 | 389.867 |
| scikit-learn | Fit | housing · ExtraTreesRegressor (32 trees) | 204.609 | 204.031 | 188.157 | 201.706 |
| scikit-learn | Fit | bike · ExtraTreesRegressor (32 trees) | 39.191 | 37.648 | 677.547 | 118.720 |
| scikit-learn | Fit | porto · LogisticRegression | 91.946 | 88.510 | 86.258 | 83.110 |
| scikit-learn | Fit | movies · Ridge | 242.433 | 119.172 | 78.879 | 77.605 |
| scikit-learn | Fit | santander · LogisticRegression | 43.708 | 43.669 | 55.467 | 56.084 |
| scikit-learn | Fit | fraud · LogisticRegression | 18.535 | 18.573 | 56.865 | 49.390 |
| scikit-learn | Fit | mnist · KMeans PCA32 | 41.396 | 42.769 | 38.642 | 38.848 |
| scikit-learn | Fit | ames · Ridge | 8.918 | 8.250 | 5.427 | 5.364 |
| scikit-learn | Fit | olist · LogisticRegression | 4.179 | 4.198 | 3.979 | 4.111 |
| scikit-learn | Fit | bike · Ridge calendar | 3.007 | 3.013 | 2.912 | 2.900 |
| scikit-learn | Fit | beir · TfidfTransformer | 1.198 | 1.187 | 1.609 | 1.742 |
| scikit-learn | Fit | digits · KMeans seed44 | 1.310 | 1.522 | 1.257 | 1.468 |
| scikit-learn | Fit | digits · KMeans seed42 | 0.857 | 1.345 | 1.160 | 1.373 |
| scikit-learn | Fit | digits · KMeans seed43 | 1.176 | 1.361 | 1.061 | 1.161 |
| scikit-learn | Response | mnist · KMeans pixels | 13.882 | 13.429 | 8.483 | 8.441 |
| scikit-learn | Response | taxi · Ridge | 5.710 | 5.651 | 3.430 | 3.425 |
| scikit-learn | Response | news · MultinomialNB | 9.213 | 5.683 | 2.119 | 2.043 |
| scikit-learn | Response | santander · LogisticRegression | 0.927 | 1.066 | 1.158 | 1.307 |
| scikit-learn | Response | ieee · LogisticRegression | 0.834 | 0.928 | 20.725 | 1.062 |
| scikit-learn | Response | porto · LogisticRegression | 0.988 | 1.082 | 0.624 | 0.872 |
| scikit-learn | Response | fraud · LogisticRegression | 0.107 | 0.131 | 1.134 | 0.813 |
| scikit-learn | Response | har · LogisticRegression | 0.801 | 0.821 | 0.702 | 0.703 |
| scikit-learn | Response | rossmann · Ridge | 0.477 | 0.488 | 0.528 | 0.519 |
| scikit-learn | Response | adult · LogisticRegression | 0.077 | 0.073 | 0.348 | 0.364 |
| scikit-learn | Response | fashion · RidgeClassifier | 0.583 | 0.577 | 0.203 | 0.323 |
| scikit-learn | Response | arxiv · RidgeClassifier | 2.234 | 2.091 | 2.778 | 0.241 |
| scikit-learn | Response | cifar · RidgeClassifier | 0.031 | 0.024 | 0.240 | 0.205 |
| scikit-learn | Response | mnist · KMeans PCA32 | 0.080 | 0.100 | 0.158 | 0.177 |
| scikit-learn | Response | movies · Ridge | 0.057 | 0.067 | 0.007 | 0.034 |
| Old Rust | Fit | bike · ExtraTreesRegressor (32 trees) | 4.380 | 3.119 | 649.003 | 84.350 |
| Old Rust | Fit | veterans · LogisticRegression fold5 | 0.953 | 0.546 | 0.825 | 0.432 |
| Old Rust | Fit | veterans · LogisticRegression fold1 | 0.998 | 0.351 | 0.224 | 0.178 |
| Old Rust | Fit | thyroid · IsolationForest (64 trees) seed42 | 0.049 | 0.054 | 0.130 | 0.101 |
| Old Rust | Fit | concrete · Ridge | 0.002 | 0.002 | 0.002 | 0.010 |
| Old Rust | Response | housing · HistGradientBoostingRegressor | 0.066 | 0.073 | 0.204 | 0.230 |
| Old Rust | Response | fraud · HistGradientBoostingClassifier | 0.400 | 0.288 | 0.152 | 0.180 |
| Old Rust | Response | energy · Ridge fold4 | 0.001 | 0.002 | 0.000 | 0.012 |
| Old Rust | Response | veterans · LogisticRegression fold1 | 0.027 | 0.014 | 0.001 | 0.002 |

### What if you reuse the fitted model?

On 69 batch cases, estimate **one fit + N × one full response** from the recorded medians. Count a case only if new Rust matched or beat the primary score and the estimated total was strictly lower on both clocks. Repeated means the same case qualified in both screens. This projection assumes fixed batch size and cost. It excludes interleaved updates, does not require lower memory and does not measure sustained throughput or single-row latency.

| Reference | Full batches | Prior | Current | Repeated |
|---|---:|---:|---:|---:|
| scikit-learn | 1 | 38 | 39 | 34 |
| scikit-learn | 10 | 39 | 40 | 37 |
| scikit-learn | 100 | 41 | 39 | 36 |
| Old Rust | 1 | 60 | 61 | 55 |
| Old Rust | 10 | 61 | 59 | 54 |
| Old Rust | 100 | 60 | 59 | 54 |

### Which memory gaps persisted?

Count a gap when new Rust used strictly more memory than the reference. Worker peak is the largest sampled RSS. Fit and query increases subtract each phase’s own starting RSS and take the median across rounds. They exclude interleaved updates. The last column counts repeated phase gaps where Rust also had a **lower worker peak in both screens**. Retained allocations affect the next phase’s starting RSS, and sampling can miss short peaks.

| Reference | Measure | Prior | Current | Repeated | Despite lower peaks |
|---|---|---:|---:|---:|---:|
| scikit-learn | Worker peak | 6 | 7 | 6 | — |
| scikit-learn | Fit increase | 48 | 45 | 45 | 38 |
| scikit-learn | Query increase | 63 | 66 | 63 | 58 |
| Old Rust | Worker peak | 29 | 30 | 22 | — |
| Old Rust | Fit increase | 35 | 37 | 25 | 5 |
| Old Rust | Query increase | 26 | 29 | 13 | 5 |

Up to five repeated gaps per group, ranked by current excess in MiB.

| Reference | Measure | Case | Prior excess | Current excess |
|---|---|---|---:|---:|
| scikit-learn | Worker peak | santander · LogisticRegression | 194.562 | 187.938 |
| scikit-learn | Worker peak | porto · LogisticRegression | 159.391 | 158.750 |
| scikit-learn | Worker peak | cover · LogisticRegression | 90.969 | 91.188 |
| scikit-learn | Worker peak | ieee · LogisticRegression | 79.344 | 77.672 |
| scikit-learn | Worker peak | imdb · MultinomialNB | 4.906 | 7.281 |
| scikit-learn | Fit increase | santander · LogisticRegression | 246.812 | 242.375 |
| scikit-learn | Fit increase | porto · LogisticRegression | 212.344 | 212.062 |
| scikit-learn | Fit increase | cover · LogisticRegression | 148.750 | 150.422 |
| scikit-learn | Fit increase | ieee · LogisticRegression | 131.234 | 131.531 |
| scikit-learn | Fit increase | imdb · MultinomialNB | 53.750 | 52.750 |
| scikit-learn | Query increase | mnist · KMeans pixels | 60.094 | 60.094 |
| scikit-learn | Query increase | cifar · RidgeClassifier | 14.828 | 14.844 |
| scikit-learn | Query increase | fraud · HistGradientBoostingClassifier | 13.188 | 13.156 |
| scikit-learn | Query increase | har · HistGradientBoostingClassifier | 12.797 | 12.719 |
| scikit-learn | Query increase | rossmann · Ridge | 8.359 | 8.719 |
| Old Rust | Worker peak | mnist · KMeans pixels | 0.953 | 3.453 |
| Old Rust | Worker peak | movies · Ridge | 0.203 | 2.844 |
| Old Rust | Worker peak | bike · ExtraTreesRegressor (32 trees) | 5.281 | 2.516 |
| Old Rust | Worker peak | bank · LogisticRegression | 0.047 | 1.469 |
| Old Rust | Worker peak | veterans · LogisticRegression fold1 | 1.703 | 1.406 |
| Old Rust | Fit increase | credit · LogisticRegression | 0.422 | 2.312 |
| Old Rust | Fit increase | beir · TfidfTransformer | 1.062 | 1.359 |
| Old Rust | Fit increase | veterans · LogisticRegression fold2 | 0.141 | 0.953 |
| Old Rust | Fit increase | bank · LogisticRegression | 0.109 | 0.672 |
| Old Rust | Fit increase | ieee · LogisticRegression | 0.281 | 0.625 |
| Old Rust | Query increase | housing · ExtraTreesRegressor (32 trees) | 0.016 | 0.484 |
| Old Rust | Query increase | movies · Ridge | 0.188 | 0.188 |
| Old Rust | Query increase | bank · LogisticRegression | 0.031 | 0.047 |
| Old Rust | Query increase | imdb · MultinomialNB | 0.203 | 0.047 |
| Old Rust | Query increase | olist · LogisticRegression | 0.031 | 0.047 |

## All datasets

**Every triple is old Rust / new Rust / Python.** The last column is old Rust time divided by new Rust time; values below 1 mean a slowdown. Response time covers the entire query set. RSS is sampled worker memory, including the runtime and inputs; it excludes the data-preparation process. Old/new prediction hashes matched in 63 of 71 cases.

For 6 dense multi-output Ridge cases, new Rust and scikit-learn each had to match an independent augmented least-squares solution to 1e-8 absolute error on every output. See the per-case maximum errors below.

Sparse indicator Ridge used an independent normal-equation solve. New Rust agreed within 1e-8 and scikit-learn within 1e-7 absolute error. scikit-learn solver settings: rossmann lsqr at tol=1e-10; taxi sparse_cg at tol=1e-12.

1 round(s) × 2 timed calls per engine after a separate RSS warm-up. Median of round medians. For repeated seeds or folds: mean quality, median times and speedups, maximum sampled RSS. These are local measurements. Seeds in different libraries do not necessarily produce the same trees.

| Dataset · model | Metric | Quality | Fit ms | Response ms | Peak MiB | Fit / response speedup |
|---|---|---:|---:|---:|---:|---:|
| cancer · LogisticRegression | ROC AUC ↑ | 0.996032 / 0.996032 / 0.996032 | 0.291 / 0.254 / 1.352 | 0.008 / 0.013 / 0.081 | 62.7 / 63.2 / 119.3 | 1.14× / 0.62× |
| cancer · ExtraTreesClassifier (32 trees) | ROC AUC ↑ | 0.998512 / 0.998512 / 0.997024 | 5.051 / 1.840 / 14.830 | 0.261 / 0.085 / 0.868 | 63.9 / 63.4 / 127.5 | 2.75× / 3.05× |
| cancer · HistGradientBoostingClassifier | ROC AUC ↑ | 0.996362 / 0.996362 / 0.996362 | 3.902 / 3.502 / 9.468 | 0.049 / 0.046 / 0.162 | 62.8 / 62.8 / 127.2 | 1.11× / 1.06× |
| concrete · Ridge | RMSE ↓ | 9.796411 / 9.796411 / 9.796411 | 0.031 / 0.033 / 0.508 | 0.007 / 0.004 / 0.084 | 62.9 / 62.7 / 118.9 | 0.95× / 1.89× |
| concrete · ExtraTreesRegressor (32 trees) | RMSE ↓ | 5.234042 / 5.234042 / 5.424042 | 26.230 / 25.609 / 32.918 | 1.268 / 0.238 / 1.494 | 66.2 / 66.3 / 130.7 | 1.02× / 5.34× |
| concrete · HistGradientBoostingRegressor | RMSE ↓ | 5.477883 / 5.477883 / 5.477883 | 4.280 / 3.262 / 10.425 | 0.176 / 0.208 / 0.404 | 62.8 / 62.9 / 127.7 | 1.31× / 0.85× |
| bike · Ridge | MAE ↓ | 168.235735 / 168.235735 / 168.235735 | 0.306 / 0.286 / 0.851 | 0.019 / 0.015 / 0.070 | 64.7 / 64.6 / 119.2 | 1.07× / 1.29× |
| bike · Ridge calendar | MAE ↓ | 85.129493 / 85.129493 / 85.129493 | 4.442 / 4.821 / 1.910 | 0.105 / 0.116 / 0.095 | 83.2 / 83.2 / 136.5 | 0.92× / 0.91× |
| bike · ExtraTreesRegressor (32 trees) | MAE ↓ | 71.515774 / 71.515774 / 71.675632 | 249.652 / 898.655 / 221.108 | 17.452 / 9.173 / 7.223 | 86.7 / 89.2 / 179.0 | 0.28× / 1.90× |
| bike · HistGradientBoostingRegressor | MAE ↓ | 74.225283 / 74.225283 / 74.225283 | 77.018 / 42.721 / 48.818 | 0.806 / 0.506 / 2.801 | 66.1 / 67.1 / 128.6 | 1.80× / 1.59× |
| housing · Ridge | RMSE ↓ | 70056.110058 / 70056.110058 / 70056.110058 | 1.367 / 1.003 / 1.310 | 0.071 / 0.050 / 0.131 | 68.9 / 67.3 / 122.1 | 1.36× / 1.42× |
| housing · ExtraTreesRegressor (32 trees) | RMSE ↓ | 56490.403819 / 56490.403819 / 55111.230519 | 1,057.673 / 964.417 / 776.260 | 54.344 / 14.229 / 39.864 | 97.7 / 98.1 / 188.9 | 1.10× / 3.82× |
| housing · HistGradientBoostingRegressor | RMSE ↓ | 56578.521862 / 56578.521862 / 56578.521866 | 115.515 / 65.934 / 61.902 | 1.491 / 1.695 / 6.014 | 69.6 / 70.5 / 130.4 | 1.75× / 0.88× |
| bank · LogisticRegression | AP ↑ | 0.410906 / 0.410906 / 0.410914 | 22.207 / 16.388 / 17.618 | 0.437 / 0.242 / 0.567 | 99.6 / 101.1 / 138.6 | 1.36× / 1.81× |
| bank · ExtraTreesClassifier (32 trees) | AP ↑ | 0.428640 / 0.428640 / 0.429022 | 2,003.815 / 620.075 / 564.931 | 59.952 / 13.971 / 23.398 | 113.9 / 113.0 / 170.0 | 3.23× / 4.29× |
| bank · HistGradientBoostingClassifier | AP ↑ | 0.460730 / 0.460730 / 0.460730 | 611.209 / 327.731 / 367.173 | 2.438 / 2.156 / 12.989 | 104.3 / 104.0 / 152.2 | 1.86× / 1.13× |
| fraud · LogisticRegression | AP ↑ | 0.737544 / 0.737544 / 0.740412 | 154.329 / 174.484 / 117.619 | 1.383 / 2.118 / 0.984 | 207.7 / 205.3 / 202.9 | 0.88× / 0.65× |
| fraud · ExtraTreesClassifier (32 trees) | AP ↑ | 0.785131 / 0.785131 / 0.795105 | 6,194.459 / 1,613.866 / 4,641.522 | 245.486 / 49.142 / 70.856 | 216.5 / 213.0 / 279.2 | 3.84× / 5.00× |
| fraud · HistGradientBoostingClassifier | AP ↑ | 0.722263 / 0.722263 / 0.722263 | 1,288.238 / 1,290.285 / 813.567 | 16.931 / 17.083 / 28.155 | 224.1 / 223.6 / 269.2 | 1.00× / 0.99× |
| har · LogisticRegression | Macro F1 ↑ | 0.954473 / 0.954473 / 0.954675 | 3,070.373 / 713.818 / 322.336 | 8.563 / 1.599 / 0.896 | 152.1 / 144.2 / 167.7 | 4.30× / 5.36× |
| har · ExtraTreesClassifier (32 trees) | Macro F1 ↑ | 0.926774 / 0.926774 / 0.929380 | 568.957 / 299.695 / 335.192 | 13.928 / 5.559 / 7.994 | 155.7 / 155.4 / 200.3 | 1.90× / 2.51× |
| har · HistGradientBoostingClassifier | Macro F1 ↑ | 0.928265 / 0.928265 / 0.927594 | 3,646.009 / 3,066.411 / 2,161.722 | 6.561 / 5.909 / 11.706 | 157.4 / 157.9 / 205.9 | 1.19× / 1.11× |
| cover · LogisticRegression | Accuracy ↑ | 0.723579 / 0.723579 / 0.723458 | 43,951.223 / 10,781.735 / 12,498.316 | 45.858 / 11.092 / 13.193 | 549.1 / 527.4 / 436.2 | 4.08× / 4.13× |
| fashion · RidgeClassifier | Accuracy ↑ | 0.811200 / 0.811200 / 0.811200 | 49,069.022 / 203.410 / 256.329 | 14.598 / 4.139 / 3.936 | 1637.5 / 860.2 / 1293.6 | 241.23× / 3.53× |
| news · MultinomialNB | Macro F1 ↑ | 0.671604 / 0.671604 / 0.671604 | 6.982 / 7.365 / 9.420 | 26.487 / 8.492 / 6.373 | 118.5 / 118.5 / 158.3 | 0.95× / 3.12× |
| imdb · MultinomialNB | Accuracy ↑ | 0.818960 / 0.818960 / 0.818960 | 11.691 / 10.562 / 8.097 | 28.188 / 11.241 / 17.467 | 221.7 / 196.7 / 189.4 | 1.11× / 2.51× |
| movies · Ridge | RMSE ↓ | 0.953641 / 0.953641 / 0.953641 | 122.140 / 118.439 / 39.560 | 0.165 / 0.189 / 0.182 | 72.0 / 74.9 / 131.3 | 1.03× / 0.87× |
| adult · LogisticRegression | ROC AUC ↑ | 0.904374 / 0.904374 / 0.904367 | 128.571 / 66.004 / 41.734 | 1.552 / 0.984 / 0.636 | 145.4 / 137.4 / 160.1 | 1.95× / 1.58× |
| ames · Ridge | Log RMSE ↓ | 0.125223 / 0.125223 / 0.125223 | 7.868 / 7.052 / 1.624 | 0.049 / 0.043 / 0.089 | 70.1 / 69.9 / 126.7 | 1.12× / 1.15× |
| ecg · ExtraTreesClassifier (32 trees) | Macro F1 ↑ | 0.541781 / 0.541781 / 0.558710 | 8.517 / 6.296 / 22.744 | 7.933 / 4.316 / 6.084 | 74.2 / 74.0 / 135.3 | 1.35× / 1.84× |
| energy · Ridge (n=5) | Mean load RMSE ↓ | 4.408387 / 4.408522 / 4.408522 | 0.076 / 0.029 / 0.369 | 0.007 / 0.006 / 0.061 | 62.8 / 63.3 / 119.0 | 2.64× / 1.18× |
| thyroid · IsolationForest (64 trees) (n=3) | AP ↑ | 0.307673 / 0.307673 / 0.333766 | 1.052 / 0.998 / 43.078 | 3.926 / 1.026 / 6.160 | 63.7 / 63.1 / 128.8 | 1.05× / 3.82× |
| shuttle · IsolationForest (64 trees) (n=3) | AP ↑ | 0.975565 / 0.975565 / 0.970071 | 1.060 / 0.940 / 40.455 | 24.832 / 6.023 / 22.699 | 69.5 / 69.7 / 134.0 | 1.13× / 4.10× |
| veterans · LogisticRegression (n=5) | C-index ↑ | 0.713522 / 0.713522 / 0.713522 | 2.882 / 3.221 / 3.816 | 0.008 / 0.006 / 0.080 | 66.5 / 66.9 / 120.6 | 0.95× / 1.25× |
| electricity · GaussianNB raw | Accuracy ↑ | 0.724883 / 0.724883 / 0.724883 | 293.941 / 252.010 / 5,903.495 | 70.711 / 60.658 / 2,573.409 | 66.4 / 66.6 / 111.4 | 1.17× / 1.17× |
| electricity · GaussianNB history | Accuracy ↑ | 0.899102 / 0.899102 / 0.899102 | 259.535 / 250.227 / 7,451.354 | 60.000 / 57.203 / 3,245.073 | 64.4 / 65.2 / 108.5 | 1.04× / 1.05× |
| digits · KMeans (n=3) | ARI ↑ | 0.506851 / 0.506851 / 0.506851 | 9.774 / 4.404 / 3.148 | 0.349 / 0.173 / 0.174 | 65.5 / 65.6 / 129.6 | 2.17× / 2.07× |
| mnist · KMeans pixels | ARI ↑ | 0.403808 / 0.403808 / 0.403808 | 10,862.766 / 740.534 / 919.871 | 41.819 / 12.955 / 4.471 | 873.3 / 876.8 / 911.5 | 14.67× / 3.23× |
| mnist · KMeans PCA32 | ARI ↑ | 0.399322 / 0.399322 / 0.399322 | 195.315 / 107.643 / 69.002 | 0.924 / 0.575 / 0.417 | 99.1 / 98.4 / 160.5 | 1.81× / 1.61× |
| cifar · RidgeClassifier | Accuracy ↑ | 0.407100 / 0.407100 / 0.407100 | 2,218.901 / 21.554 / 40.032 | 2.711 / 1.344 / 1.104 | 396.6 / 245.9 / 367.3 | 102.95× / 2.02× |
| esc · RidgeClassifier (n=5) | Accuracy ↑ | 0.279500 / 0.279500 / 0.279500 | 23.774 / 0.831 / 1.869 | 0.198 / 0.070 / 0.149 | 71.2 / 67.8 / 126.4 | 30.55× / 3.07× |
| mol · ExtraTreesClassifier (32 trees) | ROC AUC ↑ | 0.764042 / 0.764042 / 0.757127 | 3,943.955 / 829.162 / 1,225.253 | 23.191 / 5.776 / 12.032 | 137.6 / 137.4 / 177.2 | 4.76× / 4.02× |
| arxiv · RidgeClassifier | Accuracy ↑ | 0.468695 / 0.468695 / 0.468695 | 3,129.403 / 61.615 / 90.715 | 67.550 / 15.802 / 13.024 | 532.5 / 324.0 / 524.8 | 50.79× / 4.27× |
| beir · TfidfTransformer | NDCG@10 ↑ | 0.628553 / 0.628553 / 0.628553 | 12.300 / 11.431 / 9.821 | 131.062 / 128.710 / 131.856 | 148.6 / 148.5 / 183.0 | 1.08× / 1.02× |
| credit · LogisticRegression | ROC AUC ↑ | 0.737887 / 0.737887 / 0.737893 | 220.870 / 158.474 / 143.520 | 4.740 / 2.478 / 1.509 | 209.1 / 206.0 / 203.6 | 1.39× / 1.91× |
| ieee · LogisticRegression | ROC AUC ↑ | 0.768767 / 0.768767 / 0.770620 | 4,216.116 / 2,510.739 / 1,350.171 | 12.716 / 23.345 / 2.620 | 402.2 / 377.0 / 299.3 | 1.68× / 0.54× |
| porto · LogisticRegression | GINI ↑ | 0.251322 / 0.251322 / 0.251319 | 503.956 / 254.999 / 168.741 | 6.354 / 4.037 / 3.413 | 605.5 / 558.2 / 399.4 | 1.98× / 1.57× |
| santander · LogisticRegression | ROC AUC ↑ | 0.859873 / 0.859873 / 0.859862 | 429.138 / 126.174 / 70.707 | 8.985 / 3.453 / 2.294 | 676.2 / 626.4 / 438.5 | 3.40× / 2.60× |
| olist · LogisticRegression | AP ↑ | 0.131817 / 0.131817 / 0.131604 | 31.581 / 21.836 / 17.857 | 0.261 / 0.164 / 0.196 | 110.5 / 111.1 / 143.1 | 1.45× / 1.59× |
| rossmann · Ridge | RMSPE ↓ | 0.187606 / 0.187606 / 0.187606 | 1,550.887 / 53.027 / 970.112 | 1.154 / 0.898 / 0.370 | 337.8 / 293.9 / 320.9 | 29.25× / 1.29× |
| amazon · Ridge | NDCG@10 ↑ | 0.018625 / 0.018625 / 0.018625 | 2.432 / 2.329 / 5.249 | 0.597 / 0.478 / 0.550 | 85.3 / 85.2 / 135.0 | 1.04× / 1.25× |
| m5 · Ridge | WRMSSE ↓ | 0.749083 / 0.749083 / 0.749083 | 131.497 / 4.226 / 5.177 | 3.722 / 1.755 / 1.281 | 147.6 / 115.3 / 177.6 | 31.11× / 2.12× |
| taxi · Ridge | MAE ↓ | 7.808419 / 7.808419 / 7.808419 | 22,959.997 / 27.923 / 25,420.141 | 7.316 / 5.184 / 1.754 | 445.8 / 341.7 / 407.0 | 822.25× / 1.41× |

## Memory above the start of each phase

MiB, **old Rust / new Rust / Python**. Peak is the largest sampled worker RSS. Increase is the median of each round’s peak minus its own starting RSS. Query starts after fitting, so retained memory can reduce the apparent increase. Short peaks can escape sampling. Online updates and predictions share one replay and have no separate phase measurements.

| Case | Fit peak | Fit increase | Query peak | Query increase |
|---|---:|---:|---:|---:|
| cancer · LogisticRegression | 62.33 / 62.81 / 119.25 | 0.88 / 0.88 / 0.42 | 62.66 / 63.16 / 119.30 | 0.27 / 0.28 / 0.03 |
| cancer · ExtraTreesClassifier (32 trees) | 63.48 / 63.17 / 127.41 | 1.53 / 1.55 / 1.02 | 63.89 / 63.38 / 127.53 | 0.17 / 0.09 / 0.03 |
| cancer · HistGradientBoostingClassifier | 62.52 / 62.62 / 127.19 | 1.03 / 1.09 / 0.92 | 62.75 / 62.83 / 127.22 | 0.11 / 0.08 / 0.03 |
| concrete · Ridge | 62.59 / 62.44 / 118.84 | 0.52 / 0.50 / 0.12 | 62.88 / 62.73 / 118.91 | 0.19 / 0.20 / 0.03 |
| concrete · ExtraTreesRegressor (32 trees) | 65.56 / 65.56 / 130.55 | 3.50 / 3.92 / 4.20 | 66.20 / 66.31 / 130.72 | 0.17 / 0.11 / 0.03 |
| concrete · HistGradientBoostingRegressor | 62.52 / 62.72 / 127.67 | 0.89 / 1.02 / 1.16 | 62.77 / 62.91 / 127.70 | 0.08 / 0.05 / 0.03 |
| bike · Ridge | 64.39 / 64.27 / 119.06 | 1.81 / 1.94 / 0.17 | 64.66 / 64.56 / 119.19 | 0.16 / 0.19 / 0.09 |
| bike · Ridge calendar | 80.95 / 80.94 / 136.41 | 9.44 / 9.45 / 8.28 | 83.22 / 83.22 / 136.53 | 2.16 / 2.19 / 0.09 |
| bike · ExtraTreesRegressor (32 trees) | 80.44 / 80.02 / 155.58 | 18.06 / 17.25 / 29.25 | 86.73 / 89.25 / 178.95 | 0.20 / 0.22 / 0.09 |
| bike · HistGradientBoostingRegressor | 64.77 / 65.72 / 128.06 | 2.22 / 2.31 / 1.22 | 66.06 / 67.12 / 128.64 | 0.17 / 0.17 / 0.06 |
| housing · Ridge | 66.75 / 66.70 / 122.03 | 3.09 / 2.91 / 1.91 | 68.94 / 67.28 / 122.14 | 0.31 / 0.34 / 0.08 |
| housing · ExtraTreesRegressor (32 trees) | 85.11 / 84.08 / 169.08 | 21.34 / 20.59 / 40.19 | 97.72 / 98.14 / 188.89 | 0.17 / 0.66 / 0.06 |
| housing · HistGradientBoostingRegressor | 67.47 / 67.69 / 130.34 | 3.61 / 3.73 / 1.23 | 69.59 / 70.48 / 130.39 | 0.16 / 0.11 / 0.03 |
| bank · LogisticRegression | 95.89 / 96.47 / 138.59 | 16.34 / 17.02 / 2.39 | 99.59 / 101.06 / 138.62 | 3.64 / 3.69 / 0.03 |
| bank · ExtraTreesClassifier (32 trees) | 105.73 / 103.64 / 168.11 | 26.19 / 23.72 / 24.19 | 113.89 / 112.97 / 169.97 | 3.64 / 3.66 / 0.03 |
| bank · HistGradientBoostingClassifier | 99.03 / 98.86 / 150.83 | 19.70 / 19.66 / 6.53 | 104.31 / 104.05 / 152.23 | 3.61 / 3.59 / 0.03 |
| fraud · LogisticRegression | 192.84 / 193.09 / 200.70 | 62.58 / 62.33 / 13.42 | 207.73 / 205.30 / 202.94 | 13.23 / 4.23 / 0.03 |
| fraud · ExtraTreesClassifier (32 trees) | 203.16 / 195.98 / 267.56 | 72.84 / 65.80 / 72.56 | 216.55 / 212.95 / 279.23 | 13.23 / 13.25 / 6.58 |
| fraud · HistGradientBoostingClassifier | 207.42 / 209.39 / 268.97 | 77.17 / 79.02 / 73.48 | 224.06 / 223.58 / 269.19 | 13.20 / 13.19 / 0.03 |
| har · LogisticRegression | 139.06 / 139.31 / 166.86 | 33.39 / 33.41 / 4.34 | 152.09 / 144.25 / 167.67 | 12.97 / 4.73 / 0.08 |
| har · ExtraTreesClassifier (32 trees) | 141.98 / 142.25 / 193.45 | 36.55 / 36.39 / 22.53 | 155.73 / 155.38 / 200.30 | 12.81 / 12.83 / 6.38 |
| har · HistGradientBoostingClassifier | 144.31 / 144.69 / 194.44 | 38.52 / 39.03 / 23.28 | 157.42 / 157.94 / 205.94 | 12.84 / 12.80 / 0.08 |
| cover · LogisticRegression | 518.52 / 516.72 / 423.36 | 210.64 / 208.73 / 58.31 | 549.11 / 527.38 / 436.19 | 102.50 / 10.58 / 12.81 |
| fashion · RidgeClassifier | 1578.97 / 859.86 / 1292.58 | 1097.89 / 378.19 / 754.67 | 1637.55 / 860.17 / 1293.56 | 60.06 / 0.23 / 0.05 |
| news · MultinomialNB | 112.50 / 112.50 / 155.56 | 31.47 / 31.52 / 27.92 | 118.52 / 118.55 / 158.31 | 5.95 / 5.98 / 2.75 |
| imdb · MultinomialNB | 220.44 / 194.89 / 188.69 | 81.12 / 55.69 / 2.94 | 221.66 / 196.72 / 189.44 | 0.25 / 0.30 / 0.75 |
| movies · Ridge | 71.84 / 72.64 / 128.36 | 7.11 / 7.77 / 7.84 | 72.03 / 74.88 / 131.27 | 0.11 / 0.30 / 0.03 |
| adult · LogisticRegression | 131.67 / 131.17 / 159.98 | 28.78 / 29.02 / 0.70 | 145.36 / 137.41 / 160.06 | 13.61 / 4.91 / 0.03 |
| ames · Ridge | 69.89 / 69.48 / 126.66 | 4.95 / 4.61 / 5.16 | 70.14 / 69.92 / 126.72 | 0.16 / 0.19 / 0.03 |
| ecg · ExtraTreesClassifier (32 trees) | 68.98 / 68.83 / 132.86 | 2.09 / 2.12 / 1.34 | 74.20 / 74.02 / 135.34 | 5.00 / 5.02 / 2.45 |
| energy · Ridge fold1 | 62.48 / 62.34 / 118.81 | 0.70 / 0.80 / 0.16 | 62.69 / 62.59 / 118.88 | 0.12 / 0.17 / 0.03 |
| energy · Ridge fold2 | 62.16 / 63.08 / 118.92 | 0.70 / 0.84 / 0.20 | 62.39 / 63.34 / 118.98 | 0.14 / 0.19 / 0.03 |
| energy · Ridge fold3 | 62.50 / 62.64 / 118.80 | 0.72 / 0.80 / 0.16 | 62.73 / 62.92 / 118.86 | 0.16 / 0.20 / 0.03 |
| energy · Ridge fold4 | 62.45 / 62.50 / 118.33 | 0.69 / 0.84 / 0.16 | 62.66 / 62.77 / 118.41 | 0.12 / 0.17 / 0.03 |
| energy · Ridge fold5 | 62.55 / 62.52 / 118.92 | 0.70 / 0.78 / 0.17 | 62.75 / 62.75 / 119.00 | 0.12 / 0.16 / 0.05 |
| thyroid · IsolationForest (64 trees) seed42 | 62.69 / 62.78 / 128.59 | 0.97 / 1.02 / 1.64 | 62.91 / 63.14 / 128.78 | 0.16 / 0.14 / 0.12 |
| thyroid · IsolationForest (64 trees) seed43 | 62.66 / 62.67 / 128.42 | 1.03 / 0.73 / 1.72 | 62.89 / 62.91 / 128.59 | 0.16 / 0.16 / 0.12 |
| thyroid · IsolationForest (64 trees) seed44 | 63.52 / 62.59 / 128.38 | 1.03 / 1.05 / 1.64 | 63.72 / 62.81 / 128.56 | 0.14 / 0.14 / 0.12 |
| shuttle · IsolationForest (64 trees) seed42 | 68.50 / 68.31 / 133.27 | 3.52 / 3.52 / 3.97 | 69.48 / 69.30 / 133.95 | 0.91 / 0.91 / 0.08 |
| shuttle · IsolationForest (64 trees) seed43 | 68.31 / 68.66 / 133.44 | 3.47 / 3.52 / 3.83 | 69.28 / 69.66 / 133.67 | 0.91 / 0.92 / 0.05 |
| shuttle · IsolationForest (64 trees) seed44 | 68.33 / 68.67 / 133.55 | 3.45 / 3.52 / 4.41 | 69.22 / 69.58 / 134.05 | 0.83 / 0.83 / 0.11 |
| veterans · LogisticRegression fold1 | 64.95 / 65.30 / 119.33 | 2.30 / 2.19 / 0.44 | 65.20 / 66.61 / 119.53 | 0.16 / 0.11 / 0.03 |
| veterans · LogisticRegression fold2 | 65.08 / 65.66 / 119.45 | 1.53 / 2.48 / 0.47 | 65.47 / 65.84 / 119.50 | 0.14 / 0.11 / 0.05 |
| veterans · LogisticRegression fold3 | 65.20 / 65.56 / 120.50 | 1.80 / 2.34 / 0.61 | 66.53 / 66.88 / 120.64 | 0.16 / 0.11 / 0.05 |
| veterans · LogisticRegression fold4 | 64.67 / 65.19 / 119.69 | 2.23 / 2.39 / 0.45 | 65.80 / 65.38 / 119.72 | 0.14 / 0.11 / 0.03 |
| veterans · LogisticRegression fold5 | 64.69 / 65.30 / 119.72 | 2.12 / 2.47 / 0.81 | 66.33 / 66.84 / 119.75 | 0.14 / 0.12 / 0.03 |
| digits · KMeans seed42 | 64.89 / 65.19 / 129.50 | 1.72 / 1.81 / 1.34 | 65.16 / 65.42 / 129.56 | 0.19 / 0.16 / 0.03 |
| digits · KMeans seed43 | 64.95 / 65.25 / 129.08 | 1.70 / 1.78 / 1.33 | 65.23 / 65.52 / 129.16 | 0.19 / 0.17 / 0.03 |
| digits · KMeans seed44 | 65.22 / 65.38 / 129.31 | 1.70 / 1.81 / 1.30 | 65.50 / 65.61 / 129.38 | 0.19 / 0.16 / 0.03 |
| mnist · KMeans pixels | 843.41 / 816.52 / 911.36 | 362.30 / 335.73 / 364.48 | 873.30 / 876.75 / 911.48 | 120.27 / 60.12 / 0.03 |
| mnist · KMeans PCA32 | 96.25 / 95.62 / 159.62 | 17.09 / 17.00 / 15.06 | 99.08 / 98.42 / 160.50 | 2.75 / 2.72 / 0.03 |
| cifar · RidgeClassifier | 381.69 / 230.95 / 367.23 | 231.41 / 80.61 / 160.56 | 396.64 / 245.94 / 367.31 | 14.89 / 14.92 / 0.08 |
| esc · RidgeClassifier fold1 | 70.56 / 66.89 / 124.98 | 7.09 / 3.39 / 4.75 | 70.83 / 67.20 / 125.09 | 0.22 / 0.23 / 0.08 |
| esc · RidgeClassifier fold2 | 70.94 / 67.14 / 125.30 | 7.11 / 3.47 / 4.72 | 71.22 / 67.44 / 125.38 | 0.22 / 0.22 / 0.06 |
| esc · RidgeClassifier fold3 | 70.45 / 67.38 / 124.95 | 7.09 / 3.70 / 4.77 | 70.73 / 67.81 / 125.03 | 0.22 / 0.36 / 0.06 |
| esc · RidgeClassifier fold4 | 70.55 / 66.97 / 125.59 | 7.08 / 3.50 / 4.70 | 70.83 / 67.27 / 125.72 | 0.22 / 0.22 / 0.08 |
| esc · RidgeClassifier fold5 | 70.56 / 66.91 / 125.66 | 7.08 / 3.44 / 4.73 | 70.84 / 67.20 / 126.39 | 0.22 / 0.22 / 0.06 |
| mol · ExtraTreesClassifier (32 trees) | 132.02 / 131.14 / 174.45 | 36.55 / 34.77 / 19.95 | 137.58 / 137.41 / 177.20 | 3.98 / 3.97 / 1.39 |
| arxiv · RidgeClassifier | 528.61 / 321.36 / 524.23 | 329.33 / 121.52 / 267.95 | 532.55 / 324.02 / 524.84 | 0.22 / 0.22 / 0.06 |
| beir · TfidfTransformer | 91.30 / 92.61 / 128.36 | 22.06 / 23.42 / 12.03 | 148.62 / 148.47 / 183.05 | 54.75 / 54.94 / 54.66 |
| credit · LogisticRegression | 194.73 / 197.05 / 203.52 | 63.75 / 66.06 / 15.78 | 209.08 / 206.02 / 203.56 | 14.28 / 5.11 / 0.03 |
| ieee · LogisticRegression | 369.53 / 370.67 / 295.61 | 142.72 / 143.34 / 11.81 | 402.22 / 376.98 / 299.31 | 32.64 / 6.23 / 3.67 |
| porto · LogisticRegression | 551.58 / 551.92 / 397.06 | 224.05 / 224.23 / 12.17 | 605.48 / 558.16 / 399.41 | 53.83 / 6.16 / 2.33 |
| santander · LogisticRegression | 611.77 / 621.66 / 435.67 | 254.16 / 251.95 / 9.58 | 676.22 / 626.42 / 438.48 | 61.36 / 4.70 / 0.08 |
| olist · LogisticRegression | 107.72 / 108.28 / 143.06 | 23.17 / 23.38 / 2.09 | 110.48 / 111.11 / 143.12 | 2.70 / 2.75 / 0.05 |
| rossmann · Ridge | 327.88 / 285.00 / 320.77 | 179.00 / 136.19 / 114.94 | 337.78 / 293.86 / 320.86 | 9.83 / 8.77 / 0.05 |
| amazon · Ridge | 79.91 / 79.72 / 134.52 | 6.98 / 6.97 / 5.59 | 85.33 / 85.20 / 135.03 | 5.33 / 5.36 / 0.48 |
| m5 · Ridge | 147.31 / 115.03 / 171.00 | 53.44 / 20.69 / 19.81 | 147.61 / 115.27 / 177.59 | 0.19 / 0.16 / 6.56 |
| taxi · Ridge | 434.72 / 330.67 / 406.94 | 242.95 / 138.70 / 157.84 | 445.77 / 341.73 / 407.02 | 10.95 / 10.98 / 0.03 |

## Worker CPU time

Process CPU time across all worker threads during the same calls, excluding warm-up. The main table uses elapsed time.

The CPU clock brackets the elapsed interval. Its reported resolution is 1 µs. Very short calls can include appreciable clock overhead. CPU time can exceed elapsed time.

How often did new Rust use less time on the 69 batch cases? Both requires lower elapsed and CPU time on the same case. Ties count for neither clock. Joint wins above use elapsed time.

| Reference | Phase | Lower elapsed | Lower CPU | Both |
|---|---|---:|---:|---:|
| scikit-learn | Fit | 45 | 45 | 45 |
| scikit-learn | Response | 49 | 50 | 49 |
| Old Rust | Fit | 59 | 60 | 59 |
| Old Rust | Response | 57 | 59 | 56 |

CPU times in milliseconds, **old Rust / new Rust / Python**.

| Case | Fit CPU ms | Response CPU ms |
|---|---:|---:|
| cancer · LogisticRegression | 0.295 / 0.257 / 1.365 | 0.009 / 0.025 / 0.090 |
| cancer · ExtraTreesClassifier (32 trees) | 4.994 / 1.849 / 14.466 | 0.272 / 0.086 / 0.879 |
| cancer · HistGradientBoostingClassifier | 3.905 / 3.494 / 9.430 | 0.058 / 0.055 / 0.172 |
| concrete · Ridge | 0.034 / 0.043 / 0.509 | 0.026 / 0.011 / 0.093 |
| concrete · ExtraTreesRegressor (32 trees) | 25.713 / 25.538 / 32.797 | 1.272 / 0.245 / 1.504 |
| concrete · HistGradientBoostingRegressor | 4.280 / 3.239 / 10.409 | 0.191 / 0.219 / 0.415 |
| bike · Ridge | 0.319 / 0.303 / 0.863 | 0.026 / 0.021 / 0.079 |
| bike · Ridge calendar | 4.465 / 4.815 / 1.914 | 0.107 / 0.124 / 0.105 |
| bike · ExtraTreesRegressor (32 trees) | 247.241 / 331.591 / 212.871 | 17.351 / 5.474 / 6.785 |
| bike · HistGradientBoostingRegressor | 74.045 / 41.213 / 47.230 | 0.697 / 0.508 / 2.739 |
| housing · Ridge | 1.356 / 0.991 / 1.324 | 0.081 / 0.064 / 0.146 |
| housing · ExtraTreesRegressor (32 trees) | 1,015.091 / 922.188 / 720.481 | 50.118 / 13.253 / 31.151 |
| housing · HistGradientBoostingRegressor | 112.672 / 63.051 / 60.935 | 1.458 / 1.688 / 6.012 |
| bank · LogisticRegression | 22.147 / 16.194 / 16.328 | 0.408 / 0.257 / 0.482 |
| bank · ExtraTreesClassifier (32 trees) | 1,929.310 / 609.880 / 556.989 | 57.171 / 13.206 / 23.117 |
| bank · HistGradientBoostingClassifier | 601.218 / 325.557 / 354.416 | 2.405 / 2.108 / 12.753 |
| fraud · LogisticRegression | 152.156 / 165.033 / 115.643 | 1.403 / 1.814 / 1.001 |
| fraud · ExtraTreesClassifier (32 trees) | 6,117.010 / 1,599.017 / 4,458.718 | 240.755 / 49.126 / 70.827 |
| fraud · HistGradientBoostingClassifier | 1,281.655 / 1,279.971 / 807.201 | 16.917 / 17.097 / 28.123 |
| har · LogisticRegression | 3,052.356 / 708.926 / 319.058 | 8.530 / 1.612 / 0.909 |
| har · ExtraTreesClassifier (32 trees) | 558.975 / 297.954 / 332.826 | 13.623 / 5.562 / 8.002 |
| har · HistGradientBoostingClassifier | 3,575.412 / 3,050.511 / 2,151.468 | 6.575 / 5.919 / 11.715 |
| cover · LogisticRegression | 42,511.213 / 10,700.374 / 12,160.801 | 45.538 / 11.131 / 13.015 |
| fashion · RidgeClassifier | 47,706.223 / 199.609 / 249.275 | 14.319 / 4.124 / 3.801 |
| news · MultinomialNB | 6.867 / 7.263 / 9.436 | 26.107 / 8.421 / 6.377 |
| imdb · MultinomialNB | 11.229 / 10.195 / 7.879 | 26.283 / 11.081 / 16.669 |
| movies · Ridge | 118.834 / 114.692 / 37.087 | 0.178 / 0.194 / 0.161 |
| adult · LogisticRegression | 124.506 / 62.414 / 41.678 | 1.496 / 1.014 / 0.650 |
| ames · Ridge | 7.792 / 7.002 / 1.638 | 0.060 / 0.054 / 0.099 |
| ecg · ExtraTreesClassifier (32 trees) | 8.518 / 6.196 / 22.336 | 7.950 / 4.287 / 6.027 |
| energy · Ridge fold1 | 0.075 / 0.052 / 0.383 | 0.015 / 0.007 / 0.073 |
| energy · Ridge fold2 | 0.086 / 0.041 / 0.455 | 0.018 / 0.018 / 0.071 |
| energy · Ridge fold3 | 0.086 / 0.040 / 0.368 | 0.015 / 0.013 / 0.059 |
| energy · Ridge fold4 | 0.099 / 0.042 / 0.318 | 0.012 / 0.024 / 0.071 |
| energy · Ridge fold5 | 0.098 / 0.064 / 0.428 | 0.020 / 0.007 / 0.059 |
| thyroid · IsolationForest (64 trees) seed42 | 0.948 / 1.048 / 42.446 | 3.869 / 1.070 / 6.120 |
| thyroid · IsolationForest (64 trees) seed43 | 1.066 / 1.002 / 42.719 | 3.941 / 0.998 / 6.405 |
| thyroid · IsolationForest (64 trees) seed44 | 1.070 / 1.013 / 38.035 | 3.933 / 1.038 / 5.933 |
| shuttle · IsolationForest (64 trees) seed42 | 1.073 / 0.957 / 39.345 | 24.762 / 5.202 / 22.451 |
| shuttle · IsolationForest (64 trees) seed43 | 1.315 / 0.920 / 40.307 | 25.287 / 6.375 / 22.004 |
| shuttle · IsolationForest (64 trees) seed44 | 1.062 / 1.018 / 42.790 | 24.502 / 5.998 / 24.276 |
| veterans · LogisticRegression fold1 | 2.510 / 2.688 / 3.913 | 0.016 / 0.018 / 0.153 |
| veterans · LogisticRegression fold2 | 3.948 / 3.205 / 3.807 | 0.025 / 0.024 / 0.093 |
| veterans · LogisticRegression fold3 | 3.112 / 3.361 / 3.875 | 0.017 / 0.009 / 0.160 |
| veterans · LogisticRegression fold4 | 2.905 / 2.813 / 3.530 | 0.019 / 0.015 / 0.091 |
| veterans · LogisticRegression fold5 | 2.820 / 3.252 / 3.211 | 0.014 / 0.015 / 0.085 |
| digits · KMeans seed42 | 10.361 / 4.800 / 3.427 | 0.361 / 0.185 / 0.164 |
| digits · KMeans seed43 | 6.574 / 3.358 / 2.197 | 0.360 / 0.175 / 0.185 |
| digits · KMeans seed44 | 9.959 / 4.625 / 3.157 | 0.374 / 0.185 / 0.213 |
| mnist · KMeans pixels | 10,628.727 / 735.478 / 907.118 | 41.695 / 12.848 / 4.407 |
| mnist · KMeans PCA32 | 194.853 / 107.203 / 68.355 | 0.936 / 0.605 / 0.428 |
| cifar · RidgeClassifier | 2,197.814 / 21.245 / 39.584 | 2.717 / 1.322 / 1.117 |
| esc · RidgeClassifier fold1 | 23.771 / 0.748 / 1.810 | 0.207 / 0.069 / 0.290 |
| esc · RidgeClassifier fold2 | 25.186 / 0.843 / 1.871 | 0.285 / 0.080 / 0.129 |
| esc · RidgeClassifier fold3 | 22.483 / 0.891 / 1.728 | 0.192 / 0.085 / 0.146 |
| esc · RidgeClassifier fold4 | 26.604 / 0.847 / 1.894 | 0.211 / 0.075 / 0.163 |
| esc · RidgeClassifier fold5 | 22.010 / 0.833 / 2.764 | 0.192 / 0.082 / 0.162 |
| mol · ExtraTreesClassifier (32 trees) | 3,873.916 / 804.408 / 1,096.833 | 22.700 / 5.659 / 9.803 |
| arxiv · RidgeClassifier | 2,754.729 / 55.165 / 90.137 | 34.498 / 13.225 / 12.983 |
| beir · TfidfTransformer | 12.300 / 11.411 / 9.669 | 130.391 / 127.454 / 128.925 |
| credit · LogisticRegression | 213.344 / 151.921 / 142.345 | 2.790 / 1.744 / 1.445 |
| ieee · LogisticRegression | 2,624.233 / 1,785.771 / 1,302.296 | 5.626 / 3.647 / 2.585 |
| porto · LogisticRegression | 490.543 / 249.055 / 165.945 | 6.296 / 4.114 / 3.242 |
| santander · LogisticRegression | 417.069 / 126.052 / 69.967 | 8.756 / 3.599 / 2.292 |
| olist · LogisticRegression | 31.380 / 21.892 / 17.781 | 0.279 / 0.176 / 0.208 |
| rossmann · Ridge | 1,535.362 / 52.461 / 962.149 | 1.166 / 0.897 / 0.378 |
| amazon · Ridge | 2.437 / 2.349 / 5.258 | 0.608 / 0.477 / 0.558 |
| m5 · Ridge | 130.810 / 4.124 / 5.169 | 3.679 / 1.752 / 1.294 |
| taxi · Ridge | 22,782.236 / 27.905 / 25,254.897 | 7.132 / 5.194 / 1.769 |

The interleaved streams have one CPU measurement for the entire replay.

| Case | Replay CPU ms |
|---|---:|
| electricity · GaussianNB raw | 370.563 / 322.785 / 8,428.693 |
| electricity · GaussianNB history | 325.745 / 315.290 / 10,539.686 |

## Checks and task-specific results

For ECG, adjusted decisions divide each probability by the square root of its class's training count before taking the argmax. This is a scoring diagnostic outside the timed calls. The main table and log loss use the original probabilities.

Isolation Forest: all three engines sampled rows with replacement. Tree draws differ across libraries.

- cancer · LogisticRegression: control 0.500000; max absolute new Rust/Python probability gap 4.885e-15; log_loss 0.077265 / 0.077265 / 0.077265; steps 20 / 20 / 20
- cancer · ExtraTreesClassifier (32 trees): control 0.500000; max absolute new Rust/Python probability gap 0.2734; log_loss 0.099087 / 0.099087 / 0.105562
- cancer · HistGradientBoostingClassifier: control 0.500000; max absolute new Rust/Python probability gap 0.01745; log_loss 0.091247 / 0.091247 / 0.091429
- concrete · Ridge: control 16.053687
- concrete · ExtraTreesRegressor (32 trees): control 16.053687
- concrete · HistGradientBoostingRegressor: control 16.053687
- bike · Ridge: control 174.984601
- bike · Ridge calendar: control 174.984601
- bike · ExtraTreesRegressor (32 trees): control 174.984601
- bike · HistGradientBoostingRegressor: control 174.984601
- housing · Ridge: control 114485.635431
- housing · ExtraTreesRegressor (32 trees): control 114485.635431
- housing · HistGradientBoostingRegressor: control 114485.635431
- bank · LogisticRegression: control 0.116997; max absolute new Rust/Python probability gap 0.000861; log_loss 0.298361 / 0.298361 / 0.298366; steps 12 / 12 / 12
- bank · ExtraTreesClassifier (32 trees): control 0.116997; max absolute new Rust/Python probability gap 0.3501; log_loss 0.290622 / 0.290622 / 0.290746
- bank · HistGradientBoostingClassifier: control 0.116997; max absolute new Rust/Python probability gap 3.152e-09; log_loss 0.283973 / 0.283973 / 0.283973
- fraud · LogisticRegression: control 0.001317; max absolute new Rust/Python probability gap 0.13; log_loss 0.003119 / 0.003119 / 0.003090; steps 18 / 18 / 22
- fraud · ExtraTreesClassifier (32 trees): control 0.001317; max absolute new Rust/Python probability gap 0.1991; log_loss 0.002783 / 0.002783 / 0.002760
- fraud · HistGradientBoostingClassifier: control 0.001317; max absolute new Rust/Python probability gap 8.686e-09; log_loss 0.003272 / 0.003272 / 0.003272
- har · LogisticRegression: control 0.051378; max absolute new Rust/Python probability gap 0.3845; log_loss 0.139629 / 0.139629 / 0.138981; steps 123 / 123 / 111
- har · ExtraTreesClassifier (32 trees): control 0.051378; max absolute new Rust/Python probability gap 0.375; log_loss 0.288470 / 0.288470 / 0.280693
- har · HistGradientBoostingClassifier: control 0.051378; max absolute new Rust/Python probability gap 0.1894; log_loss 0.183955 / 0.183955 / 0.184918
- cover · LogisticRegression: control 0.487604; max absolute new Rust/Python probability gap 0.07381; log_loss 0.631277 / 0.631277 / 0.631170; macro_f1 0.530213 / 0.530213 / 0.531089; steps 188 / 188 / 227
- fashion · RidgeClassifier: max absolute old/new margin difference 1.02e-10
- news · MultinomialNB: max absolute new Rust/Python probability gap 3.343e-13; log_loss 1.134386 / 1.134386 / 1.134386
- imdb · MultinomialNB: max absolute new Rust/Python probability gap 6.317e-14; log_loss 0.421364 / 0.421364 / 0.421364
- movies · Ridge: control 1.033411
- adult · LogisticRegression: max absolute new Rust/Python probability gap 0.007939; log_loss 0.319707 / 0.319707 / 0.319680; brier 0.101864 / 0.101864 / 0.101865; steps 30 / 30 / 33; by_sex {"Male": {"count": 10860, "error": 0.18572744014732964}, "Female": {"count": 5421, "error": 0.07083563918096292}} / {"Male": {"count": 10860, "error": 0.18572744014732964}, "Female": {"count": 5421, "error": 0.07083563918096292}} / {"Male": {"count": 10860, "error": 0.18554327808471455}, "Female": {"count": 5421, "error": 0.07083563918096292}}
- ecg · ExtraTreesClassifier (32 trees): max absolute new Rust/Python probability gap 0.4062; log_loss 0.421581 / 0.421581 / 0.438161; adjusted_macro_f1 0.587368 / 0.587368 / 0.601206; recall [0.9992386752950133, 0.9509433962264151, 0.2441860465116279, 0.2914285714285714, 0.0] / [0.9992386752950133, 0.9509433962264151, 0.2441860465116279, 0.2914285714285714, 0.0] / [0.9984773505900266, 0.9528301886792453, 0.27906976744186046, 0.33714285714285713, 0.0]; adjusted_recall [0.9897221164826798, 0.8874213836477988, 0.5, 0.44, 0.22727272727272727] / [0.9897221164826798, 0.8874213836477988, 0.5, 0.44, 0.22727272727272727] / [0.9870574800152265, 0.8968553459119497, 0.5, 0.5085714285714286, 0.2727272727272727]
- energy · Ridge fold1: max absolute error vs augmented solve 1.28e-13 / 9.31e-13 / 5.18e-12; max absolute old/new prediction difference 1e-12; heating 3.445350 / 3.445350 / 3.445350; cooling 4.076096 / 4.076096 / 4.076096
- energy · Ridge fold2: max absolute error vs augmented solve 1.6e-13 / 9.45e-13 / 3.84e-12; max absolute old/new prediction difference 8.81e-13; heating 3.303579 / 3.303579 / 3.303579; cooling 4.471024 / 4.471024 / 4.471024
- energy · Ridge fold3: max absolute error vs augmented solve 0.0136 / 8.17e-14 / 6.96e-13; max absolute old/new prediction difference 0.0136; heating 1.526798 / 1.527755 / 1.527755; cooling 2.142492 / 2.142892 / 2.142892
- energy · Ridge fold4: max absolute error vs augmented solve 4.8e-14 / 8.53e-14 / 1.28e-13; max absolute old/new prediction difference 1.14e-13; heating 5.903902 / 5.903902 / 5.903902; cooling 5.659563 / 5.659563 / 5.659563
- energy · Ridge fold5: max absolute error vs augmented solve 7.82e-14 / 4.26e-14 / 9.77e-14; max absolute old/new prediction difference 5.68e-14; heating 6.724496 / 6.724496 / 6.724496; cooling 6.830568 / 6.830568 / 6.830568
- thyroid · IsolationForest (64 trees) seed42: control 0.078984
- thyroid · IsolationForest (64 trees) seed43: control 0.081590
- thyroid · IsolationForest (64 trees) seed44: control 0.061026
- shuttle · IsolationForest (64 trees) seed42: control 0.074447
- shuttle · IsolationForest (64 trees) seed43: control 0.076077
- shuttle · IsolationForest (64 trees) seed44: control 0.069253
- veterans · LogisticRegression fold1: steps 8 / 8 / 8; pairs 356 / 356 / 356
- veterans · LogisticRegression fold2: steps 8 / 8 / 8; pairs 356 / 356 / 356
- veterans · LogisticRegression fold3: steps 8 / 8 / 8; pairs 342 / 342 / 342
- veterans · LogisticRegression fold4: steps 8 / 8 / 8; pairs 324 / 324 / 324
- veterans · LogisticRegression fold5: steps 8 / 8 / 8; pairs 328 / 328 / 328
- electricity · GaussianNB raw: control 0.853155; rolling_min 0.510000 / 0.510000 / 0.510000; rolling_last 0.752000 / 0.752000 / 0.752000
- electricity · GaussianNB history: control 0.853155; rolling_min 0.830000 / 0.830000 / 0.830000; rolling_last 0.897000 / 0.897000 / 0.897000
- digits · KMeans seed42: steps 26 / 26 / 26; inertia 71211.5 / 71211.5 / 71211.5
- digits · KMeans seed43: steps 17 / 17 / 17; inertia 71521.8 / 71521.8 / 71521.8
- digits · KMeans seed44: steps 23 / 23 / 23; inertia 71547.6 / 71547.6 / 71547.6
- mnist · KMeans pixels: steps 30 / 30 / 30; inertia 2.36134e+06 / 2.36134e+06 / 2.36134e+06
- mnist · KMeans PCA32: PCA reconstruction MSE 0.016828; shared PCA fit and transforms 684.0 ms (one run); steps 30 / 30 / 30; inertia 1.55048e+06 / 1.55048e+06 / 1.55048e+06
- cifar · RidgeClassifier: max absolute old/new margin difference 2.87e-12
- esc · RidgeClassifier fold1: max absolute old/new margin difference 1.96e-12
- esc · RidgeClassifier fold2: max absolute old/new margin difference 1.71e-12
- esc · RidgeClassifier fold3: max absolute old/new margin difference 1.66e-12
- esc · RidgeClassifier fold4: max absolute old/new margin difference 2.51e-12
- esc · RidgeClassifier fold5: max absolute old/new margin difference 7.52e-12
- mol · ExtraTreesClassifier (32 trees): max absolute new Rust/Python probability gap 0.5312; log_loss 0.125864 / 0.125864 / 0.132560
- arxiv · RidgeClassifier: max absolute old/new margin difference 2.22e-13
- beir · TfidfTransformer: control 0.659629
- credit · LogisticRegression: max absolute new Rust/Python probability gap 0.01354; log_loss 0.251825 / 0.251825 / 0.251824; steps 20 / 20 / 21
- ieee · LogisticRegression: max absolute new Rust/Python probability gap 0.05866; log_loss 0.132355 / 0.132355 / 0.131985; steps 108 / 108 / 100
- porto · LogisticRegression: max absolute new Rust/Python probability gap 0.002789; log_loss 0.152748 / 0.152748 / 0.152748; steps 14 / 14 / 14
- santander · LogisticRegression: max absolute new Rust/Python probability gap 0.00228; log_loss 0.232775 / 0.232775 / 0.232782; steps 8 / 8 / 8
- olist · LogisticRegression: max absolute new Rust/Python probability gap 0.001735; log_loss 0.293903 / 0.293903 / 0.293903; steps 11 / 11 / 11
- rossmann · Ridge: max absolute error vs sparse solve 1.98e-08 / 1.99e-13 / 2e-08; max absolute old/new prediction difference 1.98e-08; closure_errors 0 / 0 / 0
- amazon · Ridge: control 0.010542
- m5 · Ridge: control 0.869701; max absolute error vs augmented solve 1.76e-11 / 3.02e-10 / 3.02e-10; max absolute old/new prediction difference 3.02e-10
- taxi · Ridge: training pickup-zone median 7.640380 min MAE; pickup zone/hour/weekend median 7.413559 min; max absolute error vs sparse solve 0.000703 / 5.25e-10 / 3.75e-08; max absolute old/new prediction difference 0.000703

## Individual cases and timing ranges

Ranges span all timed calls. The two memory columns are per-phase peaks. The online case uses summed update and prediction time and one shared replay peak. The retrieval case includes indexing and ranking. Unsupervised fits receive no labels.

| Case | Train / query × features | Engine | Score | Fit ms (range) | Response ms (range) | µs/query | Fit MiB | Query MiB |
|---|---|---|---:|---:|---:|---:|---:|---:|
| cancer · LogisticRegression | 455 / 114 × 30 | Old Rust | 0.996032 | 0.291 (0.273–0.310) | 0.008 (0.005–0.011) | 0.072 | 62.3 | 62.7 |
| cancer · LogisticRegression | 455 / 114 × 30 | New Rust | 0.996032 | 0.254 (0.229–0.280) | 0.013 (0.006–0.021) | 0.117 | 62.8 | 63.2 |
| cancer · LogisticRegression | 455 / 114 × 30 | Python | 0.996032 | 1.352 (1.261–1.443) | 0.081 (0.061–0.102) | 0.713 | 119.2 | 119.3 |
| cancer · ExtraTreesClassifier (32 trees) | 455 / 114 × 30 | Old Rust | 0.998512 | 5.051 (4.913–5.190) | 0.261 (0.215–0.306) | 2.285 | 63.5 | 63.9 |
| cancer · ExtraTreesClassifier (32 trees) | 455 / 114 × 30 | New Rust | 0.998512 | 1.840 (1.797–1.882) | 0.085 (0.069–0.102) | 0.749 | 63.2 | 63.4 |
| cancer · ExtraTreesClassifier (32 trees) | 455 / 114 × 30 | Python | 0.997024 | 14.830 (14.025–15.636) | 0.868 (0.821–0.915) | 7.615 | 127.4 | 127.5 |
| cancer · HistGradientBoostingClassifier | 455 / 114 × 30 | Old Rust | 0.996362 | 3.902 (3.834–3.971) | 0.049 (0.036–0.061) | 0.427 | 62.5 | 62.8 |
| cancer · HistGradientBoostingClassifier | 455 / 114 × 30 | New Rust | 0.996362 | 3.502 (3.306–3.699) | 0.046 (0.033–0.059) | 0.405 | 62.6 | 62.8 |
| cancer · HistGradientBoostingClassifier | 455 / 114 × 30 | Python | 0.996362 | 9.468 (9.196–9.739) | 0.162 (0.149–0.176) | 1.425 | 127.2 | 127.2 |
| concrete · Ridge | 824 / 206 × 8 | Old Rust | 9.796411 | 0.031 (0.025–0.038) | 0.007 (0.003–0.012) | 0.035 | 62.6 | 62.9 |
| concrete · Ridge | 824 / 206 × 8 | New Rust | 9.796411 | 0.033 (0.026–0.040) | 0.004 (0.003–0.005) | 0.019 | 62.4 | 62.7 |
| concrete · Ridge | 824 / 206 × 8 | Python | 9.796411 | 0.508 (0.363–0.653) | 0.084 (0.055–0.113) | 0.409 | 118.8 | 118.9 |
| concrete · ExtraTreesRegressor (32 trees) | 824 / 206 × 8 | Old Rust | 5.234042 | 26.230 (25.764–26.696) | 1.268 (1.185–1.351) | 6.154 | 65.6 | 66.2 |
| concrete · ExtraTreesRegressor (32 trees) | 824 / 206 × 8 | New Rust | 5.234042 | 25.609 (25.358–25.861) | 0.238 (0.202–0.273) | 1.153 | 65.6 | 66.3 |
| concrete · ExtraTreesRegressor (32 trees) | 824 / 206 × 8 | Python | 5.424042 | 32.918 (32.892–32.944) | 1.494 (1.386–1.602) | 7.251 | 130.5 | 130.7 |
| concrete · HistGradientBoostingRegressor | 824 / 206 × 8 | Old Rust | 5.477883 | 4.280 (4.146–4.415) | 0.176 (0.132–0.220) | 0.856 | 62.5 | 62.8 |
| concrete · HistGradientBoostingRegressor | 824 / 206 × 8 | New Rust | 5.477883 | 3.262 (3.200–3.323) | 0.208 (0.160–0.255) | 1.008 | 62.7 | 62.9 |
| concrete · HistGradientBoostingRegressor | 824 / 206 × 8 | Python | 5.477883 | 10.425 (10.147–10.703) | 0.404 (0.369–0.439) | 1.962 | 127.7 | 127.7 |
| bike · Ridge | 13,903 / 3,476 × 7 | Old Rust | 168.235735 | 0.306 (0.303–0.309) | 0.019 (0.017–0.022) | 0.006 | 64.4 | 64.7 |
| bike · Ridge | 13,903 / 3,476 × 7 | New Rust | 168.235735 | 0.286 (0.278–0.295) | 0.015 (0.014–0.016) | 0.004 | 64.3 | 64.6 |
| bike · Ridge | 13,903 / 3,476 × 7 | Python | 168.235735 | 0.851 (0.781–0.922) | 0.070 (0.052–0.088) | 0.020 | 119.1 | 119.2 |
| bike · Ridge calendar | 13,903 / 3,476 × 75 | Old Rust | 85.129493 | 4.442 (4.368–4.517) | 0.105 (0.103–0.107) | 0.030 | 81.0 | 83.2 |
| bike · Ridge calendar | 13,903 / 3,476 × 75 | New Rust | 85.129493 | 4.821 (4.726–4.917) | 0.116 (0.111–0.120) | 0.033 | 80.9 | 83.2 |
| bike · Ridge calendar | 13,903 / 3,476 × 75 | Python | 85.129493 | 1.910 (1.803–2.017) | 0.095 (0.081–0.110) | 0.027 | 136.4 | 136.5 |
| bike · ExtraTreesRegressor (32 trees) | 13,903 / 3,476 × 7 | Old Rust | 71.515774 | 249.652 (237.307–261.996) | 17.452 (16.955–17.948) | 5.021 | 80.4 | 86.7 |
| bike · ExtraTreesRegressor (32 trees) | 13,903 / 3,476 × 7 | New Rust | 71.515774 | 898.655 (845.659–951.651) | 9.173 (8.880–9.467) | 2.639 | 80.0 | 89.2 |
| bike · ExtraTreesRegressor (32 trees) | 13,903 / 3,476 × 7 | Python | 71.675632 | 221.108 (214.023–228.193) | 7.223 (6.987–7.460) | 2.078 | 155.6 | 179.0 |
| bike · HistGradientBoostingRegressor | 13,903 / 3,476 × 7 | Old Rust | 74.225283 | 77.018 (74.838–79.198) | 0.806 (0.636–0.976) | 0.232 | 64.8 | 66.1 |
| bike · HistGradientBoostingRegressor | 13,903 / 3,476 × 7 | New Rust | 74.225283 | 42.721 (41.794–43.649) | 0.506 (0.453–0.559) | 0.145 | 65.7 | 67.1 |
| bike · HistGradientBoostingRegressor | 13,903 / 3,476 × 7 | Python | 74.225283 | 48.818 (46.474–51.162) | 2.801 (2.790–2.813) | 0.806 | 128.1 | 128.6 |
| housing · Ridge | 16,512 / 4,128 × 13 | Old Rust | 70056.110058 | 1.367 (1.135–1.599) | 0.071 (0.061–0.080) | 0.017 | 66.8 | 68.9 |
| housing · Ridge | 16,512 / 4,128 × 13 | New Rust | 70056.110058 | 1.003 (0.976–1.029) | 0.050 (0.043–0.057) | 0.012 | 66.7 | 67.3 |
| housing · Ridge | 16,512 / 4,128 × 13 | Python | 70056.110058 | 1.310 (1.195–1.426) | 0.131 (0.114–0.149) | 0.032 | 122.0 | 122.1 |
| housing · ExtraTreesRegressor (32 trees) | 16,512 / 4,128 × 13 | Old Rust | 56490.403819 | 1,057.673 (1,044.491–1,070.856) | 54.344 (52.724–55.963) | 13.165 | 85.1 | 97.7 |
| housing · ExtraTreesRegressor (32 trees) | 16,512 / 4,128 × 13 | New Rust | 56490.403819 | 964.417 (960.231–968.602) | 14.229 (13.943–14.516) | 3.447 | 84.1 | 98.1 |
| housing · ExtraTreesRegressor (32 trees) | 16,512 / 4,128 × 13 | Python | 55111.230519 | 776.260 (762.015–790.504) | 39.864 (39.578–40.150) | 9.657 | 169.1 | 188.9 |
| housing · HistGradientBoostingRegressor | 16,512 / 4,128 × 13 | Old Rust | 56578.521862 | 115.515 (115.292–115.738) | 1.491 (1.393–1.588) | 0.361 | 67.5 | 69.6 |
| housing · HistGradientBoostingRegressor | 16,512 / 4,128 × 13 | New Rust | 56578.521862 | 65.934 (65.922–65.946) | 1.695 (1.682–1.708) | 0.411 | 67.7 | 70.5 |
| housing · HistGradientBoostingRegressor | 16,512 / 4,128 × 13 | Python | 56578.521866 | 61.902 (61.755–62.050) | 6.014 (6.009–6.020) | 1.457 | 130.3 | 130.4 |
| bank · LogisticRegression | 36,168 / 9,043 × 50 | Old Rust | 0.410906 | 22.207 (21.461–22.954) | 0.437 (0.401–0.473) | 0.048 | 95.9 | 99.6 |
| bank · LogisticRegression | 36,168 / 9,043 × 50 | New Rust | 0.410906 | 16.388 (16.023–16.754) | 0.242 (0.241–0.243) | 0.027 | 96.5 | 101.1 |
| bank · LogisticRegression | 36,168 / 9,043 × 50 | Python | 0.410914 | 17.618 (17.128–18.107) | 0.567 (0.461–0.673) | 0.063 | 138.6 | 138.6 |
| bank · ExtraTreesClassifier (32 trees) | 36,168 / 9,043 × 50 | Old Rust | 0.428640 | 2,003.815 (1,855.418–2,152.211) | 59.952 (57.429–62.476) | 6.630 | 105.7 | 113.9 |
| bank · ExtraTreesClassifier (32 trees) | 36,168 / 9,043 × 50 | New Rust | 0.428640 | 620.075 (601.407–638.743) | 13.971 (13.940–14.003) | 1.545 | 103.6 | 113.0 |
| bank · ExtraTreesClassifier (32 trees) | 36,168 / 9,043 × 50 | Python | 0.429022 | 564.931 (558.448–571.414) | 23.398 (23.122–23.673) | 2.587 | 168.1 | 170.0 |
| bank · HistGradientBoostingClassifier | 36,168 / 9,043 × 50 | Old Rust | 0.460730 | 611.209 (580.919–641.500) | 2.438 (2.339–2.537) | 0.270 | 99.0 | 104.3 |
| bank · HistGradientBoostingClassifier | 36,168 / 9,043 × 50 | New Rust | 0.460730 | 327.731 (324.340–331.123) | 2.156 (1.877–2.436) | 0.238 | 98.9 | 104.0 |
| bank · HistGradientBoostingClassifier | 36,168 / 9,043 × 50 | Python | 0.460730 | 367.173 (355.235–379.111) | 12.989 (12.953–13.025) | 1.436 | 150.8 | 152.2 |
| fraud · LogisticRegression | 227,845 / 56,962 × 30 | Old Rust | 0.737544 | 154.329 (151.194–157.463) | 1.383 (1.352–1.413) | 0.024 | 192.8 | 207.7 |
| fraud · LogisticRegression | 227,845 / 56,962 × 30 | New Rust | 0.737544 | 174.484 (161.800–187.168) | 2.118 (2.109–2.127) | 0.037 | 193.1 | 205.3 |
| fraud · LogisticRegression | 227,845 / 56,962 × 30 | Python | 0.740412 | 117.619 (99.372–135.867) | 0.984 (0.964–1.004) | 0.017 | 200.7 | 202.9 |
| fraud · ExtraTreesClassifier (32 trees) | 227,845 / 56,962 × 30 | Old Rust | 0.785131 | 6,194.459 (6,029.203–6,359.714) | 245.486 (243.134–247.837) | 4.310 | 203.2 | 216.5 |
| fraud · ExtraTreesClassifier (32 trees) | 227,845 / 56,962 × 30 | New Rust | 0.785131 | 1,613.866 (1,574.538–1,653.195) | 49.142 (48.599–49.685) | 0.863 | 196.0 | 213.0 |
| fraud · ExtraTreesClassifier (32 trees) | 227,845 / 56,962 × 30 | Python | 0.795105 | 4,641.522 (3,674.762–5,608.282) | 70.856 (70.019–71.692) | 1.244 | 267.6 | 279.2 |
| fraud · HistGradientBoostingClassifier | 227,845 / 56,962 × 30 | Old Rust | 0.722263 | 1,288.238 (1,243.557–1,332.919) | 16.931 (16.635–17.226) | 0.297 | 207.4 | 224.1 |
| fraud · HistGradientBoostingClassifier | 227,845 / 56,962 × 30 | New Rust | 0.722263 | 1,290.285 (1,286.436–1,294.134) | 17.083 (17.048–17.118) | 0.300 | 209.4 | 223.6 |
| fraud · HistGradientBoostingClassifier | 227,845 / 56,962 × 30 | Python | 0.722263 | 813.567 (812.255–814.880) | 28.155 (27.859–28.450) | 0.494 | 269.0 | 269.2 |
| har · LogisticRegression | 7,352 / 2,947 × 561 | Old Rust | 0.954473 | 3,070.373 (3,039.244–3,101.502) | 8.563 (8.488–8.638) | 2.906 | 139.1 | 152.1 |
| har · LogisticRegression | 7,352 / 2,947 × 561 | New Rust | 0.954473 | 713.818 (705.916–721.719) | 1.599 (1.534–1.664) | 0.543 | 139.3 | 144.2 |
| har · LogisticRegression | 7,352 / 2,947 × 561 | Python | 0.954675 | 322.336 (321.075–323.597) | 0.896 (0.882–0.911) | 0.304 | 166.9 | 167.7 |
| har · ExtraTreesClassifier (32 trees) | 7,352 / 2,947 × 561 | Old Rust | 0.926774 | 568.957 (541.628–596.285) | 13.928 (13.592–14.264) | 4.726 | 142.0 | 155.7 |
| har · ExtraTreesClassifier (32 trees) | 7,352 / 2,947 × 561 | New Rust | 0.926774 | 299.695 (296.788–302.602) | 5.559 (5.355–5.763) | 1.886 | 142.2 | 155.4 |
| har · ExtraTreesClassifier (32 trees) | 7,352 / 2,947 × 561 | Python | 0.929380 | 335.192 (328.115–342.268) | 7.994 (7.957–8.031) | 2.713 | 193.5 | 200.3 |
| har · HistGradientBoostingClassifier | 7,352 / 2,947 × 561 | Old Rust | 0.928265 | 3,646.009 (3,580.094–3,711.925) | 6.561 (6.383–6.739) | 2.226 | 144.3 | 157.4 |
| har · HistGradientBoostingClassifier | 7,352 / 2,947 × 561 | New Rust | 0.928265 | 3,066.411 (2,942.280–3,190.542) | 5.909 (5.884–5.935) | 2.005 | 144.7 | 157.9 |
| har · HistGradientBoostingClassifier | 7,352 / 2,947 × 561 | Python | 0.927594 | 2,161.722 (2,088.652–2,234.791) | 11.706 (11.276–12.136) | 3.972 | 194.4 | 205.9 |
| cover · LogisticRegression | 464,809 / 116,203 × 54 | Old Rust | 0.723579 | 43,951.223 (42,296.296–45,606.150) | 45.858 (45.180–46.535) | 0.395 | 518.5 | 549.1 |
| cover · LogisticRegression | 464,809 / 116,203 × 54 | New Rust | 0.723579 | 10,781.735 (10,214.794–11,348.675) | 11.092 (10.569–11.614) | 0.095 | 516.7 | 527.4 |
| cover · LogisticRegression | 464,809 / 116,203 × 54 | Python | 0.723458 | 12,498.316 (11,725.092–13,271.539) | 13.193 (13.026–13.360) | 0.114 | 423.4 | 436.2 |
| fashion · RidgeClassifier | 60,000 / 10,000 × 784 | Old Rust | 0.811200 | 49,069.022 (47,340.163–50,797.880) | 14.598 (14.223–14.974) | 1.460 | 1579.0 | 1637.5 |
| fashion · RidgeClassifier | 60,000 / 10,000 × 784 | New Rust | 0.811200 | 203.410 (198.451–208.369) | 4.139 (4.025–4.253) | 0.414 | 859.9 | 860.2 |
| fashion · RidgeClassifier | 60,000 / 10,000 × 784 | Python | 0.811200 | 256.329 (249.701–262.956) | 3.936 (3.760–4.111) | 0.394 | 1292.6 | 1293.6 |
| news · MultinomialNB | 11,314 / 7,532 × 39,423 | Old Rust | 0.671604 | 6.982 (6.652–7.312) | 26.487 (24.765–28.209) | 3.517 | 112.5 | 118.5 |
| news · MultinomialNB | 11,314 / 7,532 × 39,423 | New Rust | 0.671604 | 7.365 (7.352–7.379) | 8.492 (8.211–8.773) | 1.127 | 112.5 | 118.5 |
| news · MultinomialNB | 11,314 / 7,532 × 39,423 | Python | 0.671604 | 9.420 (9.158–9.682) | 6.373 (6.274–6.472) | 0.846 | 155.6 | 158.3 |
| imdb · MultinomialNB | 25,000 / 25,000 × 44,798 | Old Rust | 0.818960 | 11.691 (11.453–11.930) | 28.188 (27.807–28.569) | 1.128 | 220.4 | 221.7 |
| imdb · MultinomialNB | 25,000 / 25,000 × 44,798 | New Rust | 0.818960 | 10.562 (10.525–10.598) | 11.241 (11.102–11.380) | 0.450 | 194.9 | 196.7 |
| imdb · MultinomialNB | 25,000 / 25,000 × 44,798 | Python | 0.818960 | 8.097 (7.741–8.452) | 17.467 (17.448–17.486) | 0.699 | 188.7 | 189.4 |
| movies · Ridge | 80,000 / 20,000 × 2,593 | Old Rust | 0.953641 | 122.140 (121.602–122.679) | 0.165 (0.159–0.171) | 0.008 | 71.8 | 72.0 |
| movies · Ridge | 80,000 / 20,000 × 2,593 | New Rust | 0.953641 | 118.439 (112.427–124.451) | 0.189 (0.189–0.189) | 0.009 | 72.6 | 74.9 |
| movies · Ridge | 80,000 / 20,000 × 2,593 | Python | 0.953641 | 39.560 (39.212–39.908) | 0.182 (0.177–0.187) | 0.009 | 128.4 | 131.3 |
| adult · LogisticRegression | 32,561 / 16,281 × 108 | Old Rust | 0.904374 | 128.571 (127.782–129.361) | 1.552 (1.540–1.565) | 0.095 | 131.7 | 145.4 |
| adult · LogisticRegression | 32,561 / 16,281 × 108 | New Rust | 0.904374 | 66.004 (65.095–66.912) | 0.984 (0.908–1.059) | 0.060 | 131.2 | 137.4 |
| adult · LogisticRegression | 32,561 / 16,281 × 108 | Python | 0.904367 | 41.734 (40.456–43.012) | 0.636 (0.623–0.649) | 0.039 | 160.0 | 160.1 |
| ames · Ridge | 1,168 / 292 × 301 | Old Rust | 0.125223 | 7.868 (7.760–7.977) | 0.049 (0.045–0.053) | 0.168 | 69.9 | 70.1 |
| ames · Ridge | 1,168 / 292 × 301 | New Rust | 0.125223 | 7.052 (6.908–7.195) | 0.043 (0.041–0.044) | 0.146 | 69.5 | 69.9 |
| ames · Ridge | 1,168 / 292 × 301 | Python | 0.125223 | 1.624 (1.547–1.701) | 0.089 (0.070–0.107) | 0.303 | 126.7 | 126.7 |
| ecg · ExtraTreesClassifier (32 trees) | 500 / 4,500 × 140 | Old Rust | 0.541781 | 8.517 (8.269–8.764) | 7.933 (7.837–8.028) | 1.763 | 69.0 | 74.2 |
| ecg · ExtraTreesClassifier (32 trees) | 500 / 4,500 × 140 | New Rust | 0.541781 | 6.296 (6.261–6.330) | 4.316 (4.228–4.403) | 0.959 | 68.8 | 74.0 |
| ecg · ExtraTreesClassifier (32 trees) | 500 / 4,500 × 140 | Python | 0.558710 | 22.744 (20.944–24.545) | 6.084 (6.016–6.153) | 1.352 | 132.9 | 135.3 |
| energy · Ridge fold1 | 576 / 192 × 8 | Old Rust | 3.760723 | 0.073 (0.066–0.081) | 0.006 (0.003–0.009) | 0.031 | 62.5 | 62.7 |
| energy · Ridge fold1 | 576 / 192 × 8 | New Rust | 3.760723 | 0.040 (0.025–0.055) | 0.005 (0.003–0.007) | 0.025 | 62.3 | 62.6 |
| energy · Ridge fold1 | 576 / 192 × 8 | Python | 3.760723 | 0.369 (0.324–0.415) | 0.064 (0.047–0.081) | 0.332 | 118.8 | 118.9 |
| energy · Ridge fold2 | 576 / 192 × 8 | Old Rust | 3.887301 | 0.076 (0.069–0.082) | 0.006 (0.004–0.008) | 0.031 | 62.2 | 62.4 |
| energy · Ridge fold2 | 576 / 192 × 8 | New Rust | 3.887301 | 0.029 (0.025–0.033) | 0.008 (0.004–0.011) | 0.039 | 63.1 | 63.3 |
| energy · Ridge fold2 | 576 / 192 × 8 | Python | 3.887301 | 0.445 (0.418–0.471) | 0.061 (0.051–0.070) | 0.316 | 118.9 | 119.0 |
| energy · Ridge fold3 | 640 / 128 × 8 | Old Rust | 1.834645 | 0.074 (0.069–0.080) | 0.007 (0.003–0.010) | 0.052 | 62.5 | 62.7 |
| energy · Ridge fold3 | 640 / 128 × 8 | New Rust | 1.835323 | 0.027 (0.025–0.030) | 0.004 (0.003–0.005) | 0.031 | 62.6 | 62.9 |
| energy · Ridge fold3 | 640 / 128 × 8 | Python | 1.835323 | 0.358 (0.295–0.422) | 0.051 (0.041–0.061) | 0.400 | 118.8 | 118.9 |
| energy · Ridge fold4 | 640 / 128 × 8 | Old Rust | 5.781733 | 0.090 (0.087–0.093) | 0.015 (0.003–0.026) | 0.113 | 62.5 | 62.7 |
| energy · Ridge fold4 | 640 / 128 × 8 | New Rust | 5.781733 | 0.029 (0.025–0.033) | 0.015 (0.004–0.025) | 0.115 | 62.5 | 62.8 |
| energy · Ridge fold4 | 640 / 128 × 8 | Python | 5.781733 | 0.309 (0.269–0.350) | 0.063 (0.043–0.083) | 0.492 | 118.3 | 118.4 |
| energy · Ridge fold5 | 640 / 128 × 8 | Old Rust | 6.777532 | 0.085 (0.082–0.088) | 0.007 (0.003–0.011) | 0.054 | 62.5 | 62.8 |
| energy · Ridge fold5 | 640 / 128 × 8 | New Rust | 6.777532 | 0.056 (0.032–0.080) | 0.006 (0.003–0.009) | 0.045 | 62.5 | 62.8 |
| energy · Ridge fold5 | 640 / 128 × 8 | Python | 6.777532 | 0.411 (0.328–0.494) | 0.049 (0.040–0.058) | 0.384 | 118.9 | 119.0 |
| thyroid · IsolationForest (64 trees) seed42 | 5,744 / 1,456 × 6 | Old Rust | 0.285304 | 0.943 (0.939–0.948) | 4.036 (3.989–4.083) | 2.772 | 62.7 | 62.9 |
| thyroid · IsolationForest (64 trees) seed42 | 5,744 / 1,456 × 6 | New Rust | 0.285304 | 1.073 (1.073–1.073) | 1.085 (1.044–1.126) | 0.745 | 62.8 | 63.1 |
| thyroid · IsolationForest (64 trees) seed42 | 5,744 / 1,456 × 6 | Python | 0.331932 | 43.078 (40.586–45.571) | 6.160 (6.119–6.200) | 4.231 | 128.6 | 128.8 |
| thyroid · IsolationForest (64 trees) seed43 | 5,766 / 1,434 × 6 | Old Rust | 0.307204 | 1.065 (1.014–1.117) | 3.926 (3.891–3.960) | 2.738 | 62.7 | 62.9 |
| thyroid · IsolationForest (64 trees) seed43 | 5,766 / 1,434 × 6 | New Rust | 0.307204 | 0.990 (0.956–1.024) | 0.984 (0.973–0.996) | 0.686 | 62.7 | 62.9 |
| thyroid · IsolationForest (64 trees) seed43 | 5,766 / 1,434 × 6 | Python | 0.350106 | 43.272 (41.806–44.737) | 6.498 (6.378–6.618) | 4.531 | 128.4 | 128.6 |
| thyroid · IsolationForest (64 trees) seed44 | 5,758 / 1,442 × 6 | Old Rust | 0.330511 | 1.052 (1.015–1.089) | 3.920 (3.855–3.985) | 2.718 | 63.5 | 63.7 |
| thyroid · IsolationForest (64 trees) seed44 | 5,758 / 1,442 × 6 | New Rust | 0.330511 | 0.998 (0.972–1.024) | 1.026 (1.014–1.038) | 0.712 | 62.6 | 62.8 |
| thyroid · IsolationForest (64 trees) seed44 | 5,758 / 1,442 × 6 | Python | 0.319259 | 38.452 (35.595–41.308) | 6.028 (5.979–6.077) | 4.180 | 128.4 | 128.6 |
| shuttle · IsolationForest (64 trees) seed42 | 39,278 / 9,819 × 9 | Old Rust | 0.977413 | 1.060 (1.019–1.101) | 24.832 (24.592–25.073) | 2.529 | 68.5 | 69.5 |
| shuttle · IsolationForest (64 trees) seed42 | 39,278 / 9,819 × 9 | New Rust | 0.977413 | 0.940 (0.895–0.985) | 5.190 (5.185–5.196) | 0.529 | 68.3 | 69.3 |
| shuttle · IsolationForest (64 trees) seed42 | 39,278 / 9,819 × 9 | Python | 0.984915 | 39.838 (39.374–40.303) | 22.699 (22.333–23.065) | 2.312 | 133.3 | 134.0 |
| shuttle · IsolationForest (64 trees) seed43 | 39,278 / 9,819 × 9 | Old Rust | 0.970213 | 1.358 (1.345–1.371) | 26.227 (25.976–26.478) | 2.671 | 68.3 | 69.3 |
| shuttle · IsolationForest (64 trees) seed43 | 39,278 / 9,819 × 9 | New Rust | 0.970213 | 0.911 (0.862–0.959) | 6.565 (6.213–6.917) | 0.669 | 68.7 | 69.7 |
| shuttle · IsolationForest (64 trees) seed43 | 39,278 / 9,819 × 9 | Python | 0.966294 | 40.455 (40.382–40.528) | 22.214 (21.467–22.961) | 2.262 | 133.4 | 133.7 |
| shuttle · IsolationForest (64 trees) seed44 | 39,278 / 9,819 × 9 | Old Rust | 0.979068 | 1.048 (1.005–1.092) | 24.692 (24.585–24.798) | 2.515 | 68.3 | 69.2 |
| shuttle · IsolationForest (64 trees) seed44 | 39,278 / 9,819 × 9 | New Rust | 0.979068 | 0.998 (0.960–1.037) | 6.023 (5.984–6.061) | 0.613 | 68.7 | 69.6 |
| shuttle · IsolationForest (64 trees) seed44 | 39,278 / 9,819 × 9 | Python | 0.959005 | 43.310 (42.201–44.420) | 24.726 (23.715–25.737) | 2.518 | 133.5 | 134.0 |
| veterans · LogisticRegression fold1 | 11,124 / 28 × 11 | Old Rust | 0.676966 | 2.487 (2.465–2.510) | 0.008 (0.003–0.013) | 0.287 | 65.0 | 65.2 |
| veterans · LogisticRegression fold1 | 11,124 / 28 × 11 | New Rust | 0.676966 | 2.711 (2.684–2.737) | 0.010 (0.004–0.015) | 0.340 | 65.3 | 66.6 |
| veterans · LogisticRegression fold1 | 11,124 / 28 × 11 | Python | 0.676966 | 3.985 (3.601–4.368) | 0.143 (0.099–0.187) | 5.102 | 119.3 | 119.5 |
| veterans · LogisticRegression fold2 | 11,120 / 28 × 11 | Old Rust | 0.699438 | 4.075 (3.815–4.334) | 0.007 (0.004–0.010) | 0.246 | 65.1 | 65.5 |
| veterans · LogisticRegression fold2 | 11,120 / 28 × 11 | New Rust | 0.699438 | 3.221 (3.143–3.298) | 0.010 (0.005–0.014) | 0.344 | 65.7 | 65.8 |
| veterans · LogisticRegression fold2 | 11,120 / 28 × 11 | Python | 0.699438 | 3.816 (3.772–3.861) | 0.076 (0.067–0.085) | 2.718 | 119.5 | 119.5 |
| veterans · LogisticRegression fold3 | 11,242 / 27 × 11 | Old Rust | 0.722222 | 3.209 (2.951–3.467) | 0.008 (0.004–0.012) | 0.299 | 65.2 | 66.5 |
| veterans · LogisticRegression fold3 | 11,242 / 27 × 11 | New Rust | 0.722222 | 3.370 (3.321–3.418) | 0.006 (0.004–0.008) | 0.224 | 65.6 | 66.9 |
| veterans · LogisticRegression fold3 | 11,242 / 27 × 11 | Python | 0.722222 | 4.061 (3.390–4.732) | 0.148 (0.133–0.162) | 5.468 | 120.5 | 120.6 |
| veterans · LogisticRegression fold4 | 11,370 / 27 × 11 | Old Rust | 0.706790 | 2.882 (2.773–2.992) | 0.010 (0.004–0.015) | 0.360 | 64.7 | 65.8 |
| veterans · LogisticRegression fold4 | 11,370 / 27 × 11 | New Rust | 0.706790 | 2.790 (2.785–2.794) | 0.006 (0.003–0.008) | 0.213 | 65.2 | 65.4 |
| veterans · LogisticRegression fold4 | 11,370 / 27 × 11 | Python | 0.706790 | 3.527 (3.120–3.935) | 0.080 (0.068–0.092) | 2.960 | 119.7 | 119.7 |
| veterans · LogisticRegression fold5 | 11,338 / 27 × 11 | Old Rust | 0.762195 | 2.790 (2.688–2.893) | 0.007 (0.005–0.008) | 0.242 | 64.7 | 66.3 |
| veterans · LogisticRegression fold5 | 11,338 / 27 × 11 | New Rust | 0.762195 | 3.615 (3.445–3.786) | 0.005 (0.004–0.007) | 0.193 | 65.3 | 66.8 |
| veterans · LogisticRegression fold5 | 11,338 / 27 × 11 | Python | 0.762195 | 3.255 (3.094–3.416) | 0.076 (0.056–0.096) | 2.823 | 119.7 | 119.8 |
| electricity · GaussianNB raw | 1,000 / 44,312 × 8 | Old Rust | 0.724883 | 293.941 (283.888–303.994) | 70.711 (68.712–72.709) | 1.596 | shared 66.4 | — |
| electricity · GaussianNB raw | 1,000 / 44,312 × 8 | New Rust | 0.724883 | 252.010 (249.579–254.440) | 60.658 (60.039–61.278) | 1.369 | shared 66.6 | — |
| electricity · GaussianNB raw | 1,000 / 44,312 × 8 | Python | 0.724883 | 5,903.495 (5,901.554–5,905.436) | 2,573.409 (2,567.775–2,579.042) | 58.075 | shared 111.4 | — |
| electricity · GaussianNB history | 1,000 / 44,312 × 3 | Old Rust | 0.899102 | 259.535 (255.341–263.729) | 60.000 (58.886–61.115) | 1.354 | shared 64.4 | — |
| electricity · GaussianNB history | 1,000 / 44,312 × 3 | New Rust | 0.899102 | 250.227 (245.358–255.097) | 57.203 (56.092–58.314) | 1.291 | shared 65.2 | — |
| electricity · GaussianNB history | 1,000 / 44,312 × 3 | Python | 0.899102 | 7,451.354 (6,339.589–8,563.120) | 3,245.073 (2,764.456–3,725.690) | 73.232 | shared 108.5 | — |
| digits · KMeans seed42 | 1,797 / 1,797 × 64 | Old Rust | 0.515027 | 9.939 (9.724–10.154) | 0.349 (0.343–0.354) | 0.194 | 64.9 | 65.2 |
| digits · KMeans seed42 | 1,797 / 1,797 × 64 | New Rust | 0.515027 | 4.589 (4.582–4.595) | 0.173 (0.172–0.174) | 0.096 | 65.2 | 65.4 |
| digits · KMeans seed42 | 1,797 / 1,797 × 64 | Python | 0.515027 | 3.428 (3.278–3.578) | 0.156 (0.140–0.173) | 0.087 | 129.5 | 129.6 |
| digits · KMeans seed43 | 1,797 / 1,797 × 64 | Old Rust | 0.472154 | 6.402 (6.394–6.410) | 0.346 (0.338–0.354) | 0.192 | 65.0 | 65.2 |
| digits · KMeans seed43 | 1,797 / 1,797 × 64 | New Rust | 0.472154 | 3.246 (3.050–3.443) | 0.163 (0.162–0.165) | 0.091 | 65.2 | 65.5 |
| digits · KMeans seed43 | 1,797 / 1,797 × 64 | Python | 0.472154 | 2.185 (2.107–2.263) | 0.174 (0.149–0.199) | 0.097 | 129.1 | 129.2 |
| digits · KMeans seed44 | 1,797 / 1,797 × 64 | Old Rust | 0.533373 | 9.774 (9.640–9.908) | 0.364 (0.360–0.368) | 0.202 | 65.2 | 65.5 |
| digits · KMeans seed44 | 1,797 / 1,797 × 64 | New Rust | 0.533373 | 4.404 (4.391–4.418) | 0.176 (0.171–0.180) | 0.098 | 65.4 | 65.6 |
| digits · KMeans seed44 | 1,797 / 1,797 × 64 | Python | 0.533373 | 3.148 (3.070–3.225) | 0.213 (0.155–0.272) | 0.119 | 129.3 | 129.4 |
| mnist · KMeans pixels | 60,000 / 10,000 × 784 | Old Rust | 0.403808 | 10,862.766 (9,532.327–12,193.204) | 41.819 (41.730–41.908) | 4.182 | 843.4 | 873.3 |
| mnist · KMeans pixels | 60,000 / 10,000 × 784 | New Rust | 0.403808 | 740.534 (738.920–742.148) | 12.955 (12.523–13.387) | 1.295 | 816.5 | 876.8 |
| mnist · KMeans pixels | 60,000 / 10,000 × 784 | Python | 0.403808 | 919.871 (891.358–948.385) | 4.471 (4.239–4.704) | 0.447 | 911.4 | 911.5 |
| mnist · KMeans PCA32 | 60,000 / 10,000 × 32 | Old Rust | 0.399322 | 195.315 (188.329–202.302) | 0.924 (0.923–0.926) | 0.092 | 96.2 | 99.1 |
| mnist · KMeans PCA32 | 60,000 / 10,000 × 32 | New Rust | 0.399322 | 107.643 (107.451–107.836) | 0.575 (0.557–0.593) | 0.058 | 95.6 | 98.4 |
| mnist · KMeans PCA32 | 60,000 / 10,000 × 32 | Python | 0.399322 | 69.002 (68.183–69.820) | 0.417 (0.384–0.451) | 0.042 | 159.6 | 160.5 |
| cifar · RidgeClassifier | 50,000 / 10,000 × 192 | Old Rust | 0.407100 | 2,218.901 (2,211.635–2,226.167) | 2.711 (2.618–2.805) | 0.271 | 381.7 | 396.6 |
| cifar · RidgeClassifier | 50,000 / 10,000 × 192 | New Rust | 0.407100 | 21.554 (18.876–24.231) | 1.344 (1.216–1.472) | 0.134 | 231.0 | 245.9 |
| cifar · RidgeClassifier | 50,000 / 10,000 × 192 | Python | 0.407100 | 40.032 (39.513–40.551) | 1.104 (1.062–1.145) | 0.110 | 367.2 | 367.3 |
| esc · RidgeClassifier fold1 | 1,600 / 400 × 128 | Old Rust | 0.270000 | 23.774 (23.733–23.816) | 0.198 (0.195–0.201) | 0.495 | 70.6 | 70.8 |
| esc · RidgeClassifier fold1 | 1,600 / 400 × 128 | New Rust | 0.270000 | 0.737 (0.723–0.751) | 0.060 (0.058–0.063) | 0.151 | 66.9 | 67.2 |
| esc · RidgeClassifier fold1 | 1,600 / 400 × 128 | Python | 0.270000 | 1.802 (1.782–1.822) | 0.289 (0.204–0.374) | 0.722 | 125.0 | 125.1 |
| esc · RidgeClassifier fold2 | 1,598 / 400 × 128 | Old Rust | 0.280000 | 25.394 (24.760–26.028) | 0.304 (0.262–0.346) | 0.760 | 70.9 | 71.2 |
| esc · RidgeClassifier fold2 | 1,598 / 400 × 128 | New Rust | 0.280000 | 0.831 (0.785–0.878) | 0.071 (0.064–0.077) | 0.177 | 67.1 | 67.4 |
| esc · RidgeClassifier fold2 | 1,598 / 400 × 128 | Python | 0.280000 | 1.869 (1.712–2.026) | 0.114 (0.106–0.122) | 0.285 | 125.3 | 125.4 |
| esc · RidgeClassifier fold3 | 1,598 / 400 × 128 | Old Rust | 0.260000 | 22.519 (22.462–22.575) | 0.183 (0.182–0.185) | 0.459 | 70.5 | 70.7 |
| esc · RidgeClassifier fold3 | 1,598 / 400 × 128 | New Rust | 0.260000 | 0.980 (0.912–1.048) | 0.073 (0.062–0.084) | 0.183 | 67.4 | 67.8 |
| esc · RidgeClassifier fold3 | 1,598 / 400 × 128 | Python | 0.260000 | 1.715 (1.577–1.854) | 0.138 (0.113–0.162) | 0.344 | 125.0 | 125.0 |
| esc · RidgeClassifier fold4 | 1,597 / 400 × 128 | Old Rust | 0.292500 | 26.808 (26.733–26.884) | 0.200 (0.196–0.203) | 0.499 | 70.5 | 70.8 |
| esc · RidgeClassifier fold4 | 1,597 / 400 × 128 | New Rust | 0.292500 | 0.834 (0.816–0.852) | 0.065 (0.059–0.071) | 0.162 | 67.0 | 67.3 |
| esc · RidgeClassifier fold4 | 1,597 / 400 × 128 | Python | 0.292500 | 1.877 (1.767–1.986) | 0.161 (0.128–0.193) | 0.402 | 125.6 | 125.7 |
| esc · RidgeClassifier fold5 | 1,598 / 400 × 128 | Old Rust | 0.295000 | 22.013 (21.976–22.051) | 0.183 (0.182–0.184) | 0.459 | 70.6 | 70.8 |
| esc · RidgeClassifier fold5 | 1,598 / 400 × 128 | New Rust | 0.295000 | 0.826 (0.802–0.850) | 0.070 (0.065–0.075) | 0.175 | 66.9 | 67.2 |
| esc · RidgeClassifier fold5 | 1,598 / 400 × 128 | Python | 0.295000 | 2.825 (2.060–3.591) | 0.149 (0.126–0.173) | 0.374 | 125.7 | 126.4 |
| mol · ExtraTreesClassifier (32 trees) | 32,901 / 4,113 × 120 | Old Rust | 0.764042 | 3,943.955 (3,587.021–4,300.890) | 23.191 (22.985–23.397) | 5.638 | 132.0 | 137.6 |
| mol · ExtraTreesClassifier (32 trees) | 32,901 / 4,113 × 120 | New Rust | 0.764042 | 829.162 (821.547–836.777) | 5.776 (5.731–5.821) | 1.404 | 131.1 | 137.4 |
| mol · ExtraTreesClassifier (32 trees) | 32,901 / 4,113 × 120 | Python | 0.757127 | 1,225.253 (1,088.044–1,362.462) | 12.032 (10.622–13.442) | 2.925 | 174.5 | 177.2 |
| arxiv · RidgeClassifier | 90,941 / 48,603 × 128 | Old Rust | 0.468695 | 3,129.403 (3,101.781–3,157.024) | 67.550 (49.457–85.642) | 1.390 | 528.6 | 532.5 |
| arxiv · RidgeClassifier | 90,941 / 48,603 × 128 | New Rust | 0.468695 | 61.615 (58.699–64.532) | 15.802 (15.213–16.390) | 0.325 | 321.4 | 324.0 |
| arxiv · RidgeClassifier | 90,941 / 48,603 × 128 | Python | 0.468695 | 90.715 (86.881–94.549) | 13.024 (12.682–13.366) | 0.268 | 524.2 | 524.8 |
| beir · TfidfTransformer | 5,183 / 300 × 35,899 | Old Rust | 0.628553 | 12.300 (12.076–12.523) | 131.062 (129.962–132.163) | 436.875 | 91.3 | 148.6 |
| beir · TfidfTransformer | 5,183 / 300 × 35,899 | New Rust | 0.628553 | 11.431 (11.278–11.584) | 128.710 (128.687–128.732) | 429.032 | 92.6 | 148.5 |
| beir · TfidfTransformer | 5,183 / 300 × 35,899 | Python | 0.628553 | 9.821 (9.768–9.875) | 131.856 (131.752–131.960) | 439.520 | 128.4 | 183.0 |
| credit · LogisticRegression | 246,008 / 61,503 × 28 | Old Rust | 0.737887 | 220.870 (216.953–224.787) | 4.740 (4.345–5.136) | 0.077 | 194.7 | 209.1 |
| credit · LogisticRegression | 246,008 / 61,503 × 28 | New Rust | 0.737887 | 158.474 (155.922–161.025) | 2.478 (2.262–2.695) | 0.040 | 197.0 | 206.0 |
| credit · LogisticRegression | 246,008 / 61,503 × 28 | Python | 0.737893 | 143.520 (142.133–144.906) | 1.509 (1.456–1.562) | 0.025 | 203.5 | 203.6 |
| ieee · LogisticRegression | 472,431 / 118,109 × 35 | Old Rust | 0.768767 | 4,216.116 (3,148.227–5,284.005) | 12.716 (6.011–19.421) | 0.108 | 369.5 | 402.2 |
| ieee · LogisticRegression | 472,431 / 118,109 × 35 | New Rust | 0.768767 | 2,510.739 (2,126.757–2,894.721) | 23.345 (11.186–35.504) | 0.198 | 370.7 | 377.0 |
| ieee · LogisticRegression | 472,431 / 118,109 × 35 | Python | 0.770620 | 1,350.171 (1,274.311–1,426.030) | 2.620 (2.511–2.728) | 0.022 | 295.6 | 299.3 |
| porto · LogisticRegression | 476,169 / 119,043 × 57 | Old Rust | 0.251322 | 503.956 (501.962–505.949) | 6.354 (6.056–6.651) | 0.053 | 551.6 | 605.5 |
| porto · LogisticRegression | 476,169 / 119,043 × 57 | New Rust | 0.251322 | 254.999 (254.677–255.322) | 4.037 (4.019–4.055) | 0.034 | 551.9 | 558.2 |
| porto · LogisticRegression | 476,169 / 119,043 × 57 | Python | 0.251319 | 168.741 (166.883–170.600) | 3.413 (3.360–3.467) | 0.029 | 397.1 | 399.4 |
| santander · LogisticRegression | 160,000 / 40,000 × 200 | Old Rust | 0.859873 | 429.138 (415.766–442.509) | 8.985 (8.931–9.038) | 0.225 | 611.8 | 676.2 |
| santander · LogisticRegression | 160,000 / 40,000 × 200 | New Rust | 0.859873 | 126.174 (124.831–127.516) | 3.453 (3.398–3.508) | 0.086 | 621.7 | 626.4 |
| santander · LogisticRegression | 160,000 / 40,000 × 200 | Python | 0.859862 | 70.707 (67.221–74.193) | 2.294 (2.256–2.332) | 0.057 | 435.7 | 438.5 |
| olist · LogisticRegression | 74,850 / 9,695 × 34 | Old Rust | 0.131817 | 31.581 (31.492–31.669) | 0.261 (0.253–0.269) | 0.027 | 107.7 | 110.5 |
| olist · LogisticRegression | 74,850 / 9,695 × 34 | New Rust | 0.131817 | 21.836 (21.687–21.985) | 0.164 (0.158–0.170) | 0.017 | 108.3 | 111.1 |
| olist · LogisticRegression | 74,850 / 9,695 × 34 | Python | 0.131604 | 17.857 (17.546–18.169) | 0.196 (0.186–0.206) | 0.020 | 143.1 | 143.1 |
| rossmann · Ridge | 804,056 / 46,830 × 3,382 | Old Rust | 0.187606 | 1,550.887 (1,482.416–1,619.357) | 1.154 (1.112–1.196) | 0.025 | 327.9 | 337.8 |
| rossmann · Ridge | 804,056 / 46,830 × 3,382 | New Rust | 0.187606 | 53.027 (52.138–53.917) | 0.898 (0.897–0.898) | 0.019 | 285.0 | 293.9 |
| rossmann · Ridge | 804,056 / 46,830 × 3,382 | Python | 0.187606 | 970.112 (969.041–971.183) | 0.370 (0.365–0.375) | 0.008 | 320.8 | 320.9 |
| amazon · Ridge | 111,835 / 112,433 × 6 | Old Rust | 0.018625 | 2.432 (2.330–2.535) | 0.597 (0.567–0.627) | 0.005 | 79.9 | 85.3 |
| amazon · Ridge | 111,835 / 112,433 × 6 | New Rust | 0.018625 | 2.329 (2.320–2.339) | 0.478 (0.468–0.487) | 0.004 | 79.7 | 85.2 |
| amazon · Ridge | 111,835 / 112,433 × 6 | Python | 0.018625 | 5.249 (5.195–5.302) | 0.550 (0.521–0.578) | 0.005 | 134.5 | 135.0 |
| m5 · Ridge | 30,490 / 30,490 × 56 | Old Rust | 0.749083 | 131.497 (129.071–133.922) | 3.722 (3.635–3.808) | 0.122 | 147.3 | 147.6 |
| m5 · Ridge | 30,490 / 30,490 × 56 | New Rust | 0.749083 | 4.226 (4.138–4.315) | 1.755 (1.568–1.942) | 0.058 | 115.0 | 115.3 |
| m5 · Ridge | 30,490 / 30,490 × 56 | Python | 0.749083 | 5.177 (4.902–5.452) | 1.281 (1.221–1.341) | 0.042 | 171.0 | 177.6 |
| taxi · Ridge | 2,255,891 / 707,156 × 291 | Old Rust | 7.808419 | 22,959.997 (22,862.110–23,057.884) | 7.316 (7.219–7.412) | 0.010 | 434.7 | 445.8 |
| taxi · Ridge | 2,255,891 / 707,156 × 291 | New Rust | 7.808419 | 27.923 (27.777–28.070) | 5.184 (4.951–5.417) | 0.007 | 330.7 | 341.7 |
| taxi · Ridge | 2,255,891 / 707,156 × 291 | Python | 7.808419 | 25,420.141 (25,002.360–25,837.921) | 1.754 (1.732–1.776) | 0.002 | 406.9 | 407.0 |

## Data and split notes

Controls: training mean or class priors for the original numeric splits, item means for movies, prevalence for anomaly detection, persistence for electricity, BM25 for SciFact, historical popularity for Amazon and weekly repetition for M5.

- **cancer**: wdbc-1995; stratified 80/20. test_matches: 0
- **concrete**: uci-165; random 80/20. test_matches: 6
- **bike**: hour-2011-2012; chronological 80/20 · stable order, boundary ties in test. test_matches: 15
- **housing**: handson-ml2; random 80/20. test_matches: 0
- **bank**: bank-full; stratified 80/20. test_matches: 5
- **fraud**: mlg-ulb-2013; chronological 80/20 · stable order, boundary ties in test. test_matches: 0
- **har**: uci-har-v1; official participant split (train followed by test). test_matches: 0
- **cover**: uci-31; stratified 80/20. test_matches: 0
- **fashion**: fashion-mnist-2017; official train / t10k (source ordinals concatenated). test_matches: 0
- **news**: 20news-bydate; official by-date split · headers, footers and quotes removed. test_matches: 206
- **imdb**: acl-imdb-v1; official labelled reviews · unlabelled pool excluded. test_matches: 123
- **movies**: ml-100k; official u1.base / u1.test (source ordinals concatenated). test_matches: 0
- **adult**: uci-2; official.
- **ames**: kaggle; labelled train.csv only, shuffled 80/20.
- **ecg**: ecg5000; official beats; not patient disjoint.
- **energy**: uci-242; 5 geometry folds, first five design columns.
- **thyroid**: adbench-classical-2; 80/20 by unique vector; unlabelled mixture. prevalence: 0.07898351648351648
- **shuttle**: adbench-classical-32; 80/20 by unique vector; unlabelled mixture. prevalence: 0.07444749974539158
- **veterans**: sksurv-0.25.0; 5 stratified subject folds; mirrored comparable training pairs. training_subjects: 109
- **electricity**: openml-151-v1; 1000 warmup; predict then update each row, rolling 1000.
- **digits**: sklearn-1.8.0; full-set clustering; labels only for ARI.
- **mnist**: openml-554-v1; official 60k/10k, labels only for ARI.
- **cifar**: cifar-10-binary; five official training batches / test batch; 8x8 RGB averages.
- **esc**: esc-50-33c8ce9; five supplied folds; source-disjoint training; log band power.
  - fold1: 0 training clips excluded for shared sources.
  - fold2: 2 training clips excluded for shared sources.
  - fold3: 2 training clips excluded for shared sources.
  - fold4: 3 training clips excluded for shared sources.
  - fold5: 2 training clips excluded for shared sources.
- **mol**: ogbg-molhiv; official scaffold split, atom counts only; no bonds. unused_valid: 4113
- **arxiv**: ogbn-arxiv; official time split, node features only; no citation edges. unused_valid: 29799
- **beir**: scifact; SciFact test queries vs full corpus; zero shot.
- **credit**: kaggle; stratified labelled 80/20; original test order. train_rate: 0.08072908198107379, test_rate: 0.08072776937710356
- **ieee**: kaggle; chronological by TransactionDT; ties held out. boundary: 12192842, train_rate: 0.03513528959784604, test_rate: 0.034408893479751755
- **porto**: kaggle; stratified labelled 80/20; original test order. train_rate: 0.036447143766183854, test_rate: 0.036449014221751806
- **santander**: kaggle; stratified labelled 80/20; original test order. train_rate: 0.1004875, test_rate: 0.1005
- **olist**: brazilian-ecommerce; purchase time 80/10/10; delivered by train cutoff, completed test orders. incomplete: 2971, embargoed: 2124, returning_test: 182, train_until: 2018-05-24 18:04:31, test_from: 2018-07-18 10:33:46
- **rossmann**: kaggle; final 42 days; positive sales scored, supplied closures predict zero. cutoff: 2015-06-20, excluded_zero: 6548
- **amazon**: amazon-2023-all-beauty; All_Beauty; 90 days from 2023-06-01 UTC, all prior parent products. users: 1370, cold_users: 1356, repeats: 1, unseen_pairs: 179
- **m5**: kaggle; d_1914–1941; 12 levels, 28-day dollar weights, history-only scales.
- **taxi**: yellow-2024-01; Jan 25–31 pickup holdout; training labels end before Jan 25. raw_rows: 2964624, excluded_pickup_outside_month: 18, excluded_invalid: 886, excluded_embargo: 673, queries_with_unseen_pickup_zone: 0, pickup_time_median_mae: 7.41355931364508
