# BenchAtlas: old Rust / new Rust / Python

36 local datasets, 71 scored cases. Rust `fdfa44132d8e16ef243500d90043070a6d5f2d42` and `164035a9ec2fdfcbc6fab03e30f535e1496f9d63` are release Python extensions. Python means scikit-learn 1.10.0. Apple M5 Pro, macOS-26.4.1-arm64-arm-64bit, Python 3.12.16, NumPy 2.3.5, SciPy 1.18.1, one thread requested per engine.

Workers disabled bytecode writes and verified checked-hash caches for both Rust wrappers.

## How often did new Rust win?

Counts are **better / tied / worse** for new Rust. Each case counts once, including separate folds and seeds. Quality compares the primary score at six decimal places in the direction shown below. Costs use unrounded values.

| Cases | Measure | vs. scikit-learn | vs. old Rust |
|---|---|---:|---:|
| All (71) | Quality | 14 / 44 / 13 | 0 / 70 / 1 |
| All (71) | Response | 53 / 0 / 18 | 56 / 0 / 15 |
| All (71) | Fit | 45 / 0 / 26 | 59 / 0 / 12 |
| All (71) | Peak worker RSS | 65 / 0 / 6 | 40 / 2 / 29 |
| Without Taxi (70) | Quality | 14 / 43 / 13 | 0 / 69 / 1 |
| Without Taxi (70) | Response | 53 / 0 / 17 | 56 / 0 / 14 |
| Without Taxi (70) | Fit | 44 / 0 / 26 | 58 / 0 / 12 |
| Without Taxi (70) | Peak worker RSS | 64 / 0 / 6 | 39 / 2 / 29 |

### Which cases met all four conditions?

Each column shows **equal or better quality / also faster fit and response / also lower peak RSS**. All conditions must hold on the same case against the same reference. Ties count for quality only.

| Estimator | Cases | vs. scikit-learn | vs. old Rust |
|---|---:|---:|---:|
| All | 71 | 58 / 30 / 29 | 70 / 46 / 29 |
| Without Taxi | 70 | 57 / 30 / 29 | 69 / 46 / 29 |
| ExtraTreesClassifier | 6 | 2 / 1 / 1 | 6 / 6 / 5 |
| ExtraTreesRegressor | 3 | 2 / 1 / 1 | 3 / 2 / 1 |
| GaussianNB | 2 | 2 / 2 / 2 | 2 / 1 / 1 |
| HistGradientBoostingClassifier | 4 | 4 / 2 / 2 | 4 / 1 / 0 |
| HistGradientBoostingRegressor | 3 | 3 / 2 / 2 | 3 / 1 / 0 |
| IsolationForest | 6 | 3 / 3 / 3 | 6 / 3 / 0 |
| KMeans | 5 | 5 / 0 / 0 | 5 / 5 / 2 |
| LogisticRegression | 16 | 11 / 5 / 4 | 16 / 11 / 7 |
| MultinomialNB | 2 | 2 / 0 / 0 | 2 / 1 / 0 |
| Ridge | 15 | 15 / 9 / 9 | 14 / 6 / 4 |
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
| Response (ms) | mnist · KMeans pixels | 19.502 | 5.620 | 13.882 |
| Response (ms) | news · MultinomialNB | 28.368 | 19.156 | 9.213 |
| Response (ms) | taxi · Ridge | 8.568 | 2.858 | 5.710 |
| Response (ms) | arxiv · RidgeClassifier | 8.381 | 6.147 | 2.234 |
| Response (ms) | porto · LogisticRegression | 2.994 | 2.006 | 0.988 |
| Fit (ms) | mnist · KMeans pixels | 2,100.282 | 920.958 | 1,179.324 |
| Fit (ms) | ieee · LogisticRegression | 1,995.026 | 887.727 | 1,107.299 |
| Fit (ms) | har · HistGradientBoostingClassifier | 3,111.483 | 2,499.098 | 612.385 |
| Fit (ms) | har · LogisticRegression | 834.356 | 311.303 | 523.053 |
| Fit (ms) | fraud · HistGradientBoostingClassifier | 1,198.846 | 831.813 | 367.033 |
| Peak worker RSS (MiB) | santander · LogisticRegression | 625.594 | 431.031 | 194.562 |
| Peak worker RSS (MiB) | porto · LogisticRegression | 558.344 | 398.953 | 159.391 |
| Peak worker RSS (MiB) | cover · LogisticRegression | 527.953 | 436.984 | 90.969 |
| Peak worker RSS (MiB) | ieee · LogisticRegression | 376.625 | 297.281 | 79.344 |
| Peak worker RSS (MiB) | imdb · MultinomialNB | 196.094 | 191.188 | 4.906 |

### Which joint wins repeated?

Each screen compares its own candidate with the named reference. Both means the same dataset, model and variant met all four conditions in both screens. Timing variation can change membership.

| Reference | Prior | Current | Both | Prior only | Current only |
|---|---:|---:|---:|---:|---:|
| scikit-learn | 33 | 29 | 27 | 6 | 2 |
| Old Rust | 19 | 29 | 16 | 3 | 13 |

### Which time gaps persisted on both clocks?

A gap requires strictly higher elapsed **and** process CPU time for new Rust on a batch case. Repeated gaps match the dataset, model, variant, phase and reference across screens. Interleaved replays have no per-phase CPU time. These counts help prioritize paired measurements; timing variation still matters.

| Reference | Phase | Prior | Current | Repeated |
|---|---|---:|---:|---:|
| scikit-learn | Fit | 22 | 24 | 16 |
| scikit-learn | Response | 13 | 18 | 9 |
| Old Rust | Fit | 14 | 10 | 5 |
| Old Rust | Response | 17 | 13 | 8 |

All repeated gaps in milliseconds, sorted by current CPU excess within each group. Each difference uses that screen’s own candidate and reference.

| Reference | Phase | Case | Prior elapsed | Prior CPU | Current elapsed | Current CPU |
|---|---|---|---:|---:|---:|---:|
| scikit-learn | Fit | mnist · KMeans pixels | 2794.745 | 620.843 | 1179.324 | 1134.966 |
| scikit-learn | Fit | ieee · LogisticRegression | 3001.353 | 787.446 | 1107.299 | 995.249 |
| scikit-learn | Fit | har · LogisticRegression | 1643.435 | 594.270 | 523.053 | 516.948 |
| scikit-learn | Fit | housing · ExtraTreesRegressor (32 trees) | 202.696 | 193.732 | 204.609 | 204.031 |
| scikit-learn | Fit | movies · Ridge | 23.526 | 58.619 | 242.433 | 119.172 |
| scikit-learn | Fit | porto · LogisticRegression | 1052.223 | 276.280 | 91.946 | 88.510 |
| scikit-learn | Fit | santander · LogisticRegression | 386.281 | 219.564 | 43.708 | 43.669 |
| scikit-learn | Fit | mnist · KMeans PCA32 | 1194.227 | 32.623 | 41.396 | 42.769 |
| scikit-learn | Fit | fraud · LogisticRegression | 26.014 | 34.622 | 18.535 | 18.573 |
| scikit-learn | Fit | ames · Ridge | 60.867 | 17.463 | 8.918 | 8.250 |
| scikit-learn | Fit | olist · LogisticRegression | 16.371 | 18.984 | 4.179 | 4.198 |
| scikit-learn | Fit | bike · Ridge calendar | 2.325 | 2.472 | 3.007 | 3.013 |
| scikit-learn | Fit | bank · LogisticRegression | 45.668 | 2.083 | 2.496 | 2.536 |
| scikit-learn | Fit | digits · KMeans seed43 | 54.461 | 3.099 | 1.176 | 1.361 |
| scikit-learn | Fit | digits · KMeans seed42 | 37.008 | 5.293 | 0.857 | 1.345 |
| scikit-learn | Fit | veterans · LogisticRegression fold1 | 52.973 | 0.919 | 1.046 | 0.141 |
| scikit-learn | Response | taxi · Ridge | 15.672 | 5.962 | 5.710 | 5.651 |
| scikit-learn | Response | arxiv · RidgeClassifier | 13.650 | 6.969 | 2.234 | 2.091 |
| scikit-learn | Response | porto · LogisticRegression | 36.311 | 3.893 | 0.988 | 1.082 |
| scikit-learn | Response | santander · LogisticRegression | 7.456 | 3.496 | 0.927 | 1.066 |
| scikit-learn | Response | ieee · LogisticRegression | 15.729 | 1.969 | 0.834 | 0.928 |
| scikit-learn | Response | har · LogisticRegression | 4.274 | 1.099 | 0.801 | 0.821 |
| scikit-learn | Response | rossmann · Ridge | 0.365 | 0.256 | 0.477 | 0.488 |
| scikit-learn | Response | adult · LogisticRegression | 8.504 | 1.430 | 0.077 | 0.073 |
| scikit-learn | Response | bank · LogisticRegression | 14.525 | 0.072 | 0.002 | 0.008 |
| Old Rust | Fit | veterans · LogisticRegression fold5 | 14.452 | 0.458 | 0.953 | 0.546 |
| Old Rust | Fit | veterans · LogisticRegression fold1 | 49.399 | 0.833 | 0.998 | 0.351 |
| Old Rust | Fit | ames · Ridge | 47.647 | 10.770 | 0.498 | 0.296 |
| Old Rust | Fit | thyroid · IsolationForest (64 trees) seed43 | 1.688 | 1.264 | 0.154 | 0.075 |
| Old Rust | Fit | thyroid · IsolationForest (64 trees) seed42 | 1.290 | 0.930 | 0.049 | 0.054 |
| Old Rust | Response | taxi · Ridge | 11.899 | 1.923 | 1.837 | 1.750 |
| Old Rust | Response | har · HistGradientBoostingClassifier | 2.518 | 1.702 | 0.927 | 0.839 |
| Old Rust | Response | housing · HistGradientBoostingRegressor | 0.043 | 0.091 | 0.066 | 0.073 |
| Old Rust | Response | cancer · HistGradientBoostingClassifier | 0.016 | 0.007 | 0.037 | 0.044 |
| Old Rust | Response | veterans · LogisticRegression fold5 | 0.003 | 0.003 | 0.027 | 0.034 |
| Old Rust | Response | veterans · LogisticRegression fold1 | 0.058 | 0.039 | 0.027 | 0.014 |
| Old Rust | Response | bike · HistGradientBoostingRegressor | 0.148 | 0.150 | 0.008 | 0.010 |
| Old Rust | Response | veterans · LogisticRegression fold2 | 0.021 | 0.022 | 0.007 | 0.008 |

### What if you reuse the fitted model?

On 69 batch cases, estimate **one fit + N × one full response** from the recorded medians. Count a case only if new Rust matched or beat the primary score and the estimated total was strictly lower on both clocks. Repeated means the same case qualified in both screens. This projection assumes fixed batch size and cost. It excludes interleaved updates, does not require lower memory and does not measure sustained throughput or single-row latency.

| Reference | Full batches | Prior | Current | Repeated |
|---|---:|---:|---:|---:|
| scikit-learn | 1 | 33 | 38 | 31 |
| scikit-learn | 10 | 33 | 39 | 31 |
| scikit-learn | 100 | 39 | 41 | 35 |
| Old Rust | 1 | 54 | 60 | 52 |
| Old Rust | 10 | 52 | 61 | 50 |
| Old Rust | 100 | 46 | 60 | 44 |

## All datasets

**Every triple is old Rust / new Rust / Python.** The last column is old Rust time divided by new Rust time; values below 1 mean a slowdown. Response time covers the entire query set. RSS is sampled worker memory, including the runtime and inputs; it excludes the data-preparation process. Old/new prediction hashes matched in 63 of 71 cases.

For 6 dense multi-output Ridge cases, new Rust and scikit-learn each had to match an independent augmented least-squares solution to 1e-8 absolute error on every output. See the per-case maximum errors below.

Sparse indicator Ridge used an independent normal-equation solve. New Rust agreed within 1e-8 and scikit-learn within 1e-7 absolute error. scikit-learn solver settings: rossmann lsqr at tol=1e-10; taxi sparse_cg at tol=1e-12.

1 round(s) × 2 timed calls per engine after a separate RSS warm-up. Median of round medians. For repeated seeds or folds: mean quality, median times and speedups, maximum sampled RSS. These are local measurements. Seeds in different libraries do not necessarily produce the same trees.

| Dataset · model | Metric | Quality | Fit ms | Response ms | Peak MiB | Fit / response speedup |
|---|---|---:|---:|---:|---:|---:|
| cancer · LogisticRegression | ROC AUC ↑ | 0.996032 / 0.996032 / 0.996032 | 0.311 / 0.216 / 1.189 | 0.009 / 0.007 / 0.053 | 62.5 / 62.6 / 119.1 | 1.44× / 1.22× |
| cancer · ExtraTreesClassifier (32 trees) | ROC AUC ↑ | 0.998512 / 0.998512 / 0.997024 | 4.506 / 1.901 / 12.681 | 0.281 / 0.089 / 0.883 | 63.2 / 63.3 / 127.6 | 2.37× / 3.17× |
| cancer · HistGradientBoostingClassifier | ROC AUC ↑ | 0.996362 / 0.996362 / 0.996362 | 3.897 / 3.723 / 9.758 | 0.034 / 0.071 / 0.186 | 62.5 / 62.8 / 127.1 | 1.05× / 0.48× |
| concrete · Ridge | RMSE ↓ | 9.796411 / 9.796411 / 9.796411 | 0.025 / 0.027 / 0.310 | 0.005 / 0.004 / 0.054 | 62.3 / 62.2 / 118.5 | 0.94× / 1.35× |
| concrete · ExtraTreesRegressor (32 trees) | RMSE ↓ | 5.234042 / 5.234042 / 5.424042 | 22.928 / 21.740 / 34.343 | 1.115 / 0.200 / 1.569 | 65.5 / 65.5 / 131.0 | 1.05× / 5.57× |
| concrete · HistGradientBoostingRegressor | RMSE ↓ | 5.477883 / 5.477883 / 5.477883 | 4.498 / 3.266 / 9.844 | 0.227 / 0.158 / 0.429 | 62.5 / 62.5 / 127.3 | 1.38× / 1.43× |
| bike · Ridge | MAE ↓ | 168.235735 / 168.235735 / 168.235735 | 0.341 / 0.301 / 0.880 | 0.018 / 0.019 / 0.120 | 64.4 / 64.4 / 119.2 | 1.13× / 0.99× |
| bike · Ridge calendar | MAE ↓ | 85.129493 / 85.129493 / 85.129493 | 5.111 / 5.056 / 2.048 | 0.114 / 0.110 / 0.131 | 83.7 / 83.4 / 136.8 | 1.01× / 1.03× |
| bike · ExtraTreesRegressor (32 trees) | MAE ↓ | 71.515774 / 71.515774 / 71.675632 | 218.812 / 223.192 / 184.001 | 15.618 / 3.397 / 4.076 | 87.5 / 92.8 / 157.2 | 0.98× / 4.60× |
| bike · HistGradientBoostingRegressor | MAE ↓ | 74.225283 / 74.225283 / 74.225283 | 59.319 / 31.039 / 28.571 | 0.361 / 0.370 / 1.853 | 65.2 / 65.0 / 127.7 | 1.91× / 0.98× |
| housing · Ridge | RMSE ↓ | 70056.110058 / 70056.110058 / 70056.110058 | 0.802 / 0.705 / 0.731 | 0.039 / 0.037 / 0.096 | 68.2 / 66.6 / 122.4 | 1.14× / 1.03× |
| housing · ExtraTreesRegressor (32 trees) | RMSE ↓ | 56490.403819 / 56490.403819 / 55111.230519 | 685.096 / 654.533 / 449.924 | 23.537 / 6.129 / 16.453 | 95.8 / 88.6 / 170.6 | 1.05× / 3.84× |
| housing · HistGradientBoostingRegressor | RMSE ↓ | 56578.521862 / 56578.521862 / 56578.521866 | 76.810 / 40.880 / 41.770 | 1.007 / 1.072 / 4.492 | 67.5 / 67.5 / 129.7 | 1.88× / 0.94× |
| bank · LogisticRegression | AP ↑ | 0.410906 / 0.410906 / 0.410914 | 17.951 / 11.875 / 9.379 | 0.522 / 0.182 / 0.180 | 99.2 / 99.3 / 137.2 | 1.51× / 2.87× |
| bank · ExtraTreesClassifier (32 trees) | AP ↑ | 0.428640 / 0.428640 / 0.429022 | 1,270.542 / 446.824 / 502.386 | 32.925 / 8.712 / 22.839 | 109.0 / 108.4 / 168.1 | 2.84× / 3.78× |
| bank · HistGradientBoostingClassifier | AP ↑ | 0.460730 / 0.460730 / 0.460730 | 576.218 / 346.596 / 350.994 | 2.366 / 2.217 / 12.495 | 102.9 / 104.3 / 150.0 | 1.66× / 1.07× |
| fraud · LogisticRegression | AP ↑ | 0.737544 / 0.737544 / 0.740412 | 211.424 / 101.160 / 82.625 | 1.884 / 0.915 / 0.808 | 208.2 / 196.9 / 194.7 | 2.09× / 2.06× |
| fraud · ExtraTreesClassifier (32 trees) | AP ↑ | 0.785131 / 0.785131 / 0.795105 | 6,361.899 / 1,697.048 / 3,308.788 | 212.855 / 49.044 / 90.965 | 220.7 / 217.0 / 254.0 | 3.75× / 4.34× |
| fraud · HistGradientBoostingClassifier | AP ↑ | 0.722263 / 0.722263 / 0.722263 | 1,530.326 / 1,198.846 / 831.813 | 18.832 / 19.233 / 33.224 | 223.9 / 223.1 / 272.8 | 1.28× / 0.98× |
| har · LogisticRegression | Macro F1 ↑ | 0.954473 / 0.954473 / 0.954675 | 3,806.875 / 834.356 / 311.303 | 9.818 / 1.757 / 0.955 | 152.0 / 143.7 / 165.6 | 4.56× / 5.59× |
| har · ExtraTreesClassifier (32 trees) | Macro F1 ↑ | 0.926774 / 0.926774 / 0.929380 | 528.604 / 373.698 / 360.415 | 13.262 / 6.546 / 7.775 | 155.5 / 155.2 / 200.2 | 1.41× / 2.03× |
| har · HistGradientBoostingClassifier | Macro F1 ↑ | 0.928265 / 0.928265 / 0.927594 | 3,331.312 / 3,111.483 / 2,499.098 | 6.646 / 7.572 / 13.314 | 157.5 / 157.6 / 201.2 | 1.07× / 0.88× |
| cover · LogisticRegression | Accuracy ↑ | 0.723579 / 0.723579 / 0.723458 | 40,944.370 / 12,033.813 / 12,729.493 | 53.445 / 15.342 / 17.585 | 571.8 / 528.0 / 437.0 | 3.40× / 3.48× |
| fashion · RidgeClassifier | Accuracy ↑ | 0.811200 / 0.811200 / 0.811200 | 57,178.374 / 199.879 / 256.249 | 59.570 / 4.463 / 3.880 | 1609.0 / 859.6 / 1292.5 | 286.07× / 13.35× |
| news · MultinomialNB | Macro F1 ↑ | 0.671604 / 0.671604 / 0.671604 | 24.035 / 12.044 / 29.090 | 96.700 / 28.368 / 19.156 | 119.1 / 119.5 / 158.4 | 2.00× / 3.41× |
| imdb · MultinomialNB | Accuracy ↑ | 0.818960 / 0.818960 / 0.818960 | 12.740 / 31.173 / 20.458 | 30.905 / 26.788 / 44.551 | 221.3 / 196.1 / 191.2 | 0.41× / 1.15× |
| movies · Ridge | RMSE ↓ | 0.953641 / 0.953641 / 0.953641 | 232.443 / 300.950 / 58.517 | 0.292 / 0.239 / 0.182 | 77.5 / 77.7 / 128.3 | 0.77× / 1.22× |
| adult · LogisticRegression | ROC AUC ↑ | 0.904374 / 0.904374 / 0.904367 | 241.900 / 88.656 / 171.236 | 11.476 / 1.274 / 1.198 | 146.1 / 136.3 / 160.9 | 2.73× / 9.01× |
| ames · Ridge | Log RMSE ↓ | 0.125223 / 0.125223 / 0.125223 | 11.744 / 12.241 / 3.324 | 0.082 / 0.068 / 0.140 | 71.1 / 70.8 / 126.1 | 0.96× / 1.20× |
| ecg · ExtraTreesClassifier (32 trees) | Macro F1 ↑ | 0.541781 / 0.541781 / 0.558710 | 14.280 / 7.485 / 27.597 | 13.891 / 6.766 / 7.369 | 74.7 / 74.5 / 135.5 | 1.91× / 2.05× |
| energy · Ridge (n=5) | Mean load RMSE ↓ | 4.408387 / 4.408522 / 4.408522 | 0.140 / 0.062 / 0.684 | 0.012 / 0.013 / 0.171 | 63.0 / 63.3 / 119.2 | 2.28× / 0.99× |
| thyroid · IsolationForest (64 trees) (n=3) | AP ↑ | 0.307673 / 0.307673 / 0.333766 | 1.260 / 1.309 / 52.650 | 5.657 / 1.618 / 6.891 | 63.4 / 63.5 / 128.7 | 0.96× / 3.50× |
| shuttle · IsolationForest (64 trees) (n=3) | AP ↑ | 0.975565 / 0.975565 / 0.970071 | 1.896 / 1.528 / 57.498 | 39.562 / 12.195 / 31.975 | 70.2 / 69.8 / 136.3 | 1.05× / 3.17× |
| veterans · LogisticRegression (n=5) | C-index ↑ | 0.713522 / 0.713522 / 0.713522 | 4.296 / 4.612 / 4.221 | 0.012 / 0.024 / 0.233 | 66.5 / 67.8 / 120.3 | 1.03× / 0.53× |
| electricity · GaussianNB raw | Accuracy ↑ | 0.724883 / 0.724883 / 0.724883 | 457.051 / 245.940 / 8,850.170 | 109.802 / 58.937 / 3,919.476 | 66.5 / 65.8 / 110.9 | 1.86× / 1.86× |
| electricity · GaussianNB history | Accuracy ↑ | 0.899102 / 0.899102 / 0.899102 | 240.971 / 241.915 / 6,630.185 | 55.537 / 55.005 / 2,870.863 | 64.2 / 64.5 / 108.6 | 1.00× / 1.01× |
| digits · KMeans (n=3) | ARI ↑ | 0.506851 / 0.506851 / 0.506851 | 10.441 / 4.881 / 3.571 | 0.442 / 0.214 / 0.248 | 65.8 / 66.2 / 130.6 | 2.09× / 2.09× |
| mnist · KMeans pixels | ARI ↑ | 0.403808 / 0.403808 / 0.403808 | 9,428.553 / 2,100.282 / 920.958 | 54.925 / 19.502 / 5.620 | 902.4 / 903.3 / 911.4 | 4.49× / 2.82× |
| mnist · KMeans PCA32 | ARI ↑ | 0.399322 / 0.399322 / 0.399322 | 284.597 / 138.992 / 97.596 | 1.459 / 0.672 / 0.592 | 99.6 / 99.0 / 160.9 | 2.05× / 2.17× |
| cifar · RidgeClassifier | Accuracy ↑ | 0.407100 / 0.407100 / 0.407100 | 2,634.159 / 18.527 / 37.763 | 2.746 / 1.252 / 1.221 | 381.4 / 245.9 / 366.9 | 142.18× / 2.19× |
| esc · RidgeClassifier (n=5) | Accuracy ↑ | 0.279500 / 0.279500 / 0.279500 | 21.566 / 0.800 / 1.523 | 0.190 / 0.070 / 0.129 | 71.5 / 70.4 / 126.8 | 29.11× / 2.71× |
| mol · ExtraTreesClassifier (32 trees) | ROC AUC ↑ | 0.764042 / 0.764042 / 0.757127 | 3,433.199 / 663.488 / 593.148 | 17.423 / 3.874 / 7.835 | 138.3 / 135.6 / 182.3 | 5.17× / 4.50× |
| arxiv · RidgeClassifier | Accuracy ↑ | 0.468695 / 0.468695 / 0.468695 | 2,052.559 / 30.631 / 48.072 | 20.538 / 8.381 / 6.147 | 532.0 / 323.7 / 522.6 | 67.01× / 2.45× |
| beir · TfidfTransformer | NDCG@10 ↑ | 0.628553 / 0.628553 / 0.628553 | 7.353 / 7.200 / 6.002 | 88.449 / 83.244 / 86.188 | 148.0 / 147.9 / 182.7 | 1.02× / 1.06× |
| credit · LogisticRegression | ROC AUC ↑ | 0.737887 / 0.737887 / 0.737893 | 119.209 / 86.070 / 88.338 | 1.266 / 0.823 / 0.872 | 206.7 / 198.8 / 200.8 | 1.39× / 1.54× |
| ieee · LogisticRegression | ROC AUC ↑ | 0.768767 / 0.768767 / 0.770620 | 1,444.346 / 1,995.026 / 887.727 | 2.548 / 2.527 / 1.692 | 403.7 / 376.6 / 297.3 | 0.72× / 1.01× |
| porto · LogisticRegression | GINI ↑ | 0.251322 / 0.251322 / 0.251319 | 383.159 / 204.987 / 113.041 | 4.809 / 2.994 / 2.006 | 606.3 / 558.3 / 399.0 | 1.87× / 1.61× |
| santander · LogisticRegression | ROC AUC ↑ | 0.859873 / 0.859873 / 0.859862 | 319.507 / 105.980 / 62.272 | 6.623 / 2.935 / 2.008 | 684.8 / 625.6 / 431.0 | 3.01× / 2.26× |
| olist · LogisticRegression | AP ↑ | 0.131817 / 0.131817 / 0.131604 | 25.840 / 18.550 / 14.371 | 0.209 / 0.150 / 0.165 | 110.4 / 110.6 / 142.9 | 1.39× / 1.40× |
| rossmann · Ridge | RMSPE ↓ | 0.187606 / 0.187606 / 0.187606 | 1,290.783 / 50.180 / 881.367 | 0.880 / 1.009 / 0.532 | 337.3 / 294.0 / 320.8 | 25.72× / 0.87× |
| amazon · Ridge | NDCG@10 ↑ | 0.018625 / 0.018625 / 0.018625 | 2.275 / 2.248 / 3.952 | 0.543 / 0.478 / 0.388 | 84.9 / 85.2 / 135.0 | 1.01× / 1.14× |
| m5 · Ridge | WRMSSE ↓ | 0.749083 / 0.749083 / 0.749083 | 108.932 / 3.342 / 4.312 | 2.927 / 1.147 / 1.156 | 147.7 / 114.9 / 177.2 | 32.59× / 2.55× |
| taxi · Ridge | MAE ↓ | 7.808419 / 7.808419 / 7.808419 | 26,837.061 / 42.225 / 31,368.144 | 6.732 / 8.568 / 2.858 | 435.2 / 342.4 / 406.5 | 635.57× / 0.79× |

## Memory above the start of each phase

MiB, **old Rust / new Rust / Python**. Peak is the largest sampled worker RSS. Increase is the median of each round’s peak minus its own starting RSS. Query starts after fitting, so retained memory can reduce the apparent increase. Short peaks can escape sampling. Online updates and predictions share one replay and have no separate phase measurements.

| Case | Fit peak | Fit increase | Query peak | Query increase |
|---|---:|---:|---:|---:|
| cancer · LogisticRegression | 62.16 / 62.25 / 119.09 | 0.70 / 0.81 / 0.42 | 62.47 / 62.58 / 119.14 | 0.23 / 0.25 / 0.03 |
| cancer · ExtraTreesClassifier (32 trees) | 62.88 / 62.97 / 127.50 | 1.55 / 1.52 / 1.05 | 63.25 / 63.33 / 127.58 | 0.17 / 0.16 / 0.05 |
| cancer · HistGradientBoostingClassifier | 62.31 / 62.58 / 127.11 | 1.00 / 1.16 / 0.81 | 62.53 / 62.80 / 127.14 | 0.08 / 0.08 / 0.03 |
| concrete · Ridge | 62.03 / 61.95 / 118.45 | 0.55 / 0.53 / 0.16 | 62.28 / 62.23 / 118.52 | 0.16 / 0.19 / 0.03 |
| concrete · ExtraTreesRegressor (32 trees) | 65.22 / 65.28 / 130.95 | 3.84 / 3.92 / 4.33 | 65.53 / 65.55 / 131.05 | 0.19 / 0.11 / 0.03 |
| concrete · HistGradientBoostingRegressor | 62.22 / 62.30 / 127.33 | 0.89 / 0.94 / 1.11 | 62.48 / 62.53 / 127.34 | 0.09 / 0.06 / 0.03 |
| bike · Ridge | 64.17 / 64.12 / 119.06 | 1.84 / 1.86 / 0.64 | 64.42 / 64.42 / 119.20 | 0.16 / 0.20 / 0.11 |
| bike · Ridge calendar | 81.23 / 81.06 / 136.70 | 9.64 / 9.45 / 8.30 | 83.66 / 83.38 / 136.83 | 2.19 / 2.19 / 0.09 |
| bike · ExtraTreesRegressor (32 trees) | 80.66 / 80.70 / 156.30 | 18.33 / 18.11 / 30.05 | 87.50 / 92.78 / 157.22 | 0.20 / 0.20 / 0.09 |
| bike · HistGradientBoostingRegressor | 64.61 / 64.61 / 127.62 | 2.30 / 2.28 / 1.09 | 65.17 / 65.03 / 127.73 | 0.19 / 0.14 / 0.09 |
| housing · Ridge | 66.44 / 66.23 / 122.33 | 3.00 / 2.83 / 1.80 | 68.23 / 66.58 / 122.44 | 0.20 / 0.22 / 0.08 |
| housing · ExtraTreesRegressor (32 trees) | 84.50 / 83.42 / 166.98 | 20.84 / 19.91 / 38.58 | 95.75 / 88.56 / 170.58 | 0.17 / 0.19 / 0.03 |
| housing · HistGradientBoostingRegressor | 66.80 / 67.08 / 129.58 | 3.41 / 3.55 / 1.25 | 67.55 / 67.52 / 129.72 | 0.20 / 0.19 / 0.05 |
| bank · LogisticRegression | 95.50 / 95.53 / 136.83 | 16.44 / 16.55 / 1.16 | 99.22 / 99.27 / 137.17 | 3.64 / 3.67 / 0.03 |
| bank · ExtraTreesClassifier (32 trees) | 103.34 / 102.83 / 166.30 | 24.48 / 23.48 / 22.52 | 109.05 / 108.42 / 168.11 | 3.67 / 3.67 / 1.78 |
| bank · HistGradientBoostingClassifier | 98.58 / 100.22 / 149.94 | 19.61 / 21.20 / 5.72 | 102.89 / 104.28 / 149.98 | 3.59 / 3.62 / 0.03 |
| fraud · LogisticRegression | 191.39 / 191.30 / 194.38 | 60.69 / 60.95 / 6.58 | 208.22 / 196.91 / 194.72 | 13.23 / 5.27 / 0.33 |
| fraud · ExtraTreesClassifier (32 trees) | 203.22 / 201.25 / 246.48 | 73.08 / 70.88 / 51.08 | 220.69 / 216.98 / 253.95 | 13.25 / 13.25 / 6.89 |
| fraud · HistGradientBoostingClassifier | 206.39 / 205.77 / 265.75 | 75.78 / 75.58 / 70.36 | 223.94 / 223.08 / 272.84 | 13.22 / 13.22 / 0.03 |
| har · LogisticRegression | 138.95 / 138.67 / 165.56 | 33.36 / 33.16 / 2.91 | 152.05 / 143.67 / 165.64 | 12.98 / 4.92 / 0.05 |
| har · ExtraTreesClassifier (32 trees) | 142.06 / 142.16 / 193.42 | 36.61 / 36.28 / 23.05 | 155.48 / 155.25 / 200.23 | 12.81 / 12.83 / 6.62 |
| har · HistGradientBoostingClassifier | 144.45 / 144.44 / 201.12 | 38.88 / 38.98 / 30.67 | 157.52 / 157.56 / 201.19 | 12.83 / 12.84 / 0.05 |
| cover · LogisticRegression | 517.80 / 516.73 / 424.14 | 209.84 / 208.09 / 59.34 | 571.81 / 527.95 / 436.98 | 54.47 / 11.14 / 12.81 |
| fashion · RidgeClassifier | 1569.81 / 859.17 / 1292.41 | 1088.52 / 377.91 / 754.89 | 1608.98 / 859.56 / 1292.45 | 120.27 / 0.31 / 0.05 |
| news · MultinomialNB | 112.97 / 113.23 / 155.00 | 31.25 / 31.53 / 27.39 | 119.11 / 119.45 / 158.41 | 6.08 / 6.03 / 3.41 |
| imdb · MultinomialNB | 220.56 / 195.14 / 187.86 | 81.08 / 56.03 / 2.28 | 221.28 / 196.09 / 191.19 | 0.25 / 0.45 / 2.53 |
| movies · Ridge | 73.59 / 71.72 / 127.56 | 8.30 / 6.94 / 7.48 | 77.50 / 77.70 / 128.27 | 0.11 / 0.30 / 0.03 |
| adult · LogisticRegression | 131.23 / 131.09 / 160.31 | 28.83 / 28.59 / 1.08 | 146.06 / 136.30 / 160.86 | 13.61 / 4.39 / 0.03 |
| ames · Ridge | 69.58 / 69.77 / 126.08 | 4.62 / 4.91 / 4.25 | 71.12 / 70.75 / 126.14 | 0.75 / 0.17 / 0.03 |
| ecg · ExtraTreesClassifier (32 trees) | 68.95 / 69.28 / 133.05 | 1.88 / 2.06 / 1.12 | 74.69 / 74.55 / 135.55 | 5.00 / 5.02 / 2.45 |
| energy · Ridge fold1 | 62.22 / 62.91 / 119.00 | 0.70 / 0.83 / 0.19 | 62.45 / 63.12 / 119.08 | 0.14 / 0.14 / 0.05 |
| energy · Ridge fold2 | 62.75 / 62.53 / 118.69 | 0.72 / 0.83 / 0.17 | 62.95 / 62.75 / 118.78 | 0.12 / 0.12 / 0.05 |
| energy · Ridge fold3 | 62.67 / 62.77 / 119.16 | 0.70 / 0.73 / 0.20 | 62.89 / 62.97 / 119.23 | 0.14 / 0.11 / 0.03 |
| energy · Ridge fold4 | 62.52 / 62.88 / 118.98 | 0.70 / 0.75 / 0.17 | 62.73 / 63.08 / 119.05 | 0.14 / 0.11 / 0.03 |
| energy · Ridge fold5 | 62.34 / 63.11 / 119.08 | 0.69 / 0.83 / 0.17 | 62.55 / 63.33 / 119.14 | 0.12 / 0.11 / 0.03 |
| thyroid · IsolationForest (64 trees) seed42 | 63.20 / 63.25 / 128.41 | 0.98 / 0.97 / 1.75 | 63.41 / 63.52 / 128.66 | 0.14 / 0.17 / 0.17 |
| thyroid · IsolationForest (64 trees) seed43 | 62.81 / 62.58 / 128.27 | 0.75 / 0.83 / 1.62 | 63.03 / 63.08 / 128.53 | 0.16 / 0.16 / 0.12 |
| thyroid · IsolationForest (64 trees) seed44 | 62.52 / 62.59 / 128.30 | 0.94 / 0.84 / 1.61 | 62.98 / 63.11 / 128.45 | 0.14 / 0.17 / 0.11 |
| shuttle · IsolationForest (64 trees) seed42 | 69.25 / 68.81 / 134.69 | 3.48 / 3.50 / 4.69 | 70.22 / 69.84 / 135.03 | 0.91 / 0.94 / 0.28 |
| shuttle · IsolationForest (64 trees) seed43 | 68.39 / 68.70 / 134.16 | 3.48 / 3.52 / 4.38 | 69.36 / 69.73 / 135.45 | 0.91 / 0.95 / 0.08 |
| shuttle · IsolationForest (64 trees) seed44 | 68.25 / 68.62 / 134.23 | 3.44 / 3.48 / 4.34 | 69.14 / 69.62 / 136.31 | 0.83 / 0.92 / 0.05 |
| veterans · LogisticRegression fold1 | 65.05 / 65.14 / 119.78 | 2.39 / 2.48 / 0.44 | 66.05 / 67.75 / 119.81 | 0.17 / 0.16 / 0.03 |
| veterans · LogisticRegression fold2 | 64.72 / 64.67 / 119.94 | 2.09 / 2.23 / 0.72 | 64.95 / 64.95 / 119.97 | 0.14 / 0.16 / 0.03 |
| veterans · LogisticRegression fold3 | 65.14 / 64.98 / 120.16 | 2.28 / 2.22 / 0.67 | 66.50 / 66.33 / 120.28 | 0.14 / 0.16 / 0.03 |
| veterans · LogisticRegression fold4 | 64.97 / 64.98 / 120.09 | 2.09 / 2.20 / 0.70 | 65.41 / 66.20 / 120.16 | 0.14 / 0.16 / 0.05 |
| veterans · LogisticRegression fold5 | 64.89 / 65.20 / 119.78 | 1.98 / 2.41 / 0.69 | 65.12 / 66.58 / 119.81 | 0.14 / 0.16 / 0.03 |
| digits · KMeans seed42 | 65.52 / 65.08 / 129.64 | 1.78 / 1.73 / 1.02 | 65.78 / 66.25 / 130.59 | 0.19 / 0.19 / 0.03 |
| digits · KMeans seed43 | 65.28 / 65.33 / 129.12 | 1.72 / 1.75 / 1.31 | 65.56 / 65.61 / 129.34 | 0.20 / 0.19 / 0.03 |
| digits · KMeans seed44 | 65.23 / 65.00 / 129.11 | 1.72 / 1.72 / 1.28 | 65.52 / 65.28 / 129.17 | 0.19 / 0.19 / 0.03 |
| mnist · KMeans pixels | 842.27 / 842.38 / 911.31 | 361.94 / 361.47 / 364.84 | 902.39 / 903.34 / 911.39 | 60.05 / 60.14 / 0.05 |
| mnist · KMeans PCA32 | 95.83 / 95.72 / 160.11 | 16.66 / 16.70 / 15.03 | 99.62 / 99.00 / 160.88 | 2.75 / 2.73 / 0.03 |
| cifar · RidgeClassifier | 381.41 / 230.91 / 366.81 | 230.91 / 80.70 / 160.02 | 366.67 / 245.91 / 366.89 | 29.50 / 14.91 / 0.08 |
| esc · RidgeClassifier fold1 | 70.50 / 66.80 / 124.95 | 7.08 / 3.44 / 4.72 | 70.78 / 67.08 / 125.02 | 0.23 / 0.20 / 0.06 |
| esc · RidgeClassifier fold2 | 70.45 / 66.72 / 125.02 | 7.06 / 3.45 / 4.73 | 71.53 / 67.02 / 125.09 | 0.89 / 0.23 / 0.06 |
| esc · RidgeClassifier fold3 | 70.34 / 67.16 / 125.03 | 7.06 / 3.41 / 4.78 | 70.62 / 67.44 / 125.09 | 0.23 / 0.20 / 0.06 |
| esc · RidgeClassifier fold4 | 70.47 / 66.95 / 125.03 | 7.05 / 3.39 / 4.70 | 70.73 / 70.38 / 125.11 | 0.22 / 0.80 / 0.06 |
| esc · RidgeClassifier fold5 | 70.44 / 66.75 / 126.77 | 7.11 / 3.41 / 6.20 | 70.70 / 67.05 / 126.83 | 0.22 / 0.22 / 0.06 |
| mol · ExtraTreesClassifier (32 trees) | 133.47 / 131.06 / 180.06 | 37.86 / 34.89 / 19.61 | 138.28 / 135.64 / 182.31 | 3.97 / 3.97 / 0.31 |
| arxiv · RidgeClassifier | 528.55 / 323.19 / 522.56 | 328.80 / 124.05 / 267.83 | 532.05 / 323.70 / 522.61 | 0.22 / 0.23 / 0.05 |
| beir · TfidfTransformer | 91.17 / 92.27 / 127.92 | 22.64 / 23.70 / 11.94 | 147.95 / 147.88 / 182.69 | 54.75 / 54.67 / 54.73 |
| credit · LogisticRegression | 192.64 / 193.12 / 194.67 | 61.80 / 62.22 / 6.81 | 206.73 / 198.80 / 200.81 | 14.03 / 4.22 / 0.42 |
| ieee · LogisticRegression | 370.05 / 369.59 / 295.41 | 143.08 / 143.36 / 12.12 | 403.69 / 376.62 / 297.28 | 33.56 / 6.05 / 1.84 |
| porto · LogisticRegression | 552.45 / 552.22 / 396.73 | 224.08 / 224.22 / 11.88 | 606.33 / 558.34 / 398.95 | 53.81 / 6.06 / 2.20 |
| santander · LogisticRegression | 620.97 / 620.77 / 430.95 | 251.67 / 251.75 / 4.94 | 684.80 / 625.59 / 431.03 | 61.38 / 4.77 / 0.08 |
| olist · LogisticRegression | 107.67 / 107.77 / 142.86 | 23.22 / 23.31 / 2.61 | 110.44 / 110.56 / 142.89 | 2.70 / 2.73 / 0.03 |
| rossmann · Ridge | 327.73 / 285.17 / 320.36 | 179.03 / 136.25 / 114.91 | 337.28 / 294.00 / 320.80 | 9.47 / 8.75 / 0.39 |
| amazon · Ridge | 79.45 / 79.72 / 134.44 | 6.95 / 7.11 / 5.31 | 84.88 / 85.16 / 134.95 | 5.33 / 5.34 / 0.48 |
| m5 · Ridge | 147.48 / 114.70 / 170.55 | 53.47 / 20.64 / 19.78 | 147.72 / 114.92 / 177.16 | 0.12 / 0.12 / 6.58 |
| taxi · Ridge | 435.17 / 331.27 / 406.55 | 242.48 / 138.72 / 157.58 | 410.50 / 342.36 / 364.31 | 38.23 / 10.97 / 27.03 |

## Worker CPU time

Process CPU time across all worker threads during the same calls, excluding warm-up. The main table uses elapsed time.

The CPU clock brackets the elapsed interval. Its reported resolution is 1 µs. Very short calls can include appreciable clock overhead. CPU time can exceed elapsed time.

How often did new Rust use less time on the 69 batch cases? Both requires lower elapsed and CPU time on the same case. Ties count for neither clock. Joint wins above use elapsed time.

| Reference | Phase | Lower elapsed | Lower CPU | Both |
|---|---|---:|---:|---:|
| scikit-learn | Fit | 43 | 45 | 43 |
| scikit-learn | Response | 51 | 51 | 51 |
| Old Rust | Fit | 58 | 58 | 57 |
| Old Rust | Response | 54 | 55 | 53 |

CPU times in milliseconds, **old Rust / new Rust / Python**.

| Case | Fit CPU ms | Response CPU ms |
|---|---:|---:|
| cancer · LogisticRegression | 0.323 / 0.226 / 1.200 | 0.015 / 0.013 / 0.061 |
| cancer · ExtraTreesClassifier (32 trees) | 4.510 / 1.935 / 12.683 | 0.294 / 0.097 / 0.893 |
| cancer · HistGradientBoostingClassifier | 3.899 / 3.697 / 9.744 | 0.040 / 0.084 / 0.194 |
| concrete · Ridge | 0.036 / 0.037 / 0.321 | 0.006 / 0.005 / 0.062 |
| concrete · ExtraTreesRegressor (32 trees) | 22.927 / 21.742 / 34.283 | 1.121 / 0.209 / 1.582 |
| concrete · HistGradientBoostingRegressor | 4.514 / 3.281 / 9.847 | 0.237 / 0.168 / 0.440 |
| bike · Ridge | 0.350 / 0.316 / 0.873 | 0.026 / 0.026 / 0.127 |
| bike · Ridge calendar | 5.108 / 5.078 / 2.064 | 0.122 / 0.119 / 0.140 |
| bike · ExtraTreesRegressor (32 trees) | 218.247 / 221.366 / 183.718 | 15.600 / 3.418 / 4.088 |
| bike · HistGradientBoostingRegressor | 59.135 / 30.968 / 28.551 | 0.371 / 0.381 / 1.835 |
| housing · Ridge | 0.825 / 0.723 / 0.744 | 0.049 / 0.045 / 0.097 |
| housing · ExtraTreesRegressor (32 trees) | 683.262 / 653.288 / 449.257 | 23.407 / 6.156 / 16.419 |
| housing · HistGradientBoostingRegressor | 76.492 / 40.835 / 41.622 | 1.008 / 1.081 / 4.463 |
| bank · LogisticRegression | 17.995 / 11.917 / 9.381 | 0.546 / 0.198 / 0.191 |
| bank · ExtraTreesClassifier (32 trees) | 1,268.510 / 446.201 / 501.478 | 32.905 / 8.723 / 22.812 |
| bank · HistGradientBoostingClassifier | 574.502 / 345.298 / 350.327 | 2.332 / 2.229 / 12.489 |
| fraud · LogisticRegression | 206.773 / 101.114 / 82.541 | 1.909 / 0.957 / 0.826 |
| fraud · ExtraTreesClassifier (32 trees) | 6,344.343 / 1,694.049 / 3,301.380 | 212.473 / 49.005 / 90.689 |
| fraud · HistGradientBoostingClassifier | 1,525.764 / 1,192.330 / 818.242 | 18.817 / 19.105 / 32.752 |
| har · LogisticRegression | 3,793.811 / 827.714 / 310.766 | 9.840 / 1.788 / 0.968 |
| har · ExtraTreesClassifier (32 trees) | 527.615 / 372.858 / 359.409 | 13.250 / 6.566 / 7.782 |
| har · HistGradientBoostingClassifier | 3,325.312 / 3,104.476 / 2,493.700 | 6.650 / 7.489 / 13.323 |
| cover · LogisticRegression | 40,657.229 / 11,909.864 / 12,563.784 | 53.309 / 15.380 / 17.517 |
| fashion · RidgeClassifier | 52,684.139 / 199.406 / 254.944 | 17.242 / 4.473 / 3.896 |
| news · MultinomialNB | 11.350 / 10.205 / 26.399 | 63.262 / 21.646 / 15.963 |
| imdb · MultinomialNB | 12.370 / 12.322 / 13.101 | 27.720 / 14.158 / 22.447 |
| movies · Ridge | 161.154 / 164.296 / 45.124 | 0.278 / 0.251 / 0.183 |
| adult · LogisticRegression | 179.645 / 76.765 / 80.656 | 2.667 / 1.209 / 1.136 |
| ames · Ridge | 11.299 / 11.594 / 3.344 | 0.114 / 0.071 / 0.158 |
| ecg · ExtraTreesClassifier (32 trees) | 13.556 / 7.361 / 27.456 | 12.998 / 5.835 / 7.365 |
| energy · Ridge fold1 | 0.119 / 0.055 / 0.803 | 0.009 / 0.012 / 0.366 |
| energy · Ridge fold2 | 0.144 / 0.061 / 0.646 | 0.022 / 0.019 / 0.124 |
| energy · Ridge fold3 | 0.226 / 0.069 / 0.655 | 0.041 / 0.042 / 0.107 |
| energy · Ridge fold4 | 0.163 / 0.066 / 0.916 | 0.014 / 0.016 / 0.199 |
| energy · Ridge fold5 | 0.144 / 0.067 / 0.689 | 0.013 / 0.009 / 0.169 |
| thyroid · IsolationForest (64 trees) seed42 | 1.256 / 1.310 / 56.889 | 6.002 / 1.685 / 6.838 |
| thyroid · IsolationForest (64 trees) seed43 | 1.225 / 1.300 / 49.803 | 5.274 / 1.556 / 7.190 |
| thyroid · IsolationForest (64 trees) seed44 | 1.296 / 1.224 / 51.132 | 5.608 / 1.618 / 6.875 |
| shuttle · IsolationForest (64 trees) seed42 | 1.652 / 1.809 / 56.358 | 42.343 / 10.888 / 29.873 |
| shuttle · IsolationForest (64 trees) seed43 | 1.841 / 1.533 / 55.925 | 38.712 / 12.082 / 29.355 |
| shuttle · IsolationForest (64 trees) seed44 | 1.505 / 1.446 / 76.511 | 38.047 / 11.851 / 33.160 |
| veterans · LogisticRegression fold1 | 3.773 / 4.124 / 3.984 | 0.019 / 0.033 / 0.175 |
| veterans · LogisticRegression fold2 | 3.703 / 3.761 / 3.917 | 0.010 / 0.018 / 0.235 |
| veterans · LogisticRegression fold3 | 4.120 / 3.747 / 4.146 | 0.028 / 0.019 / 0.196 |
| veterans · LogisticRegression fold4 | 4.409 / 4.192 / 7.388 | 0.028 / 0.027 / 0.252 |
| veterans · LogisticRegression fold5 | 3.677 / 4.223 / 5.002 | 0.025 / 0.059 / 0.414 |
| digits · KMeans seed42 | 13.194 / 6.733 / 5.389 | 0.455 / 0.259 / 0.286 |
| digits · KMeans seed43 | 9.068 / 4.364 / 3.003 | 0.463 / 0.226 / 0.262 |
| digits · KMeans seed44 | 10.694 / 5.108 / 3.586 | 0.433 / 0.206 / 0.172 |
| mnist · KMeans pixels | 9,370.835 / 2,046.164 / 911.198 | 54.824 / 18.977 / 5.548 |
| mnist · KMeans PCA32 | 276.294 / 137.931 / 95.162 | 1.478 / 0.692 / 0.592 |
| cifar · RidgeClassifier | 2,559.961 / 18.393 / 37.773 | 2.733 / 1.252 / 1.228 |
| esc · RidgeClassifier fold1 | 26.282 / 0.865 / 1.530 | 0.229 / 0.085 / 0.129 |
| esc · RidgeClassifier fold2 | 19.321 / 0.644 / 1.519 | 0.254 / 0.064 / 0.137 |
| esc · RidgeClassifier fold3 | 19.165 / 0.669 / 1.421 | 0.166 / 0.068 / 0.117 |
| esc · RidgeClassifier fold4 | 21.544 / 1.194 / 1.767 | 0.185 / 0.077 / 0.148 |
| esc · RidgeClassifier fold5 | 22.019 / 0.811 / 1.972 | 0.201 / 0.077 / 0.141 |
| mol · ExtraTreesClassifier (32 trees) | 3,397.281 / 659.210 / 580.702 | 17.157 / 3.889 / 7.598 |
| arxiv · RidgeClassifier | 2,046.715 / 30.041 / 48.006 | 20.370 / 8.254 / 6.163 |
| beir · TfidfTransformer | 7.347 / 7.203 / 6.016 | 88.275 / 83.220 / 86.120 |
| credit · LogisticRegression | 119.227 / 86.066 / 87.938 | 1.272 / 0.866 / 0.879 |
| ieee · LogisticRegression | 1,440.700 / 1,862.332 / 867.083 | 2.565 / 2.635 / 1.707 |
| porto · LogisticRegression | 379.678 / 201.503 / 112.993 | 4.824 / 3.097 / 2.015 |
| santander · LogisticRegression | 317.894 / 105.913 / 62.243 | 6.636 / 3.087 / 2.021 |
| olist · LogisticRegression | 25.797 / 18.575 / 14.377 | 0.220 / 0.162 / 0.173 |
| rossmann · Ridge | 1,288.588 / 50.170 / 874.509 | 0.889 / 1.018 / 0.530 |
| amazon · Ridge | 2.299 / 2.298 / 3.965 | 0.550 / 0.489 / 0.397 |
| m5 · Ridge | 108.864 / 3.354 / 4.266 | 2.937 / 1.156 / 1.167 |
| taxi · Ridge | 26,455.475 / 41.117 / 28,506.427 | 6.727 / 8.477 / 2.826 |

The interleaved streams have one CPU measurement for the entire replay.

| Case | Replay CPU ms |
|---|---:|
| electricity · GaussianNB raw | 543.203 / 314.631 / 11,912.165 |
| electricity · GaussianNB history | 306.521 / 306.595 / 9,441.911 |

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
- mnist · KMeans PCA32: PCA reconstruction MSE 0.016828; shared PCA fit and transforms 1,174.9 ms (one run); steps 30 / 30 / 30; inertia 1.55048e+06 / 1.55048e+06 / 1.55048e+06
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
| cancer · LogisticRegression | 455 / 114 × 30 | Old Rust | 0.996032 | 0.311 (0.293–0.329) | 0.009 (0.005–0.012) | 0.075 | 62.2 | 62.5 |
| cancer · LogisticRegression | 455 / 114 × 30 | New Rust | 0.996032 | 0.216 (0.210–0.223) | 0.007 (0.004–0.010) | 0.062 | 62.2 | 62.6 |
| cancer · LogisticRegression | 455 / 114 × 30 | Python | 0.996032 | 1.189 (1.139–1.239) | 0.053 (0.046–0.060) | 0.469 | 119.1 | 119.1 |
| cancer · ExtraTreesClassifier (32 trees) | 455 / 114 × 30 | Old Rust | 0.998512 | 4.506 (4.344–4.668) | 0.281 (0.263–0.300) | 2.469 | 62.9 | 63.2 |
| cancer · ExtraTreesClassifier (32 trees) | 455 / 114 × 30 | New Rust | 0.998512 | 1.901 (1.897–1.904) | 0.089 (0.073–0.105) | 0.779 | 63.0 | 63.3 |
| cancer · ExtraTreesClassifier (32 trees) | 455 / 114 × 30 | Python | 0.997024 | 12.681 (12.579–12.783) | 0.883 (0.821–0.946) | 7.748 | 127.5 | 127.6 |
| cancer · HistGradientBoostingClassifier | 455 / 114 × 30 | Old Rust | 0.996362 | 3.897 (3.816–3.977) | 0.034 (0.031–0.037) | 0.297 | 62.3 | 62.5 |
| cancer · HistGradientBoostingClassifier | 455 / 114 × 30 | New Rust | 0.996362 | 3.723 (3.654–3.793) | 0.071 (0.060–0.081) | 0.620 | 62.6 | 62.8 |
| cancer · HistGradientBoostingClassifier | 455 / 114 × 30 | Python | 0.996362 | 9.758 (9.516–9.999) | 0.186 (0.169–0.204) | 1.635 | 127.1 | 127.1 |
| concrete · Ridge | 824 / 206 × 8 | Old Rust | 9.796411 | 0.025 (0.024–0.027) | 0.005 (0.003–0.008) | 0.025 | 62.0 | 62.3 |
| concrete · Ridge | 824 / 206 × 8 | New Rust | 9.796411 | 0.027 (0.024–0.031) | 0.004 (0.003–0.005) | 0.019 | 62.0 | 62.2 |
| concrete · Ridge | 824 / 206 × 8 | Python | 9.796411 | 0.310 (0.269–0.351) | 0.054 (0.041–0.067) | 0.260 | 118.5 | 118.5 |
| concrete · ExtraTreesRegressor (32 trees) | 824 / 206 × 8 | Old Rust | 5.234042 | 22.928 (22.834–23.022) | 1.115 (0.944–1.286) | 5.414 | 65.2 | 65.5 |
| concrete · ExtraTreesRegressor (32 trees) | 824 / 206 × 8 | New Rust | 5.234042 | 21.740 (21.658–21.822) | 0.200 (0.162–0.239) | 0.972 | 65.3 | 65.5 |
| concrete · ExtraTreesRegressor (32 trees) | 824 / 206 × 8 | Python | 5.424042 | 34.343 (33.890–34.797) | 1.569 (1.492–1.647) | 7.618 | 131.0 | 131.0 |
| concrete · HistGradientBoostingRegressor | 824 / 206 × 8 | Old Rust | 5.477883 | 4.498 (4.477–4.520) | 0.227 (0.168–0.286) | 1.101 | 62.2 | 62.5 |
| concrete · HistGradientBoostingRegressor | 824 / 206 × 8 | New Rust | 5.477883 | 3.266 (3.191–3.340) | 0.158 (0.135–0.182) | 0.767 | 62.3 | 62.5 |
| concrete · HistGradientBoostingRegressor | 824 / 206 × 8 | Python | 5.477883 | 9.844 (9.687–10.000) | 0.429 (0.375–0.483) | 2.083 | 127.3 | 127.3 |
| bike · Ridge | 13,903 / 3,476 × 7 | Old Rust | 168.235735 | 0.341 (0.325–0.358) | 0.018 (0.017–0.020) | 0.005 | 64.2 | 64.4 |
| bike · Ridge | 13,903 / 3,476 × 7 | New Rust | 168.235735 | 0.301 (0.295–0.308) | 0.019 (0.015–0.022) | 0.005 | 64.1 | 64.4 |
| bike · Ridge | 13,903 / 3,476 × 7 | Python | 168.235735 | 0.880 (0.877–0.883) | 0.120 (0.105–0.136) | 0.035 | 119.1 | 119.2 |
| bike · Ridge calendar | 13,903 / 3,476 × 75 | Old Rust | 85.129493 | 5.111 (5.017–5.205) | 0.114 (0.110–0.118) | 0.033 | 81.2 | 83.7 |
| bike · Ridge calendar | 13,903 / 3,476 × 75 | New Rust | 85.129493 | 5.056 (5.022–5.089) | 0.110 (0.110–0.111) | 0.032 | 81.1 | 83.4 |
| bike · Ridge calendar | 13,903 / 3,476 × 75 | Python | 85.129493 | 2.048 (1.927–2.170) | 0.131 (0.107–0.154) | 0.038 | 136.7 | 136.8 |
| bike · ExtraTreesRegressor (32 trees) | 13,903 / 3,476 × 7 | Old Rust | 71.515774 | 218.812 (218.007–219.616) | 15.618 (15.339–15.897) | 4.493 | 80.7 | 87.5 |
| bike · ExtraTreesRegressor (32 trees) | 13,903 / 3,476 × 7 | New Rust | 71.515774 | 223.192 (209.868–236.515) | 3.397 (3.380–3.414) | 0.977 | 80.7 | 92.8 |
| bike · ExtraTreesRegressor (32 trees) | 13,903 / 3,476 × 7 | Python | 71.675632 | 184.001 (183.037–184.965) | 4.076 (4.019–4.133) | 1.173 | 156.3 | 157.2 |
| bike · HistGradientBoostingRegressor | 13,903 / 3,476 × 7 | Old Rust | 74.225283 | 59.319 (59.310–59.327) | 0.361 (0.344–0.379) | 0.104 | 64.6 | 65.2 |
| bike · HistGradientBoostingRegressor | 13,903 / 3,476 × 7 | New Rust | 74.225283 | 31.039 (30.983–31.095) | 0.370 (0.350–0.389) | 0.106 | 64.6 | 65.0 |
| bike · HistGradientBoostingRegressor | 13,903 / 3,476 × 7 | Python | 74.225283 | 28.571 (28.171–28.971) | 1.853 (1.779–1.927) | 0.533 | 127.6 | 127.7 |
| housing · Ridge | 16,512 / 4,128 × 13 | Old Rust | 70056.110058 | 0.802 (0.738–0.867) | 0.039 (0.036–0.042) | 0.009 | 66.4 | 68.2 |
| housing · Ridge | 16,512 / 4,128 × 13 | New Rust | 70056.110058 | 0.705 (0.703–0.708) | 0.037 (0.034–0.041) | 0.009 | 66.2 | 66.6 |
| housing · Ridge | 16,512 / 4,128 × 13 | Python | 70056.110058 | 0.731 (0.682–0.781) | 0.096 (0.071–0.121) | 0.023 | 122.3 | 122.4 |
| housing · ExtraTreesRegressor (32 trees) | 16,512 / 4,128 × 13 | Old Rust | 56490.403819 | 685.096 (649.978–720.214) | 23.537 (22.030–25.044) | 5.702 | 84.5 | 95.8 |
| housing · ExtraTreesRegressor (32 trees) | 16,512 / 4,128 × 13 | New Rust | 56490.403819 | 654.533 (653.784–655.283) | 6.129 (5.778–6.481) | 1.485 | 83.4 | 88.6 |
| housing · ExtraTreesRegressor (32 trees) | 16,512 / 4,128 × 13 | Python | 55111.230519 | 449.924 (449.347–450.502) | 16.453 (16.130–16.776) | 3.986 | 167.0 | 170.6 |
| housing · HistGradientBoostingRegressor | 16,512 / 4,128 × 13 | Old Rust | 56578.521862 | 76.810 (76.678–76.941) | 1.007 (0.978–1.035) | 0.244 | 66.8 | 67.5 |
| housing · HistGradientBoostingRegressor | 16,512 / 4,128 × 13 | New Rust | 56578.521862 | 40.880 (40.705–41.056) | 1.072 (1.031–1.114) | 0.260 | 67.1 | 67.5 |
| housing · HistGradientBoostingRegressor | 16,512 / 4,128 × 13 | Python | 56578.521866 | 41.770 (40.223–43.316) | 4.492 (4.442–4.542) | 1.088 | 129.6 | 129.7 |
| bank · LogisticRegression | 36,168 / 9,043 × 50 | Old Rust | 0.410906 | 17.951 (17.885–18.017) | 0.522 (0.316–0.729) | 0.058 | 95.5 | 99.2 |
| bank · LogisticRegression | 36,168 / 9,043 × 50 | New Rust | 0.410906 | 11.875 (11.836–11.913) | 0.182 (0.179–0.185) | 0.020 | 95.5 | 99.3 |
| bank · LogisticRegression | 36,168 / 9,043 × 50 | Python | 0.410914 | 9.379 (9.274–9.484) | 0.180 (0.169–0.191) | 0.020 | 136.8 | 137.2 |
| bank · ExtraTreesClassifier (32 trees) | 36,168 / 9,043 × 50 | Old Rust | 0.428640 | 1,270.542 (1,239.234–1,301.849) | 32.925 (32.263–33.587) | 3.641 | 103.3 | 109.0 |
| bank · ExtraTreesClassifier (32 trees) | 36,168 / 9,043 × 50 | New Rust | 0.428640 | 446.824 (444.232–449.415) | 8.712 (8.614–8.810) | 0.963 | 102.8 | 108.4 |
| bank · ExtraTreesClassifier (32 trees) | 36,168 / 9,043 × 50 | Python | 0.429022 | 502.386 (495.087–509.685) | 22.839 (22.537–23.141) | 2.526 | 166.3 | 168.1 |
| bank · HistGradientBoostingClassifier | 36,168 / 9,043 × 50 | Old Rust | 0.460730 | 576.218 (568.242–584.194) | 2.366 (2.345–2.387) | 0.262 | 98.6 | 102.9 |
| bank · HistGradientBoostingClassifier | 36,168 / 9,043 × 50 | New Rust | 0.460730 | 346.596 (332.937–360.255) | 2.217 (2.147–2.286) | 0.245 | 100.2 | 104.3 |
| bank · HistGradientBoostingClassifier | 36,168 / 9,043 × 50 | Python | 0.460730 | 350.994 (349.225–352.764) | 12.495 (12.453–12.537) | 1.382 | 149.9 | 150.0 |
| fraud · LogisticRegression | 227,845 / 56,962 × 30 | Old Rust | 0.737544 | 211.424 (210.843–212.006) | 1.884 (1.848–1.921) | 0.033 | 191.4 | 208.2 |
| fraud · LogisticRegression | 227,845 / 56,962 × 30 | New Rust | 0.737544 | 101.160 (101.108–101.211) | 0.915 (0.854–0.976) | 0.016 | 191.3 | 196.9 |
| fraud · LogisticRegression | 227,845 / 56,962 × 30 | Python | 0.740412 | 82.625 (81.319–83.930) | 0.808 (0.768–0.848) | 0.014 | 194.4 | 194.7 |
| fraud · ExtraTreesClassifier (32 trees) | 227,845 / 56,962 × 30 | Old Rust | 0.785131 | 6,361.899 (6,287.193–6,436.604) | 212.855 (210.278–215.431) | 3.737 | 203.2 | 220.7 |
| fraud · ExtraTreesClassifier (32 trees) | 227,845 / 56,962 × 30 | New Rust | 0.785131 | 1,697.048 (1,671.629–1,722.466) | 49.044 (48.538–49.550) | 0.861 | 201.2 | 217.0 |
| fraud · ExtraTreesClassifier (32 trees) | 227,845 / 56,962 × 30 | Python | 0.795105 | 3,308.788 (3,262.102–3,355.474) | 90.965 (90.858–91.073) | 1.597 | 246.5 | 254.0 |
| fraud · HistGradientBoostingClassifier | 227,845 / 56,962 × 30 | Old Rust | 0.722263 | 1,530.326 (1,471.626–1,589.026) | 18.832 (18.756–18.908) | 0.331 | 206.4 | 223.9 |
| fraud · HistGradientBoostingClassifier | 227,845 / 56,962 × 30 | New Rust | 0.722263 | 1,198.846 (1,101.068–1,296.624) | 19.233 (19.107–19.358) | 0.338 | 205.8 | 223.1 |
| fraud · HistGradientBoostingClassifier | 227,845 / 56,962 × 30 | Python | 0.722263 | 831.813 (792.354–871.272) | 33.224 (31.650–34.798) | 0.583 | 265.8 | 272.8 |
| har · LogisticRegression | 7,352 / 2,947 × 561 | Old Rust | 0.954473 | 3,806.875 (3,705.463–3,908.286) | 9.818 (9.558–10.078) | 3.332 | 139.0 | 152.0 |
| har · LogisticRegression | 7,352 / 2,947 × 561 | New Rust | 0.954473 | 834.356 (811.143–857.570) | 1.757 (1.755–1.758) | 0.596 | 138.7 | 143.7 |
| har · LogisticRegression | 7,352 / 2,947 × 561 | Python | 0.954675 | 311.303 (297.900–324.706) | 0.955 (0.910–1.000) | 0.324 | 165.6 | 165.6 |
| har · ExtraTreesClassifier (32 trees) | 7,352 / 2,947 × 561 | Old Rust | 0.926774 | 528.604 (523.285–533.923) | 13.262 (12.472–14.053) | 4.500 | 142.1 | 155.5 |
| har · ExtraTreesClassifier (32 trees) | 7,352 / 2,947 × 561 | New Rust | 0.926774 | 373.698 (371.543–375.852) | 6.546 (6.407–6.684) | 2.221 | 142.2 | 155.2 |
| har · ExtraTreesClassifier (32 trees) | 7,352 / 2,947 × 561 | Python | 0.929380 | 360.415 (338.969–381.861) | 7.775 (7.650–7.900) | 2.638 | 193.4 | 200.2 |
| har · HistGradientBoostingClassifier | 7,352 / 2,947 × 561 | Old Rust | 0.928265 | 3,331.312 (3,302.047–3,360.577) | 6.646 (6.356–6.935) | 2.255 | 144.5 | 157.5 |
| har · HistGradientBoostingClassifier | 7,352 / 2,947 × 561 | New Rust | 0.928265 | 3,111.483 (3,023.691–3,199.275) | 7.572 (7.553–7.592) | 2.570 | 144.4 | 157.6 |
| har · HistGradientBoostingClassifier | 7,352 / 2,947 × 561 | Python | 0.927594 | 2,499.098 (2,491.151–2,507.046) | 13.314 (13.120–13.507) | 4.518 | 201.1 | 201.2 |
| cover · LogisticRegression | 464,809 / 116,203 × 54 | Old Rust | 0.723579 | 40,944.370 (39,336.929–42,551.812) | 53.445 (51.072–55.818) | 0.460 | 517.8 | 571.8 |
| cover · LogisticRegression | 464,809 / 116,203 × 54 | New Rust | 0.723579 | 12,033.813 (11,130.932–12,936.695) | 15.342 (15.230–15.455) | 0.132 | 516.7 | 528.0 |
| cover · LogisticRegression | 464,809 / 116,203 × 54 | Python | 0.723458 | 12,729.493 (11,806.861–13,652.124) | 17.585 (17.179–17.990) | 0.151 | 424.1 | 437.0 |
| fashion · RidgeClassifier | 60,000 / 10,000 × 784 | Old Rust | 0.811200 | 57,178.374 (55,972.091–58,384.656) | 59.570 (25.755–93.385) | 5.957 | 1569.8 | 1609.0 |
| fashion · RidgeClassifier | 60,000 / 10,000 × 784 | New Rust | 0.811200 | 199.879 (198.490–201.267) | 4.463 (4.438–4.488) | 0.446 | 859.2 | 859.6 |
| fashion · RidgeClassifier | 60,000 / 10,000 × 784 | Python | 0.811200 | 256.249 (253.511–258.986) | 3.880 (3.677–4.084) | 0.388 | 1292.4 | 1292.5 |
| news · MultinomialNB | 11,314 / 7,532 × 39,423 | Old Rust | 0.671604 | 24.035 (12.847–35.222) | 96.700 (81.538–111.863) | 12.839 | 113.0 | 119.1 |
| news · MultinomialNB | 11,314 / 7,532 × 39,423 | New Rust | 0.671604 | 12.044 (9.994–14.093) | 28.368 (25.721–31.016) | 3.766 | 113.2 | 119.5 |
| news · MultinomialNB | 11,314 / 7,532 × 39,423 | Python | 0.671604 | 29.090 (26.858–31.322) | 19.156 (16.633–21.678) | 2.543 | 155.0 | 158.4 |
| imdb · MultinomialNB | 25,000 / 25,000 × 44,798 | Old Rust | 0.818960 | 12.740 (12.456–13.025) | 30.905 (29.363–32.447) | 1.236 | 220.6 | 221.3 |
| imdb · MultinomialNB | 25,000 / 25,000 × 44,798 | New Rust | 0.818960 | 31.173 (17.149–45.198) | 26.788 (26.713–26.864) | 1.072 | 195.1 | 196.1 |
| imdb · MultinomialNB | 25,000 / 25,000 × 44,798 | Python | 0.818960 | 20.458 (14.415–26.501) | 44.551 (29.947–59.154) | 1.782 | 187.9 | 191.2 |
| movies · Ridge | 80,000 / 20,000 × 2,593 | Old Rust | 0.953641 | 232.443 (194.720–270.167) | 0.292 (0.227–0.356) | 0.015 | 73.6 | 77.5 |
| movies · Ridge | 80,000 / 20,000 × 2,593 | New Rust | 0.953641 | 300.950 (250.314–351.587) | 0.239 (0.233–0.245) | 0.012 | 71.7 | 77.7 |
| movies · Ridge | 80,000 / 20,000 × 2,593 | Python | 0.953641 | 58.517 (53.150–63.884) | 0.182 (0.145–0.219) | 0.009 | 127.6 | 128.3 |
| adult · LogisticRegression | 32,561 / 16,281 × 108 | Old Rust | 0.904374 | 241.900 (185.062–298.739) | 11.476 (4.415–18.536) | 0.705 | 131.2 | 146.1 |
| adult · LogisticRegression | 32,561 / 16,281 × 108 | New Rust | 0.904374 | 88.656 (78.975–98.337) | 1.274 (1.206–1.342) | 0.078 | 131.1 | 136.3 |
| adult · LogisticRegression | 32,561 / 16,281 × 108 | Python | 0.904367 | 171.236 (164.441–178.030) | 1.198 (1.010–1.386) | 0.074 | 160.3 | 160.9 |
| ames · Ridge | 1,168 / 292 × 301 | Old Rust | 0.125223 | 11.744 (11.145–12.342) | 0.082 (0.060–0.103) | 0.279 | 69.6 | 71.1 |
| ames · Ridge | 1,168 / 292 × 301 | New Rust | 0.125223 | 12.241 (12.157–12.326) | 0.068 (0.059–0.076) | 0.232 | 69.8 | 70.8 |
| ames · Ridge | 1,168 / 292 × 301 | Python | 0.125223 | 3.324 (3.249–3.399) | 0.140 (0.119–0.162) | 0.481 | 126.1 | 126.1 |
| ecg · ExtraTreesClassifier (32 trees) | 500 / 4,500 × 140 | Old Rust | 0.541781 | 14.280 (14.134–14.427) | 13.891 (13.665–14.117) | 3.087 | 69.0 | 74.7 |
| ecg · ExtraTreesClassifier (32 trees) | 500 / 4,500 × 140 | New Rust | 0.541781 | 7.485 (7.346–7.623) | 6.766 (6.003–7.530) | 1.504 | 69.3 | 74.5 |
| ecg · ExtraTreesClassifier (32 trees) | 500 / 4,500 × 140 | Python | 0.558710 | 27.597 (27.079–28.115) | 7.369 (7.313–7.426) | 1.638 | 133.0 | 135.5 |
| energy · Ridge fold1 | 576 / 192 × 8 | Old Rust | 3.760723 | 0.116 (0.104–0.128) | 0.007 (0.005–0.008) | 0.035 | 62.2 | 62.5 |
| energy · Ridge fold1 | 576 / 192 × 8 | New Rust | 3.760723 | 0.052 (0.036–0.067) | 0.010 (0.006–0.014) | 0.052 | 62.9 | 63.1 |
| energy · Ridge fold1 | 576 / 192 × 8 | Python | 3.760723 | 0.773 (0.622–0.923) | 0.491 (0.364–0.618) | 2.557 | 119.0 | 119.1 |
| energy · Ridge fold2 | 576 / 192 × 8 | Old Rust | 3.887301 | 0.140 (0.110–0.171) | 0.018 (0.005–0.032) | 0.096 | 62.8 | 63.0 |
| energy · Ridge fold2 | 576 / 192 × 8 | New Rust | 3.887301 | 0.059 (0.036–0.081) | 0.017 (0.006–0.028) | 0.089 | 62.5 | 62.8 |
| energy · Ridge fold2 | 576 / 192 × 8 | Python | 3.887301 | 0.626 (0.514–0.738) | 0.112 (0.070–0.154) | 0.583 | 118.7 | 118.8 |
| energy · Ridge fold3 | 640 / 128 × 8 | Old Rust | 1.834645 | 0.483 (0.189–0.777) | 0.056 (0.007–0.104) | 0.435 | 62.7 | 62.9 |
| energy · Ridge fold3 | 640 / 128 × 8 | New Rust | 1.835323 | 0.074 (0.051–0.096) | 0.056 (0.013–0.100) | 0.441 | 62.8 | 63.0 |
| energy · Ridge fold3 | 640 / 128 × 8 | Python | 1.835323 | 0.661 (0.656–0.666) | 0.092 (0.063–0.121) | 0.721 | 119.2 | 119.2 |
| energy · Ridge fold4 | 640 / 128 × 8 | Old Rust | 5.781733 | 0.143 (0.115–0.172) | 0.012 (0.005–0.019) | 0.093 | 62.5 | 62.7 |
| energy · Ridge fold4 | 640 / 128 × 8 | New Rust | 5.781733 | 0.063 (0.039–0.087) | 0.013 (0.005–0.021) | 0.102 | 62.9 | 63.1 |
| energy · Ridge fold4 | 640 / 128 × 8 | Python | 5.781733 | 1.026 (0.827–1.224) | 0.278 (0.111–0.446) | 2.176 | 119.0 | 119.0 |
| energy · Ridge fold5 | 640 / 128 × 8 | Old Rust | 6.777532 | 0.137 (0.117–0.157) | 0.011 (0.005–0.016) | 0.083 | 62.3 | 62.5 |
| energy · Ridge fold5 | 640 / 128 × 8 | New Rust | 6.777532 | 0.062 (0.046–0.077) | 0.008 (0.004–0.012) | 0.062 | 63.1 | 63.3 |
| energy · Ridge fold5 | 640 / 128 × 8 | Python | 6.777532 | 0.684 (0.532–0.836) | 0.171 (0.083–0.259) | 1.336 | 119.1 | 119.1 |
| thyroid · IsolationForest (64 trees) seed42 | 5,744 / 1,456 × 6 | Old Rust | 0.285304 | 1.260 (1.231–1.289) | 7.316 (6.412–8.221) | 5.025 | 63.2 | 63.4 |
| thyroid · IsolationForest (64 trees) seed42 | 5,744 / 1,456 × 6 | New Rust | 0.285304 | 1.309 (1.228–1.390) | 2.023 (1.697–2.348) | 1.389 | 63.2 | 63.5 |
| thyroid · IsolationForest (64 trees) seed42 | 5,744 / 1,456 × 6 | Python | 0.331932 | 59.133 (58.893–59.374) | 6.854 (6.698–7.010) | 4.707 | 128.4 | 128.7 |
| thyroid · IsolationForest (64 trees) seed43 | 5,766 / 1,434 × 6 | Old Rust | 0.307204 | 1.259 (1.180–1.337) | 5.354 (5.246–5.461) | 3.733 | 62.8 | 63.0 |
| thyroid · IsolationForest (64 trees) seed43 | 5,766 / 1,434 × 6 | New Rust | 0.307204 | 1.413 (1.336–1.489) | 1.554 (1.546–1.563) | 1.084 | 62.6 | 63.1 |
| thyroid · IsolationForest (64 trees) seed43 | 5,766 / 1,434 × 6 | Python | 0.350106 | 50.306 (49.121–51.492) | 7.412 (7.000–7.824) | 5.169 | 128.3 | 128.5 |
| thyroid · IsolationForest (64 trees) seed44 | 5,758 / 1,442 × 6 | Old Rust | 0.330511 | 1.401 (1.229–1.573) | 5.657 (5.565–5.748) | 3.923 | 62.5 | 63.0 |
| thyroid · IsolationForest (64 trees) seed44 | 5,758 / 1,442 × 6 | New Rust | 0.330511 | 1.255 (1.193–1.317) | 1.618 (1.601–1.636) | 1.122 | 62.6 | 63.1 |
| thyroid · IsolationForest (64 trees) seed44 | 5,758 / 1,442 × 6 | Python | 0.319259 | 52.650 (51.623–53.677) | 6.891 (6.869–6.913) | 4.779 | 128.3 | 128.5 |
| shuttle · IsolationForest (64 trees) seed42 | 39,278 / 9,819 × 9 | Old Rust | 0.977413 | 1.985 (1.667–2.304) | 90.234 (64.912–115.557) | 9.190 | 69.2 | 70.2 |
| shuttle · IsolationForest (64 trees) seed42 | 39,278 / 9,819 × 9 | New Rust | 0.977413 | 1.993 (1.637–2.349) | 11.136 (10.766–11.506) | 1.134 | 68.8 | 69.8 |
| shuttle · IsolationForest (64 trees) seed42 | 39,278 / 9,819 × 9 | Python | 0.984915 | 57.498 (55.453–59.544) | 30.287 (30.077–30.497) | 3.085 | 134.7 | 135.0 |
| shuttle · IsolationForest (64 trees) seed43 | 39,278 / 9,819 × 9 | Old Rust | 0.970213 | 1.896 (1.599–2.192) | 39.562 (39.122–40.001) | 4.029 | 68.4 | 69.4 |
| shuttle · IsolationForest (64 trees) seed43 | 39,278 / 9,819 × 9 | New Rust | 0.970213 | 1.528 (1.515–1.542) | 13.620 (13.262–13.979) | 1.387 | 68.7 | 69.7 |
| shuttle · IsolationForest (64 trees) seed43 | 39,278 / 9,819 × 9 | Python | 0.966294 | 56.280 (54.302–58.259) | 31.975 (28.365–35.585) | 3.256 | 134.2 | 135.5 |
| shuttle · IsolationForest (64 trees) seed44 | 39,278 / 9,819 × 9 | Old Rust | 0.979068 | 1.514 (1.485–1.542) | 38.603 (38.194–39.012) | 3.931 | 68.2 | 69.1 |
| shuttle · IsolationForest (64 trees) seed44 | 39,278 / 9,819 × 9 | New Rust | 0.979068 | 1.446 (1.435–1.456) | 12.195 (11.936–12.454) | 1.242 | 68.6 | 69.6 |
| shuttle · IsolationForest (64 trees) seed44 | 39,278 / 9,819 × 9 | Python | 0.959005 | 106.214 (94.112–118.317) | 35.638 (35.067–36.209) | 3.630 | 134.2 | 136.3 |
| veterans · LogisticRegression fold1 | 11,124 / 28 × 11 | Old Rust | 0.676966 | 4.177 (3.904–4.450) | 0.008 (0.005–0.011) | 0.275 | 65.0 | 66.0 |
| veterans · LogisticRegression fold1 | 11,124 / 28 × 11 | New Rust | 0.676966 | 5.175 (4.927–5.423) | 0.035 (0.012–0.058) | 1.252 | 65.1 | 67.8 |
| veterans · LogisticRegression fold1 | 11,124 / 28 × 11 | Python | 0.676966 | 4.129 (4.065–4.194) | 0.190 (0.103–0.277) | 6.793 | 119.8 | 119.8 |
| veterans · LogisticRegression fold2 | 11,120 / 28 × 11 | Old Rust | 0.699438 | 4.296 (4.072–4.521) | 0.008 (0.005–0.012) | 0.298 | 64.7 | 65.0 |
| veterans · LogisticRegression fold2 | 11,120 / 28 × 11 | New Rust | 0.699438 | 4.160 (4.113–4.207) | 0.016 (0.013–0.018) | 0.559 | 64.7 | 65.0 |
| veterans · LogisticRegression fold2 | 11,120 / 28 × 11 | Python | 0.699438 | 3.932 (3.605–4.260) | 0.233 (0.166–0.301) | 8.335 | 119.9 | 120.0 |
| veterans · LogisticRegression fold3 | 11,242 / 27 × 11 | Old Rust | 0.722222 | 4.735 (4.549–4.921) | 0.013 (0.012–0.013) | 0.465 | 65.1 | 66.5 |
| veterans · LogisticRegression fold3 | 11,242 / 27 × 11 | New Rust | 0.722222 | 3.852 (3.747–3.956) | 0.017 (0.009–0.026) | 0.635 | 65.0 | 66.3 |
| veterans · LogisticRegression fold3 | 11,242 / 27 × 11 | Python | 0.722222 | 4.221 (3.589–4.852) | 0.178 (0.104–0.252) | 6.593 | 120.2 | 120.3 |
| veterans · LogisticRegression fold4 | 11,370 / 27 × 11 | Old Rust | 0.706790 | 15.035 (13.531–16.540) | 0.039 (0.006–0.072) | 1.461 | 65.0 | 65.4 |
| veterans · LogisticRegression fold4 | 11,370 / 27 × 11 | New Rust | 0.706790 | 9.460 (6.617–12.302) | 0.024 (0.007–0.042) | 0.897 | 65.0 | 66.2 |
| veterans · LogisticRegression fold4 | 11,370 / 27 × 11 | Python | 0.706790 | 66.800 (10.616–122.984) | 0.262 (0.168–0.355) | 9.686 | 120.1 | 120.2 |
| veterans · LogisticRegression fold5 | 11,338 / 27 × 11 | Old Rust | 0.762195 | 3.658 (3.592–3.725) | 0.012 (0.005–0.019) | 0.451 | 64.9 | 65.1 |
| veterans · LogisticRegression fold5 | 11,338 / 27 × 11 | New Rust | 0.762195 | 4.612 (4.610–4.613) | 0.039 (0.034–0.045) | 1.454 | 65.2 | 66.6 |
| veterans · LogisticRegression fold5 | 11,338 / 27 × 11 | Python | 0.762195 | 5.944 (4.905–6.983) | 0.611 (0.280–0.941) | 22.613 | 119.8 | 119.8 |
| electricity · GaussianNB raw | 1,000 / 44,312 × 8 | Old Rust | 0.724883 | 457.051 (449.424–464.677) | 109.802 (109.613–109.991) | 2.478 | shared 66.5 | — |
| electricity · GaussianNB raw | 1,000 / 44,312 × 8 | New Rust | 0.724883 | 245.940 (243.269–248.612) | 58.937 (58.043–59.830) | 1.330 | shared 65.8 | — |
| electricity · GaussianNB raw | 1,000 / 44,312 × 8 | Python | 0.724883 | 8,850.170 (5,738.117–11,962.223) | 3,919.476 (2,500.615–5,338.336) | 88.452 | shared 110.9 | — |
| electricity · GaussianNB history | 1,000 / 44,312 × 3 | Old Rust | 0.899102 | 240.971 (239.553–242.389) | 55.537 (55.119–55.954) | 1.253 | shared 64.2 | — |
| electricity · GaussianNB history | 1,000 / 44,312 × 3 | New Rust | 0.899102 | 241.915 (238.982–244.848) | 55.005 (54.392–55.618) | 1.241 | shared 64.5 | — |
| electricity · GaussianNB history | 1,000 / 44,312 × 3 | Python | 0.899102 | 6,630.185 (6,610.208–6,650.162) | 2,870.863 (2,855.761–2,885.965) | 64.787 | shared 108.6 | — |
| digits · KMeans seed42 | 1,797 / 1,797 × 64 | Old Rust | 0.515027 | 12.918 (12.848–12.989) | 0.442 (0.439–0.445) | 0.246 | 65.5 | 65.8 |
| digits · KMeans seed42 | 1,797 / 1,797 × 64 | New Rust | 0.515027 | 6.460 (6.392–6.528) | 0.245 (0.226–0.263) | 0.136 | 65.1 | 66.2 |
| digits · KMeans seed42 | 1,797 / 1,797 × 64 | Python | 0.515027 | 5.603 (5.295–5.911) | 0.287 (0.277–0.298) | 0.160 | 129.6 | 130.6 |
| digits · KMeans seed43 | 1,797 / 1,797 × 64 | Old Rust | 0.472154 | 8.781 (8.597–8.965) | 0.447 (0.438–0.456) | 0.249 | 65.3 | 65.6 |
| digits · KMeans seed43 | 1,797 / 1,797 × 64 | New Rust | 0.472154 | 4.195 (4.039–4.351) | 0.214 (0.211–0.217) | 0.119 | 65.3 | 65.6 |
| digits · KMeans seed43 | 1,797 / 1,797 × 64 | Python | 0.472154 | 3.019 (2.927–3.111) | 0.248 (0.230–0.266) | 0.138 | 129.1 | 129.3 |
| digits · KMeans seed44 | 1,797 / 1,797 × 64 | Old Rust | 0.533373 | 10.441 (10.384–10.498) | 0.434 (0.403–0.465) | 0.241 | 65.2 | 65.5 |
| digits · KMeans seed44 | 1,797 / 1,797 × 64 | New Rust | 0.533373 | 4.881 (4.874–4.888) | 0.195 (0.190–0.200) | 0.109 | 65.0 | 65.3 |
| digits · KMeans seed44 | 1,797 / 1,797 × 64 | Python | 0.533373 | 3.571 (3.508–3.634) | 0.163 (0.149–0.177) | 0.091 | 129.1 | 129.2 |
| mnist · KMeans pixels | 60,000 / 10,000 × 784 | Old Rust | 0.403808 | 9,428.553 (8,866.949–9,990.157) | 54.925 (54.686–55.165) | 5.493 | 842.3 | 902.4 |
| mnist · KMeans pixels | 60,000 / 10,000 × 784 | New Rust | 0.403808 | 2,100.282 (1,923.629–2,276.935) | 19.502 (19.375–19.628) | 1.950 | 842.4 | 903.3 |
| mnist · KMeans pixels | 60,000 / 10,000 × 784 | Python | 0.403808 | 920.958 (912.381–929.536) | 5.620 (5.036–6.204) | 0.562 | 911.3 | 911.4 |
| mnist · KMeans PCA32 | 60,000 / 10,000 × 32 | Old Rust | 0.399322 | 284.597 (281.127–288.067) | 1.459 (1.454–1.464) | 0.146 | 95.8 | 99.6 |
| mnist · KMeans PCA32 | 60,000 / 10,000 × 32 | New Rust | 0.399322 | 138.992 (138.014–139.970) | 0.672 (0.669–0.674) | 0.067 | 95.7 | 99.0 |
| mnist · KMeans PCA32 | 60,000 / 10,000 × 32 | Python | 0.399322 | 97.596 (95.764–99.428) | 0.592 (0.564–0.620) | 0.059 | 160.1 | 160.9 |
| cifar · RidgeClassifier | 50,000 / 10,000 × 192 | Old Rust | 0.407100 | 2,634.159 (2,427.201–2,841.116) | 2.746 (2.635–2.856) | 0.275 | 381.4 | 366.7 |
| cifar · RidgeClassifier | 50,000 / 10,000 × 192 | New Rust | 0.407100 | 18.527 (18.413–18.641) | 1.252 (1.242–1.262) | 0.125 | 230.9 | 245.9 |
| cifar · RidgeClassifier | 50,000 / 10,000 × 192 | Python | 0.407100 | 37.763 (37.516–38.010) | 1.221 (1.153–1.289) | 0.122 | 366.8 | 366.9 |
| esc · RidgeClassifier fold1 | 1,600 / 400 × 128 | Old Rust | 0.270000 | 26.297 (26.271–26.323) | 0.217 (0.215–0.219) | 0.542 | 70.5 | 70.8 |
| esc · RidgeClassifier fold1 | 1,600 / 400 × 128 | New Rust | 0.270000 | 0.854 (0.829–0.879) | 0.077 (0.071–0.084) | 0.194 | 66.8 | 67.1 |
| esc · RidgeClassifier fold1 | 1,600 / 400 × 128 | Python | 0.270000 | 1.523 (1.464–1.583) | 0.123 (0.103–0.143) | 0.308 | 125.0 | 125.0 |
| esc · RidgeClassifier fold2 | 1,598 / 400 × 128 | Old Rust | 0.280000 | 19.325 (19.214–19.436) | 0.278 (0.224–0.333) | 0.696 | 70.5 | 71.5 |
| esc · RidgeClassifier fold2 | 1,598 / 400 × 128 | New Rust | 0.280000 | 0.632 (0.612–0.651) | 0.055 (0.054–0.057) | 0.139 | 66.7 | 67.0 |
| esc · RidgeClassifier fold2 | 1,598 / 400 × 128 | Python | 0.280000 | 1.511 (1.416–1.605) | 0.129 (0.104–0.154) | 0.322 | 125.0 | 125.1 |
| esc · RidgeClassifier fold3 | 1,598 / 400 × 128 | Old Rust | 0.260000 | 19.185 (18.968–19.401) | 0.158 (0.156–0.161) | 0.395 | 70.3 | 70.6 |
| esc · RidgeClassifier fold3 | 1,598 / 400 × 128 | New Rust | 0.260000 | 0.659 (0.633–0.685) | 0.060 (0.055–0.064) | 0.149 | 67.2 | 67.4 |
| esc · RidgeClassifier fold3 | 1,598 / 400 × 128 | Python | 0.260000 | 1.410 (1.394–1.426) | 0.110 (0.105–0.115) | 0.276 | 125.0 | 125.1 |
| esc · RidgeClassifier fold4 | 1,597 / 400 × 128 | Old Rust | 0.292500 | 21.566 (21.384–21.748) | 0.175 (0.163–0.187) | 0.437 | 70.5 | 70.7 |
| esc · RidgeClassifier fold4 | 1,597 / 400 × 128 | New Rust | 0.292500 | 1.210 (1.039–1.380) | 0.075 (0.058–0.093) | 0.188 | 67.0 | 70.4 |
| esc · RidgeClassifier fold4 | 1,597 / 400 × 128 | Python | 0.292500 | 1.773 (1.738–1.809) | 0.138 (0.111–0.166) | 0.346 | 125.0 | 125.1 |
| esc · RidgeClassifier fold5 | 1,598 / 400 × 128 | Old Rust | 0.295000 | 22.006 (21.940–22.073) | 0.190 (0.185–0.195) | 0.474 | 70.4 | 70.7 |
| esc · RidgeClassifier fold5 | 1,598 / 400 × 128 | New Rust | 0.295000 | 0.800 (0.760–0.841) | 0.070 (0.064–0.076) | 0.175 | 66.8 | 67.0 |
| esc · RidgeClassifier fold5 | 1,598 / 400 × 128 | Python | 0.295000 | 1.960 (1.870–2.051) | 0.131 (0.120–0.141) | 0.327 | 126.8 | 126.8 |
| mol · ExtraTreesClassifier (32 trees) | 32,901 / 4,113 × 120 | Old Rust | 0.764042 | 3,433.199 (3,346.686–3,519.712) | 17.423 (17.052–17.793) | 4.236 | 133.5 | 138.3 |
| mol · ExtraTreesClassifier (32 trees) | 32,901 / 4,113 × 120 | New Rust | 0.764042 | 663.488 (642.652–684.324) | 3.874 (3.862–3.886) | 0.942 | 131.1 | 135.6 |
| mol · ExtraTreesClassifier (32 trees) | 32,901 / 4,113 × 120 | Python | 0.757127 | 593.148 (546.543–639.753) | 7.835 (7.548–8.122) | 1.905 | 180.1 | 182.3 |
| arxiv · RidgeClassifier | 90,941 / 48,603 × 128 | Old Rust | 0.468695 | 2,052.559 (1,949.320–2,155.799) | 20.538 (20.530–20.547) | 0.423 | 528.5 | 532.0 |
| arxiv · RidgeClassifier | 90,941 / 48,603 × 128 | New Rust | 0.468695 | 30.631 (30.339–30.924) | 8.381 (8.163–8.598) | 0.172 | 323.2 | 323.7 |
| arxiv · RidgeClassifier | 90,941 / 48,603 × 128 | Python | 0.468695 | 48.072 (47.314–48.830) | 6.147 (6.132–6.162) | 0.126 | 522.6 | 522.6 |
| beir · TfidfTransformer | 5,183 / 300 × 35,899 | Old Rust | 0.628553 | 7.353 (7.314–7.392) | 88.449 (88.001–88.896) | 294.829 | 91.2 | 148.0 |
| beir · TfidfTransformer | 5,183 / 300 × 35,899 | New Rust | 0.628553 | 7.200 (7.138–7.263) | 83.244 (83.240–83.248) | 277.480 | 92.3 | 147.9 |
| beir · TfidfTransformer | 5,183 / 300 × 35,899 | Python | 0.628553 | 6.002 (5.907–6.097) | 86.188 (83.948–88.429) | 287.294 | 127.9 | 182.7 |
| credit · LogisticRegression | 246,008 / 61,503 × 28 | Old Rust | 0.737887 | 119.209 (119.057–119.361) | 1.266 (1.194–1.339) | 0.021 | 192.6 | 206.7 |
| credit · LogisticRegression | 246,008 / 61,503 × 28 | New Rust | 0.737887 | 86.070 (85.997–86.142) | 0.823 (0.797–0.848) | 0.013 | 193.1 | 198.8 |
| credit · LogisticRegression | 246,008 / 61,503 × 28 | Python | 0.737893 | 88.338 (84.077–92.600) | 0.872 (0.792–0.952) | 0.014 | 194.7 | 200.8 |
| ieee · LogisticRegression | 472,431 / 118,109 × 35 | Old Rust | 0.768767 | 1,444.346 (1,432.552–1,456.141) | 2.548 (2.486–2.609) | 0.022 | 370.0 | 403.7 |
| ieee · LogisticRegression | 472,431 / 118,109 × 35 | New Rust | 0.768767 | 1,995.026 (1,669.113–2,320.939) | 2.527 (2.497–2.556) | 0.021 | 369.6 | 376.6 |
| ieee · LogisticRegression | 472,431 / 118,109 × 35 | Python | 0.770620 | 887.727 (870.982–904.473) | 1.692 (1.663–1.722) | 0.014 | 295.4 | 297.3 |
| porto · LogisticRegression | 476,169 / 119,043 × 57 | Old Rust | 0.251322 | 383.159 (379.290–387.028) | 4.809 (4.654–4.963) | 0.040 | 552.5 | 606.3 |
| porto · LogisticRegression | 476,169 / 119,043 × 57 | New Rust | 0.251322 | 204.987 (203.998–205.976) | 2.994 (2.958–3.030) | 0.025 | 552.2 | 558.3 |
| porto · LogisticRegression | 476,169 / 119,043 × 57 | Python | 0.251319 | 113.041 (112.727–113.355) | 2.006 (1.972–2.040) | 0.017 | 396.7 | 399.0 |
| santander · LogisticRegression | 160,000 / 40,000 × 200 | Old Rust | 0.859873 | 319.507 (301.868–337.146) | 6.623 (6.598–6.649) | 0.166 | 621.0 | 684.8 |
| santander · LogisticRegression | 160,000 / 40,000 × 200 | New Rust | 0.859873 | 105.980 (103.913–108.046) | 2.935 (2.895–2.975) | 0.073 | 620.8 | 625.6 |
| santander · LogisticRegression | 160,000 / 40,000 × 200 | Python | 0.859862 | 62.272 (61.196–63.347) | 2.008 (1.986–2.030) | 0.050 | 431.0 | 431.0 |
| olist · LogisticRegression | 74,850 / 9,695 × 34 | Old Rust | 0.131817 | 25.840 (25.696–25.985) | 0.209 (0.206–0.212) | 0.022 | 107.7 | 110.4 |
| olist · LogisticRegression | 74,850 / 9,695 × 34 | New Rust | 0.131817 | 18.550 (18.383–18.716) | 0.150 (0.145–0.154) | 0.015 | 107.8 | 110.6 |
| olist · LogisticRegression | 74,850 / 9,695 × 34 | Python | 0.131604 | 14.371 (14.148–14.594) | 0.165 (0.154–0.175) | 0.017 | 142.9 | 142.9 |
| rossmann · Ridge | 804,056 / 46,830 × 3,382 | Old Rust | 0.187606 | 1,290.783 (1,285.919–1,295.646) | 0.880 (0.866–0.894) | 0.019 | 327.7 | 337.3 |
| rossmann · Ridge | 804,056 / 46,830 × 3,382 | New Rust | 0.187606 | 50.180 (49.639–50.721) | 1.009 (0.923–1.094) | 0.022 | 285.2 | 294.0 |
| rossmann · Ridge | 804,056 / 46,830 × 3,382 | Python | 0.187606 | 881.367 (805.424–957.311) | 0.532 (0.525–0.538) | 0.011 | 320.4 | 320.8 |
| amazon · Ridge | 111,835 / 112,433 × 6 | Old Rust | 0.018625 | 2.275 (2.234–2.316) | 0.543 (0.528–0.558) | 0.005 | 79.5 | 84.9 |
| amazon · Ridge | 111,835 / 112,433 × 6 | New Rust | 0.018625 | 2.248 (2.224–2.271) | 0.478 (0.466–0.489) | 0.004 | 79.7 | 85.2 |
| amazon · Ridge | 111,835 / 112,433 × 6 | Python | 0.018625 | 3.952 (3.866–4.037) | 0.388 (0.369–0.407) | 0.003 | 134.4 | 135.0 |
| m5 · Ridge | 30,490 / 30,490 × 56 | Old Rust | 0.749083 | 108.932 (108.884–108.980) | 2.927 (2.922–2.932) | 0.096 | 147.5 | 147.7 |
| m5 · Ridge | 30,490 / 30,490 × 56 | New Rust | 0.749083 | 3.342 (3.312–3.373) | 1.147 (1.141–1.153) | 0.038 | 114.7 | 114.9 |
| m5 · Ridge | 30,490 / 30,490 × 56 | Python | 0.749083 | 4.312 (4.224–4.400) | 1.156 (1.083–1.229) | 0.038 | 170.5 | 177.2 |
| taxi · Ridge | 2,255,891 / 707,156 × 291 | Old Rust | 7.808419 | 26,837.061 (26,322.514–27,351.608) | 6.732 (6.675–6.789) | 0.010 | 435.2 | 410.5 |
| taxi · Ridge | 2,255,891 / 707,156 × 291 | New Rust | 7.808419 | 42.225 (41.236–43.215) | 8.568 (8.423–8.714) | 0.012 | 331.3 | 342.4 |
| taxi · Ridge | 2,255,891 / 707,156 × 291 | Python | 7.808419 | 31,368.144 (27,043.008–35,693.280) | 2.858 (2.760–2.957) | 0.004 | 406.5 | 364.3 |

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
