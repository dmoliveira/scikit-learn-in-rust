# BenchAtlas: old Rust / new Rust / Python

35 local datasets, 70 scored cases. Rust `fdfa4413` and `746357ff` are release Python extensions. Python means scikit-learn 1.10.0. Apple M5 Pro, macOS-26.4.1-arm64-arm-64bit, Python 3.12.16, NumPy 2.3.5, SciPy 1.18.1, one thread requested per engine.

**Every triple is old Rust / new Rust / Python.** The last column is old Rust time divided by new Rust time; values below 1 mean a slowdown. Response time covers the entire query set. RSS is sampled worker memory, including the runtime and inputs; it excludes the data-preparation process. Old/new prediction hashes matched in 64 of 70 cases.

For 6 dense multi-output Ridge cases, new Rust and scikit-learn each had to match an independent augmented least-squares solution to 1e-8 absolute error on every output. See the per-case maximum errors below.

1 round(s) × 3 timed calls per engine after a separate RSS warm-up. Median of round medians. For repeated seeds or folds: mean quality, median times and speedups, maximum sampled RSS. These are local measurements. Seeds in different libraries do not necessarily produce the same trees.

| Dataset · model | Metric | Quality | Fit ms | Response ms | Peak MiB | Fit / response speedup |
|---|---|---:|---:|---:|---:|---:|
| cancer · LogisticRegression | ROC AUC ↑ | 0.996032 / 0.996032 / 0.996032 | 0.419 / 0.422 / 1.055 | 0.012 / 0.003 / 0.039 | 59.3 / 60.2 / 118.9 | 0.99× / 3.56× |
| cancer · ExtraTreesClassifier (32 trees) | ROC AUC ↑ | 0.998512 / 0.998512 / 0.997024 | 4.322 / 1.887 / 10.540 | 0.271 / 0.075 / 0.646 | 60.9 / 60.2 / 126.7 | 2.29× / 3.60× |
| cancer · HistGradientBoostingClassifier | ROC AUC ↑ | 0.996362 / 0.996362 / 0.996362 | 3.103 / 3.152 / 8.270 | 0.032 / 0.028 / 0.152 | 59.3 / 59.3 / 126.8 | 0.98× / 1.14× |
| concrete · Ridge | RMSE ↓ | 9.796411 / 9.796411 / 9.796411 | 0.024 / 0.018 / 0.229 | 0.005 / 0.002 / 0.031 | 58.8 / 58.7 / 118.0 | 1.34× / 2.38× |
| concrete · ExtraTreesRegressor (32 trees) | RMSE ↓ | 5.234042 / 5.234042 / 5.424042 | 17.899 / 18.937 / 23.192 | 0.892 / 0.225 / 1.117 | 62.5 / 62.9 / 130.6 | 0.95× / 3.96× |
| concrete · HistGradientBoostingRegressor | RMSE ↓ | 5.477883 / 5.477883 / 5.477883 | 3.235 / 3.311 / 7.877 | 0.168 / 0.107 / 0.305 | 59.3 / 59.6 / 126.7 | 0.98× / 1.57× |
| bike · Ridge | MAE ↓ | 168.235735 / 168.235735 / 168.235735 | 0.249 / 0.250 / 0.968 | 0.013 / 0.013 / 0.062 | 61.0 / 61.0 / 119.1 | 1.00× / 1.00× |
| bike · Ridge calendar | MAE ↓ | 85.129493 / 85.129493 / 85.129493 | 3.996 / 4.076 / 1.571 | 0.106 / 0.128 / 0.068 | 80.1 / 80.0 / 136.1 | 0.98× / 0.83× |
| bike · ExtraTreesRegressor (32 trees) | MAE ↓ | 71.515774 / 71.515774 / 71.675632 | 184.424 / 179.058 / 159.794 | 12.537 / 3.445 / 3.904 | 83.2 / 87.6 / 157.1 | 1.03× / 3.64× |
| bike · HistGradientBoostingRegressor | MAE ↓ | 74.225283 / 74.225283 / 74.225283 | 40.645 / 39.615 / 23.213 | 0.258 / 0.248 / 1.069 | 61.4 / 61.6 / 127.0 | 1.03× / 1.04× |
| housing · Ridge | RMSE ↓ | 70056.110058 / 70056.110058 / 70056.110058 | 0.476 / 0.483 / 0.511 | 0.023 / 0.023 / 0.050 | 63.3 / 63.1 / 121.5 | 0.99× / 1.01× |
| housing · ExtraTreesRegressor (32 trees) | RMSE ↓ | 56490.403819 / 56490.403819 / 55111.230519 | 484.134 / 486.343 / 368.661 | 19.125 / 7.505 / 13.247 | 91.3 / 91.6 / 168.1 | 1.00× / 2.55× |
| housing · HistGradientBoostingRegressor | RMSE ↓ | 56578.521862 / 56578.521862 / 56578.521866 | 65.850 / 62.244 / 37.298 | 0.969 / 0.701 / 3.794 | 66.2 / 64.2 / 129.0 | 1.06× / 1.38× |
| bank · LogisticRegression | AP ↑ | 0.410906 / 0.410906 / 0.410914 | 14.843 / 15.302 / 7.603 | 0.284 / 0.270 / 0.165 | 95.8 / 96.2 / 136.3 | 0.97× / 1.05× |
| bank · ExtraTreesClassifier (32 trees) | AP ↑ | 0.428640 / 0.428640 / 0.429022 | 986.269 / 512.255 / 411.999 | 28.522 / 9.689 / 18.420 | 108.4 / 106.1 / 169.0 | 1.93× / 2.94× |
| bank · HistGradientBoostingClassifier | AP ↑ | 0.460730 / 0.460730 / 0.460730 | 491.768 / 451.872 / 238.353 | 1.598 / 1.398 / 8.734 | 100.3 / 99.9 / 150.8 | 1.09× / 1.14× |
| fraud · LogisticRegression | AP ↑ | 0.737544 / 0.737544 / 0.740412 | 96.378 / 97.645 / 57.852 | 0.852 / 1.019 / 0.494 | 201.3 / 202.1 / 197.0 | 0.99× / 0.84× |
| fraud · ExtraTreesClassifier (32 trees) | AP ↑ | 0.785131 / 0.785131 / 0.795105 | 4,997.325 / 1,552.663 / 2,765.180 | 173.434 / 58.939 / 61.010 | 213.1 / 209.7 / 264.0 | 3.22× / 2.94× |
| fraud · HistGradientBoostingClassifier | AP ↑ | 0.722263 / 0.722263 / 0.722263 | 1,132.051 / 1,075.573 / 642.511 | 14.242 / 12.652 / 21.645 | 221.0 / 220.5 / 268.8 | 1.05× / 1.13× |
| har · LogisticRegression | Macro F1 ↑ | 0.954473 / 0.954473 / 0.954675 | 2,432.762 / 757.335 / 225.791 | 6.592 / 1.806 / 0.574 | 148.4 / 148.5 / 163.3 | 3.21× / 3.65× |
| har · ExtraTreesClassifier (32 trees) | Macro F1 ↑ | 0.926774 / 0.926774 / 0.929380 | 428.865 / 404.208 / 276.478 | 9.628 / 5.634 / 6.531 | 151.9 / 151.5 / 199.3 | 1.06× / 1.71× |
| har · HistGradientBoostingClassifier | Macro F1 ↑ | 0.928265 / 0.928265 / 0.927594 | 2,499.149 / 2,464.272 / 1,803.241 | 7.758 / 5.530 / 10.606 | 154.0 / 153.8 / 207.8 | 1.01× / 1.40× |
| cover · LogisticRegression | Accuracy ↑ | 0.723579 / 0.723579 / 0.723458 | 29,610.773 / 12,922.056 / 16,742.729 | 36.452 / 18.326 / 12.906 | 569.1 / 569.6 / 436.9 | 2.29× / 1.99× |
| fashion · RidgeClassifier | Accuracy ↑ | 0.811200 / 0.811200 / 0.811200 | 33,487.921 / 2,446.324 / 270.292 | 11.246 / 12.925 / 4.602 | 1635.2 / 929.3 / 1292.2 | 13.69× / 0.87× |
| news · MultinomialNB | Macro F1 ↑ | 0.671604 / 0.671604 / 0.671604 | 4.750 / 5.330 / 10.832 | 16.524 / 19.664 / 6.884 | 115.1 / 115.3 / 158.0 | 0.89× / 0.84× |
| imdb · MultinomialNB | Accuracy ↑ | 0.818960 / 0.818960 / 0.818960 | 6.127 / 6.746 / 4.748 | 14.953 / 17.094 / 9.882 | 217.7 / 217.1 / 188.3 | 0.91× / 0.87× |
| movies · Ridge | RMSE ↓ | 0.953641 / 0.953641 / 0.953641 | 75.638 / 77.016 / 22.525 | 0.133 / 0.109 / 0.067 | 68.0 / 68.4 / 131.7 | 0.98× / 1.22× |
| adult · LogisticRegression | ROC AUC ↑ | 0.904374 / 0.904374 / 0.904367 | 75.147 / 82.761 / 28.044 | 1.027 / 0.985 / 0.415 | 141.8 / 141.7 / 159.5 | 0.91× / 1.04× |
| ames · Ridge | Log RMSE ↓ | 0.125223 / 0.125223 / 0.125223 | 4.942 / 4.706 / 1.187 | 0.027 / 0.029 / 0.047 | 66.8 / 66.3 / 124.9 | 1.05× / 0.91× |
| ecg · ExtraTreesClassifier (32 trees) | Macro F1 ↑ | 0.541781 / 0.541781 / 0.558710 | 6.090 / 6.080 / 14.371 | 5.636 / 3.663 / 4.115 | 71.1 / 70.7 / 134.3 | 1.00× / 1.54× |
| thyroid · IsolationForest (64 trees) (n=3) | AP ↑ | 0.307673 / 0.307673 / 0.332548 | 0.552 / 0.571 / 26.640 | 2.383 / 2.455 / 3.543 | 60.4 / 59.4 / 127.9 | 0.97× / 0.97× |
| shuttle · IsolationForest (64 trees) (n=3) | AP ↑ | 0.975565 / 0.975565 / 0.969340 | 0.694 / 0.664 / 37.889 | 16.502 / 15.947 / 15.849 | 66.0 / 65.8 / 132.8 | 1.05× / 1.03× |
| veterans · LogisticRegression (n=5) | C-index ↑ | 0.713522 / 0.713522 / 0.713522 | 1.674 / 1.651 / 1.746 | 0.002 / 0.003 / 0.040 | 61.5 / 61.6 / 118.5 | 1.01× / 0.76× |
| cifar · RidgeClassifier | Accuracy ↑ | 0.407100 / 0.407100 / 0.407100 | 1,326.559 / 92.219 / 24.016 | 1.599 / 1.560 / 0.696 | 393.1 / 246.5 / 365.9 | 14.38× / 1.02× |
| esc · RidgeClassifier (n=5) | Accuracy ↑ | 0.279500 / 0.279500 / 0.279500 | 18.024 / 2.214 / 1.242 | 0.147 / 0.146 / 0.090 | 67.7 / 64.8 / 124.4 | 8.18× / 1.01× |
| mol · ExtraTreesClassifier (32 trees) | ROC AUC ↑ | 0.764042 / 0.764042 / 0.757127 | 2,648.073 / 872.137 / 313.524 | 10.272 / 4.328 / 3.900 | 133.1 / 131.7 / 181.9 | 3.04× / 2.37× |
| arxiv · RidgeClassifier | Accuracy ↑ | 0.468695 / 0.468695 / 0.468695 | 1,414.678 / 112.766 / 40.243 | 13.859 / 14.421 / 4.906 | 524.1 / 347.8 / 522.1 | 12.55× / 0.96× |
| beir · TfidfTransformer | NDCG@10 ↑ | 0.628553 / 0.628553 / 0.628553 | 6.269 / 6.599 / 5.337 | 74.109 / 74.856 / 75.219 | 143.9 / 144.1 / 182.0 | 0.95× / 0.99× |
| credit · LogisticRegression | ROC AUC ↑ | 0.737887 / 0.737887 / 0.737893 | 94.968 / 91.400 / 82.032 | 0.951 / 0.862 / 0.510 | 205.5 / 203.8 / 209.6 | 1.04× / 1.10× |
| ieee · LogisticRegression | ROC AUC ↑ | 0.768767 / 0.768767 / 0.770620 | 1,227.477 / 1,204.103 / 597.172 | 2.272 / 2.091 / 1.200 | 399.9 / 401.0 / 296.7 | 1.02× / 1.09× |
| porto · LogisticRegression | GINI ↑ | 0.251322 / 0.251322 / 0.251319 | 254.918 / 256.141 / 103.593 | 3.387 / 3.448 / 1.611 | 602.4 / 602.2 / 398.3 | 1.00× / 0.98× |
| santander · LogisticRegression | ROC AUC ↑ | 0.859873 / 0.859873 / 0.859862 | 206.029 / 208.757 / 51.252 | 5.058 / 5.427 / 1.563 | 679.0 / 679.7 / 430.3 | 0.99× / 0.93× |
| olist · LogisticRegression | AP ↑ | 0.131817 / 0.131817 / 0.131604 | 20.887 / 20.618 / 12.485 | 0.175 / 0.192 / 0.155 | 107.2 / 107.1 / 142.4 | 1.01× / 0.91× |
| rossmann · Ridge | RMSPE ↓ | 0.187606 / 0.187606 / 0.187602 | 872.456 / 977.125 / 285.600 | 0.606 / 0.597 / 0.205 | 334.0 / 334.0 / 307.4 | 0.89× / 1.02× |
| amazon · Ridge | NDCG@10 ↑ | 0.018625 / 0.018625 / 0.018625 | 1.717 / 1.682 / 3.403 | 0.347 / 0.361 / 0.348 | 81.8 / 81.5 / 134.6 | 1.02× / 0.96× |
| energy · Ridge (n=5) | Mean load RMSE ↓ | 4.408387 / 4.408522 / 4.408522 | 0.054 / 0.026 / 0.225 | 0.003 / 0.002 / 0.036 | 59.5 / 59.1 / 118.3 | 2.05× / 1.21× |
| m5 · Ridge | WRMSSE ↓ | 0.749083 / 0.749083 / 0.749083 | 92.490 / 12.142 / 3.793 | 2.479 / 2.600 / 1.012 | 144.5 / 118.3 / 176.6 | 7.62× / 0.95× |
| digits · KMeans (n=3) | ARI ↑ | 0.506851 / 0.506851 / 0.506851 | 6.992 / 4.866 / 2.373 | 0.276 / 0.221 / 0.109 | 62.1 / 62.2 / 128.8 | 1.49× / 1.22× |
| mnist · KMeans pixels | ARI ↑ | 0.403808 / 0.403808 / 0.403808 | 7,289.053 / 2,601.970 / 519.719 | 38.103 / 16.682 / 2.885 | 899.1 / 898.8 / 910.6 | 2.80× / 2.28× |
| mnist · KMeans PCA32 | ARI ↑ | 0.399322 / 0.399322 / 0.399322 | 136.171 / 110.995 / 61.779 | 0.726 / 0.592 / 0.324 | 95.3 / 95.1 / 159.8 | 1.23× / 1.23× |
| electricity · GaussianNB raw | Accuracy ↑ | 0.724883 / 0.724883 / 0.724883 | 168.366 / 169.061 / 4,401.352 | 41.216 / 41.772 / 1,902.183 | 62.7 / 62.5 / 109.9 | 1.00× / 0.99× |
| electricity · GaussianNB history | Accuracy ↑ | 0.899102 / 0.899102 / 0.899102 | 173.203 / 180.414 / 4,556.352 | 39.840 / 42.240 / 1,964.983 | 61.1 / 61.0 / 108.6 | 0.96× / 0.94× |

## Checks and task-specific results

Isolation Forest: the Rust bindings sampled rows with replacement; scikit-learn used its default without replacement. Tree draws differ across libraries.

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
- fashion · RidgeClassifier: max absolute old/new margin difference 4.24e-13
- news · MultinomialNB: max absolute new Rust/Python probability gap 3.343e-13; log_loss 1.134386 / 1.134386 / 1.134386
- imdb · MultinomialNB: max absolute new Rust/Python probability gap 6.317e-14; log_loss 0.421364 / 0.421364 / 0.421364
- movies · Ridge: control 1.033411
- adult · LogisticRegression: max absolute new Rust/Python probability gap 0.007939; log_loss 0.319707 / 0.319707 / 0.319680; brier 0.101864 / 0.101864 / 0.101865; steps 30 / 30 / 33; by_sex {"Male": {"count": 10860, "error": 0.18572744014732964}, "Female": {"count": 5421, "error": 0.07083563918096292}} / {"Male": {"count": 10860, "error": 0.18572744014732964}, "Female": {"count": 5421, "error": 0.07083563918096292}} / {"Male": {"count": 10860, "error": 0.18554327808471455}, "Female": {"count": 5421, "error": 0.07083563918096292}}
- ecg · ExtraTreesClassifier (32 trees): max absolute new Rust/Python probability gap 0.4062; log_loss 0.421581 / 0.421581 / 0.438161; recall [0.9992386752950133, 0.9509433962264151, 0.2441860465116279, 0.2914285714285714, 0.0] / [0.9992386752950133, 0.9509433962264151, 0.2441860465116279, 0.2914285714285714, 0.0] / [0.9984773505900266, 0.9528301886792453, 0.27906976744186046, 0.33714285714285713, 0.0]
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
- cifar · RidgeClassifier: max absolute old/new margin difference 3.89e-13
- esc · RidgeClassifier fold1: max absolute old/new margin difference 3.82e-13
- esc · RidgeClassifier fold2: max absolute old/new margin difference 4.39e-13
- esc · RidgeClassifier fold3: max absolute old/new margin difference 4.88e-13
- esc · RidgeClassifier fold4: max absolute old/new margin difference 6.15e-13
- esc · RidgeClassifier fold5: max absolute old/new margin difference 1.09e-12
- mol · ExtraTreesClassifier (32 trees): max absolute new Rust/Python probability gap 0.5312; log_loss 0.125864 / 0.125864 / 0.132560
- arxiv · RidgeClassifier: max absolute old/new margin difference 2.02e-14
- beir · TfidfTransformer: control 0.659629
- credit · LogisticRegression: max absolute new Rust/Python probability gap 0.01354; log_loss 0.251825 / 0.251825 / 0.251824; steps 20 / 20 / 21
- ieee · LogisticRegression: max absolute new Rust/Python probability gap 0.05866; log_loss 0.132355 / 0.132355 / 0.131985; steps 108 / 108 / 100
- porto · LogisticRegression: max absolute new Rust/Python probability gap 0.002789; log_loss 0.152748 / 0.152748 / 0.152748; steps 14 / 14 / 14
- santander · LogisticRegression: max absolute new Rust/Python probability gap 0.00228; log_loss 0.232775 / 0.232775 / 0.232782; steps 8 / 8 / 8
- olist · LogisticRegression: max absolute new Rust/Python probability gap 0.001735; log_loss 0.293903 / 0.293903 / 0.293903; steps 11 / 11 / 11
- rossmann · Ridge: closure_errors 0 / 0 / 0
- amazon · Ridge: control 0.010542
- energy · Ridge fold1: max absolute error vs augmented solve 1.28e-13 / 9.31e-13 / 5.18e-12; heating 3.445350 / 3.445350 / 3.445350; cooling 4.076096 / 4.076096 / 4.076096
- energy · Ridge fold2: max absolute error vs augmented solve 1.6e-13 / 9.45e-13 / 3.84e-12; heating 3.303579 / 3.303579 / 3.303579; cooling 4.471024 / 4.471024 / 4.471024
- energy · Ridge fold3: max absolute error vs augmented solve 0.0136 / 8.17e-14 / 6.96e-13; heating 1.526798 / 1.527755 / 1.527755; cooling 2.142492 / 2.142892 / 2.142892
- energy · Ridge fold4: max absolute error vs augmented solve 4.8e-14 / 8.53e-14 / 1.28e-13; heating 5.903902 / 5.903902 / 5.903902; cooling 5.659563 / 5.659563 / 5.659563
- energy · Ridge fold5: max absolute error vs augmented solve 7.82e-14 / 4.26e-14 / 9.77e-14; heating 6.724496 / 6.724496 / 6.724496; cooling 6.830568 / 6.830568 / 6.830568
- m5 · Ridge: control 0.869701; max absolute error vs augmented solve 1.76e-11 / 1.78e-11 / 3.02e-10
- digits · KMeans seed42: steps 26 / 26 / 26; inertia 71211.5 / 71211.5 / 71211.5
- digits · KMeans seed43: steps 17 / 17 / 17; inertia 71521.8 / 71521.8 / 71521.8
- digits · KMeans seed44: steps 23 / 23 / 23; inertia 71547.6 / 71547.6 / 71547.6
- mnist · KMeans pixels: steps 30 / 30 / 30; inertia 2.36134e+06 / 2.36134e+06 / 2.36134e+06
- mnist · KMeans PCA32: PCA reconstruction MSE 0.016828; shared PCA fit and transforms 468.7 ms (one run); steps 30 / 30 / 30; inertia 1.55048e+06 / 1.55048e+06 / 1.55048e+06
- electricity · GaussianNB raw: control 0.853155; rolling_min 0.510000 / 0.510000 / 0.510000; rolling_last 0.752000 / 0.752000 / 0.752000
- electricity · GaussianNB history: control 0.853155; rolling_min 0.830000 / 0.830000 / 0.830000; rolling_last 0.897000 / 0.897000 / 0.897000

## Individual cases and timing ranges

Ranges span all timed calls. The two memory columns are per-phase peaks. The online case uses summed update and prediction time and one shared replay peak. The retrieval case includes indexing and ranking. Unsupervised fits receive no labels.

| Case | Train / query × features | Engine | Score | Fit ms (range) | Response ms (range) | µs/query | Fit MiB | Query MiB |
|---|---|---|---:|---:|---:|---:|---:|---:|
| cancer · LogisticRegression | 455 / 114 × 30 | Old Rust | 0.996032 | 0.419 (0.371–0.451) | 0.012 (0.006–0.013) | 0.107 | 58.9 | 59.3 |
| cancer · LogisticRegression | 455 / 114 × 30 | New Rust | 0.996032 | 0.422 (0.247–0.483) | 0.003 (0.003–0.009) | 0.030 | 59.8 | 60.2 |
| cancer · LogisticRegression | 455 / 114 × 30 | Python | 0.996032 | 1.055 (1.019–1.317) | 0.039 (0.036–0.049) | 0.346 | 118.9 | 118.9 |
| cancer · ExtraTreesClassifier (32 trees) | 455 / 114 × 30 | Old Rust | 0.998512 | 4.322 (4.004–4.374) | 0.271 (0.244–0.275) | 2.378 | 60.4 | 60.9 |
| cancer · ExtraTreesClassifier (32 trees) | 455 / 114 × 30 | New Rust | 0.998512 | 1.887 (1.832–2.032) | 0.075 (0.054–0.121) | 0.660 | 59.9 | 60.2 |
| cancer · ExtraTreesClassifier (32 trees) | 455 / 114 × 30 | Python | 0.997024 | 10.540 (10.413–10.630) | 0.646 (0.617–0.690) | 5.665 | 126.7 | 126.7 |
| cancer · HistGradientBoostingClassifier | 455 / 114 × 30 | Old Rust | 0.996362 | 3.103 (3.033–3.200) | 0.032 (0.024–0.049) | 0.280 | 59.1 | 59.3 |
| cancer · HistGradientBoostingClassifier | 455 / 114 × 30 | New Rust | 0.996362 | 3.152 (3.116–3.247) | 0.028 (0.024–0.049) | 0.245 | 59.0 | 59.3 |
| cancer · HistGradientBoostingClassifier | 455 / 114 × 30 | Python | 0.996362 | 8.270 (8.012–9.342) | 0.152 (0.126–0.193) | 1.335 | 126.5 | 126.8 |
| concrete · Ridge | 824 / 206 × 8 | Old Rust | 9.796411 | 0.024 (0.017–0.058) | 0.005 (0.002–0.010) | 0.024 | 58.5 | 58.8 |
| concrete · Ridge | 824 / 206 × 8 | New Rust | 9.796411 | 0.018 (0.016–0.031) | 0.002 (0.001–0.007) | 0.010 | 58.4 | 58.7 |
| concrete · Ridge | 824 / 206 × 8 | Python | 9.796411 | 0.229 (0.196–0.323) | 0.031 (0.027–0.048) | 0.149 | 117.9 | 118.0 |
| concrete · ExtraTreesRegressor (32 trees) | 824 / 206 × 8 | Old Rust | 5.234042 | 17.899 (17.687–18.019) | 0.892 (0.841–0.967) | 4.328 | 62.2 | 62.5 |
| concrete · ExtraTreesRegressor (32 trees) | 824 / 206 × 8 | New Rust | 5.234042 | 18.937 (18.897–19.020) | 0.225 (0.175–0.300) | 1.093 | 62.1 | 62.9 |
| concrete · ExtraTreesRegressor (32 trees) | 824 / 206 × 8 | Python | 5.424042 | 23.192 (23.049–23.523) | 1.117 (1.070–1.312) | 5.425 | 129.9 | 130.6 |
| concrete · HistGradientBoostingRegressor | 824 / 206 × 8 | Old Rust | 5.477883 | 3.235 (3.102–3.431) | 0.168 (0.102–0.177) | 0.817 | 59.1 | 59.3 |
| concrete · HistGradientBoostingRegressor | 824 / 206 × 8 | New Rust | 5.477883 | 3.311 (3.238–3.552) | 0.107 (0.084–0.227) | 0.519 | 59.3 | 59.6 |
| concrete · HistGradientBoostingRegressor | 824 / 206 × 8 | Python | 5.477883 | 7.877 (7.769–8.825) | 0.305 (0.276–0.348) | 1.479 | 126.6 | 126.7 |
| bike · Ridge | 13,903 / 3,476 × 7 | Old Rust | 168.235735 | 0.249 (0.245–0.260) | 0.013 (0.013–0.018) | 0.004 | 60.7 | 61.0 |
| bike · Ridge | 13,903 / 3,476 × 7 | New Rust | 168.235735 | 0.250 (0.248–0.254) | 0.013 (0.012–0.018) | 0.004 | 60.7 | 61.0 |
| bike · Ridge | 13,903 / 3,476 × 7 | Python | 168.235735 | 0.968 (0.920–1.052) | 0.062 (0.040–0.124) | 0.018 | 118.8 | 119.1 |
| bike · Ridge calendar | 13,903 / 3,476 × 75 | Old Rust | 85.129493 | 3.996 (3.722–4.077) | 0.106 (0.097–0.108) | 0.031 | 77.8 | 80.1 |
| bike · Ridge calendar | 13,903 / 3,476 × 75 | New Rust | 85.129493 | 4.076 (3.887–4.457) | 0.128 (0.120–0.278) | 0.037 | 77.5 | 80.0 |
| bike · Ridge calendar | 13,903 / 3,476 × 75 | Python | 85.129493 | 1.571 (1.487–1.808) | 0.068 (0.065–0.090) | 0.020 | 135.9 | 136.1 |
| bike · ExtraTreesRegressor (32 trees) | 13,903 / 3,476 × 7 | Old Rust | 71.515774 | 184.424 (184.243–186.963) | 12.537 (12.471–12.730) | 3.607 | 77.1 | 83.2 |
| bike · ExtraTreesRegressor (32 trees) | 13,903 / 3,476 × 7 | New Rust | 71.515774 | 179.058 (176.002–179.451) | 3.445 (3.073–4.033) | 0.991 | 77.0 | 87.6 |
| bike · ExtraTreesRegressor (32 trees) | 13,903 / 3,476 × 7 | Python | 71.675632 | 159.794 (156.487–159.835) | 3.904 (3.713–4.023) | 1.123 | 155.8 | 157.1 |
| bike · HistGradientBoostingRegressor | 13,903 / 3,476 × 7 | Old Rust | 74.225283 | 40.645 (40.069–41.256) | 0.258 (0.237–0.261) | 0.074 | 61.1 | 61.4 |
| bike · HistGradientBoostingRegressor | 13,903 / 3,476 × 7 | New Rust | 74.225283 | 39.615 (39.530–40.075) | 0.248 (0.231–0.315) | 0.071 | 61.2 | 61.6 |
| bike · HistGradientBoostingRegressor | 13,903 / 3,476 × 7 | Python | 74.225283 | 23.213 (19.556–25.099) | 1.069 (1.057–1.104) | 0.307 | 126.5 | 127.0 |
| housing · Ridge | 16,512 / 4,128 × 13 | Old Rust | 70056.110058 | 0.476 (0.476–0.491) | 0.023 (0.022–0.028) | 0.006 | 63.0 | 63.3 |
| housing · Ridge | 16,512 / 4,128 × 13 | New Rust | 70056.110058 | 0.483 (0.473–0.493) | 0.023 (0.022–0.026) | 0.005 | 62.8 | 63.1 |
| housing · Ridge | 16,512 / 4,128 × 13 | Python | 70056.110058 | 0.511 (0.492–0.613) | 0.050 (0.047–0.073) | 0.012 | 121.4 | 121.5 |
| housing · ExtraTreesRegressor (32 trees) | 16,512 / 4,128 × 13 | Old Rust | 56490.403819 | 484.134 (480.709–493.839) | 19.125 (18.688–26.016) | 4.633 | 80.8 | 91.3 |
| housing · ExtraTreesRegressor (32 trees) | 16,512 / 4,128 × 13 | New Rust | 56490.403819 | 486.343 (483.992–486.599) | 7.505 (6.737–7.516) | 1.818 | 80.8 | 91.6 |
| housing · ExtraTreesRegressor (32 trees) | 16,512 / 4,128 × 13 | Python | 55111.230519 | 368.661 (362.811–374.590) | 13.247 (12.941–13.366) | 3.209 | 165.6 | 168.1 |
| housing · HistGradientBoostingRegressor | 16,512 / 4,128 × 13 | Old Rust | 56578.521862 | 65.850 (63.783–71.474) | 0.969 (0.857–1.073) | 0.235 | 63.8 | 66.2 |
| housing · HistGradientBoostingRegressor | 16,512 / 4,128 × 13 | New Rust | 56578.521862 | 62.244 (61.803–62.519) | 0.701 (0.664–0.823) | 0.170 | 63.7 | 64.2 |
| housing · HistGradientBoostingRegressor | 16,512 / 4,128 × 13 | Python | 56578.521866 | 37.298 (35.637–37.435) | 3.794 (3.779–3.941) | 0.919 | 129.0 | 129.0 |
| bank · LogisticRegression | 36,168 / 9,043 × 50 | Old Rust | 0.410906 | 14.843 (14.738–15.516) | 0.284 (0.252–0.360) | 0.031 | 92.1 | 95.8 |
| bank · LogisticRegression | 36,168 / 9,043 × 50 | New Rust | 0.410906 | 15.302 (14.818–15.645) | 0.270 (0.233–0.368) | 0.030 | 92.1 | 96.2 |
| bank · LogisticRegression | 36,168 / 9,043 × 50 | Python | 0.410914 | 7.603 (7.564–7.631) | 0.165 (0.134–0.191) | 0.018 | 136.3 | 136.3 |
| bank · ExtraTreesClassifier (32 trees) | 36,168 / 9,043 × 50 | Old Rust | 0.428640 | 986.269 (985.801–1,026.865) | 28.522 (25.776–29.533) | 3.154 | 101.5 | 108.4 |
| bank · ExtraTreesClassifier (32 trees) | 36,168 / 9,043 × 50 | New Rust | 0.428640 | 512.255 (503.048–545.281) | 9.689 (9.653–10.735) | 1.071 | 99.3 | 106.1 |
| bank · ExtraTreesClassifier (32 trees) | 36,168 / 9,043 × 50 | Python | 0.429022 | 411.999 (403.699–415.936) | 18.420 (18.271–18.554) | 2.037 | 167.2 | 169.0 |
| bank · HistGradientBoostingClassifier | 36,168 / 9,043 × 50 | Old Rust | 0.460730 | 491.768 (463.930–502.494) | 1.598 (1.533–1.658) | 0.177 | 95.2 | 100.3 |
| bank · HistGradientBoostingClassifier | 36,168 / 9,043 × 50 | New Rust | 0.460730 | 451.872 (451.311–475.641) | 1.398 (1.365–1.485) | 0.155 | 95.9 | 99.9 |
| bank · HistGradientBoostingClassifier | 36,168 / 9,043 × 50 | Python | 0.460730 | 238.353 (237.800–243.297) | 8.734 (8.503–9.677) | 0.966 | 149.0 | 150.8 |
| fraud · LogisticRegression | 227,845 / 56,962 × 30 | Old Rust | 0.737544 | 96.378 (93.670–99.041) | 0.852 (0.852–0.857) | 0.015 | 187.8 | 201.3 |
| fraud · LogisticRegression | 227,845 / 56,962 × 30 | New Rust | 0.737544 | 97.645 (96.534–105.625) | 1.019 (0.944–1.040) | 0.018 | 188.3 | 202.1 |
| fraud · LogisticRegression | 227,845 / 56,962 × 30 | Python | 0.740412 | 57.852 (57.281–60.928) | 0.494 (0.488–0.520) | 0.009 | 196.7 | 197.0 |
| fraud · ExtraTreesClassifier (32 trees) | 227,845 / 56,962 × 30 | Old Rust | 0.785131 | 4,997.325 (4,819.255–5,055.926) | 173.434 (153.072–177.018) | 3.045 | 196.3 | 213.1 |
| fraud · ExtraTreesClassifier (32 trees) | 227,845 / 56,962 × 30 | New Rust | 0.785131 | 1,552.663 (1,519.829–1,579.040) | 58.939 (58.497–59.041) | 1.035 | 192.7 | 209.7 |
| fraud · ExtraTreesClassifier (32 trees) | 227,845 / 56,962 × 30 | Python | 0.795105 | 2,765.180 (2,591.134–2,903.722) | 61.010 (60.913–61.453) | 1.071 | 249.0 | 264.0 |
| fraud · HistGradientBoostingClassifier | 227,845 / 56,962 × 30 | Old Rust | 0.722263 | 1,132.051 (1,068.465–1,176.212) | 14.242 (13.040–16.762) | 0.250 | 202.4 | 221.0 |
| fraud · HistGradientBoostingClassifier | 227,845 / 56,962 × 30 | New Rust | 0.722263 | 1,075.573 (1,067.472–1,111.577) | 12.652 (12.585–12.980) | 0.222 | 204.2 | 220.5 |
| fraud · HistGradientBoostingClassifier | 227,845 / 56,962 × 30 | Python | 0.722263 | 642.511 (621.890–688.368) | 21.645 (21.403–21.681) | 0.380 | 266.6 | 268.8 |
| har · LogisticRegression | 7,352 / 2,947 × 561 | Old Rust | 0.954473 | 2,432.762 (2,388.796–2,447.845) | 6.592 (6.426–6.838) | 2.237 | 135.3 | 148.4 |
| har · LogisticRegression | 7,352 / 2,947 × 561 | New Rust | 0.954473 | 757.335 (752.155–780.948) | 1.806 (1.728–1.870) | 0.613 | 135.3 | 148.5 |
| har · LogisticRegression | 7,352 / 2,947 × 561 | Python | 0.954675 | 225.791 (224.220–229.532) | 0.574 (0.534–0.687) | 0.195 | 163.2 | 163.3 |
| har · ExtraTreesClassifier (32 trees) | 7,352 / 2,947 × 561 | Old Rust | 0.926774 | 428.865 (422.951–442.882) | 9.628 (9.178–9.658) | 3.267 | 138.8 | 151.9 |
| har · ExtraTreesClassifier (32 trees) | 7,352 / 2,947 × 561 | New Rust | 0.926774 | 404.208 (403.388–407.253) | 5.634 (5.508–6.013) | 1.912 | 138.5 | 151.5 |
| har · ExtraTreesClassifier (32 trees) | 7,352 / 2,947 × 561 | Python | 0.929380 | 276.478 (260.009–304.149) | 6.531 (6.310–6.895) | 2.216 | 192.4 | 199.3 |
| har · HistGradientBoostingClassifier | 7,352 / 2,947 × 561 | Old Rust | 0.928265 | 2,499.149 (2,475.826–2,627.825) | 7.758 (6.575–8.162) | 2.633 | 140.9 | 154.0 |
| har · HistGradientBoostingClassifier | 7,352 / 2,947 × 561 | New Rust | 0.928265 | 2,464.272 (2,456.682–2,614.614) | 5.530 (4.776–5.795) | 1.877 | 140.6 | 153.8 |
| har · HistGradientBoostingClassifier | 7,352 / 2,947 × 561 | Python | 0.927594 | 1,803.241 (1,777.852–1,975.005) | 10.606 (10.107–17.035) | 3.599 | 204.0 | 207.8 |
| cover · LogisticRegression | 464,809 / 116,203 × 54 | Old Rust | 0.723579 | 29,610.773 (29,341.008–31,390.019) | 36.452 (35.720–36.774) | 0.314 | 514.1 | 569.1 |
| cover · LogisticRegression | 464,809 / 116,203 × 54 | New Rust | 0.723579 | 12,922.056 (11,888.534–13,728.849) | 18.326 (18.174–18.675) | 0.158 | 513.3 | 569.6 |
| cover · LogisticRegression | 464,809 / 116,203 × 54 | Python | 0.723458 | 16,742.729 (10,877.899–17,347.385) | 12.906 (12.309–14.944) | 0.111 | 423.5 | 436.9 |
| fashion · RidgeClassifier | 60,000 / 10,000 × 784 | Old Rust | 0.811200 | 33,487.921 (30,583.531–33,937.902) | 11.246 (11.068–11.675) | 1.125 | 1576.0 | 1635.2 |
| fashion · RidgeClassifier | 60,000 / 10,000 × 784 | New Rust | 0.811200 | 2,446.324 (2,315.768–2,502.367) | 12.925 (12.468–13.134) | 1.292 | 866.5 | 929.3 |
| fashion · RidgeClassifier | 60,000 / 10,000 × 784 | Python | 0.811200 | 270.292 (223.519–284.297) | 4.602 (3.756–4.665) | 0.460 | 1291.2 | 1292.2 |
| news · MultinomialNB | 11,314 / 7,532 × 39,423 | Old Rust | 0.671604 | 4.750 (4.635–5.056) | 16.524 (15.263–18.293) | 2.194 | 108.9 | 115.1 |
| news · MultinomialNB | 11,314 / 7,532 × 39,423 | New Rust | 0.671604 | 5.330 (5.327–5.744) | 19.664 (16.391–20.556) | 2.611 | 109.1 | 115.3 |
| news · MultinomialNB | 11,314 / 7,532 × 39,423 | Python | 0.671604 | 10.832 (10.639–11.100) | 6.884 (6.438–7.546) | 0.914 | 155.0 | 158.0 |
| imdb · MultinomialNB | 25,000 / 25,000 × 44,798 | Old Rust | 0.818960 | 6.127 (6.009–6.363) | 14.953 (14.953–15.322) | 0.598 | 217.0 | 217.7 |
| imdb · MultinomialNB | 25,000 / 25,000 × 44,798 | New Rust | 0.818960 | 6.746 (6.210–6.786) | 17.094 (14.854–17.574) | 0.684 | 216.6 | 217.1 |
| imdb · MultinomialNB | 25,000 / 25,000 × 44,798 | Python | 0.818960 | 4.748 (4.688–4.798) | 9.882 (9.522–10.422) | 0.395 | 187.7 | 188.3 |
| movies · Ridge | 80,000 / 20,000 × 2,593 | Old Rust | 0.953641 | 75.638 (74.560–78.275) | 0.133 (0.130–0.253) | 0.007 | 67.6 | 68.0 |
| movies · Ridge | 80,000 / 20,000 × 2,593 | New Rust | 0.953641 | 77.016 (72.919–77.522) | 0.109 (0.100–0.120) | 0.005 | 68.0 | 68.4 |
| movies · Ridge | 80,000 / 20,000 × 2,593 | Python | 0.953641 | 22.525 (22.447–25.061) | 0.067 (0.057–0.092) | 0.003 | 128.8 | 131.7 |
| adult · LogisticRegression | 32,561 / 16,281 × 108 | Old Rust | 0.904374 | 75.147 (73.318–89.735) | 1.027 (0.969–1.078) | 0.063 | 128.2 | 141.8 |
| adult · LogisticRegression | 32,561 / 16,281 × 108 | New Rust | 0.904374 | 82.761 (82.365–91.794) | 0.985 (0.965–1.002) | 0.060 | 127.9 | 141.7 |
| adult · LogisticRegression | 32,561 / 16,281 × 108 | Python | 0.904367 | 28.044 (27.999–29.478) | 0.415 (0.409–0.453) | 0.025 | 159.5 | 159.5 |
| ames · Ridge | 1,168 / 292 × 301 | Old Rust | 0.125223 | 4.942 (4.673–5.625) | 0.027 (0.027–0.036) | 0.091 | 66.2 | 66.8 |
| ames · Ridge | 1,168 / 292 × 301 | New Rust | 0.125223 | 4.706 (4.681–4.837) | 0.029 (0.029–0.031) | 0.100 | 66.0 | 66.3 |
| ames · Ridge | 1,168 / 292 × 301 | Python | 0.125223 | 1.187 (1.127–1.306) | 0.047 (0.039–0.085) | 0.161 | 124.8 | 124.9 |
| ecg · ExtraTreesClassifier (32 trees) | 500 / 4,500 × 140 | Old Rust | 0.541781 | 6.090 (6.032–6.168) | 5.636 (5.552–6.197) | 1.252 | 65.9 | 71.1 |
| ecg · ExtraTreesClassifier (32 trees) | 500 / 4,500 × 140 | New Rust | 0.541781 | 6.080 (5.936–6.149) | 3.663 (3.518–3.765) | 0.814 | 65.5 | 70.7 |
| ecg · ExtraTreesClassifier (32 trees) | 500 / 4,500 × 140 | Python | 0.558710 | 14.371 (14.352–16.302) | 4.115 (4.044–4.445) | 0.914 | 131.8 | 134.3 |
| thyroid · IsolationForest (64 trees) seed42 | 5,744 / 1,456 × 6 | Old Rust | 0.285304 | 0.552 (0.518–0.598) | 2.297 (2.239–2.328) | 1.578 | 59.2 | 59.4 |
| thyroid · IsolationForest (64 trees) seed42 | 5,744 / 1,456 × 6 | New Rust | 0.285304 | 0.571 (0.555–0.628) | 2.407 (2.347–2.513) | 1.653 | 58.9 | 59.1 |
| thyroid · IsolationForest (64 trees) seed42 | 5,744 / 1,456 × 6 | Python | 0.321842 | 28.345 (27.635–29.984) | 3.444 (3.380–3.493) | 2.365 | 127.5 | 127.7 |
| thyroid · IsolationForest (64 trees) seed43 | 5,766 / 1,434 × 6 | Old Rust | 0.307204 | 0.524 (0.517–0.579) | 2.383 (2.370–2.400) | 1.662 | 59.1 | 59.3 |
| thyroid · IsolationForest (64 trees) seed43 | 5,766 / 1,434 × 6 | New Rust | 0.307204 | 0.551 (0.512–0.653) | 2.455 (2.317–2.493) | 1.712 | 59.2 | 59.4 |
| thyroid · IsolationForest (64 trees) seed43 | 5,766 / 1,434 × 6 | Python | 0.337060 | 26.640 (26.599–29.256) | 3.785 (3.581–3.871) | 2.639 | 127.6 | 127.9 |
| thyroid · IsolationForest (64 trees) seed44 | 5,758 / 1,442 × 6 | Old Rust | 0.330511 | 0.862 (0.812–0.873) | 3.334 (2.655–4.253) | 2.312 | 60.1 | 60.4 |
| thyroid · IsolationForest (64 trees) seed44 | 5,758 / 1,442 × 6 | New Rust | 0.330511 | 0.585 (0.555–0.637) | 2.477 (2.465–2.486) | 1.717 | 59.2 | 59.4 |
| thyroid · IsolationForest (64 trees) seed44 | 5,758 / 1,442 × 6 | Python | 0.338742 | 25.537 (25.206–25.680) | 3.543 (3.486–3.592) | 2.457 | 127.2 | 127.5 |
| shuttle · IsolationForest (64 trees) seed42 | 39,278 / 9,819 × 9 | Old Rust | 0.977413 | 0.651 (0.618–0.728) | 16.152 (15.658–16.482) | 1.645 | 65.1 | 66.0 |
| shuttle · IsolationForest (64 trees) seed42 | 39,278 / 9,819 × 9 | New Rust | 0.977413 | 0.649 (0.637–0.695) | 15.753 (15.698–16.178) | 1.604 | 64.8 | 65.8 |
| shuttle · IsolationForest (64 trees) seed42 | 39,278 / 9,819 × 9 | Python | 0.985032 | 40.890 (40.651–43.632) | 15.849 (15.781–16.270) | 1.614 | 132.7 | 132.8 |
| shuttle · IsolationForest (64 trees) seed43 | 39,278 / 9,819 × 9 | Old Rust | 0.970213 | 0.810 (0.763–0.824) | 16.502 (15.944–16.677) | 1.681 | 64.9 | 65.9 |
| shuttle · IsolationForest (64 trees) seed43 | 39,278 / 9,819 × 9 | New Rust | 0.970213 | 0.700 (0.663–0.782) | 16.046 (15.780–16.726) | 1.634 | 64.8 | 65.8 |
| shuttle · IsolationForest (64 trees) seed43 | 39,278 / 9,819 × 9 | Python | 0.964887 | 37.889 (37.163–38.531) | 15.356 (15.296–15.373) | 1.564 | 131.8 | 131.9 |
| shuttle · IsolationForest (64 trees) seed44 | 39,278 / 9,819 × 9 | Old Rust | 0.979068 | 0.694 (0.627–0.727) | 16.789 (16.489–17.878) | 1.710 | 64.8 | 65.8 |
| shuttle · IsolationForest (64 trees) seed44 | 39,278 / 9,819 × 9 | New Rust | 0.979068 | 0.664 (0.640–0.736) | 15.947 (15.820–16.661) | 1.624 | 64.8 | 65.8 |
| shuttle · IsolationForest (64 trees) seed44 | 39,278 / 9,819 × 9 | Python | 0.958101 | 37.744 (37.143–42.327) | 16.084 (15.906–16.111) | 1.638 | 132.2 | 132.6 |
| veterans · LogisticRegression fold1 | 11,124 / 28 × 11 | Old Rust | 0.676966 | 1.624 (1.616–1.638) | 0.004 (0.002–0.006) | 0.134 | 61.2 | 61.4 |
| veterans · LogisticRegression fold1 | 11,124 / 28 × 11 | New Rust | 0.676966 | 1.639 (1.621–1.690) | 0.005 (0.002–0.007) | 0.176 | 61.2 | 61.4 |
| veterans · LogisticRegression fold1 | 11,124 / 28 × 11 | Python | 0.676966 | 1.576 (1.527–1.778) | 0.040 (0.034–0.056) | 1.414 | 118.3 | 118.3 |
| veterans · LogisticRegression fold2 | 11,120 / 28 × 11 | Old Rust | 0.699438 | 1.634 (1.605–1.639) | 0.002 (0.002–0.009) | 0.083 | 61.1 | 61.3 |
| veterans · LogisticRegression fold2 | 11,120 / 28 × 11 | New Rust | 0.699438 | 1.618 (1.615–1.642) | 0.003 (0.002–0.009) | 0.110 | 61.0 | 61.3 |
| veterans · LogisticRegression fold2 | 11,120 / 28 × 11 | Python | 0.699438 | 1.611 (1.572–1.853) | 0.040 (0.034–0.055) | 1.426 | 118.2 | 118.3 |
| veterans · LogisticRegression fold3 | 11,242 / 27 × 11 | Old Rust | 0.722222 | 1.674 (1.659–1.717) | 0.002 (0.002–0.007) | 0.082 | 61.3 | 61.5 |
| veterans · LogisticRegression fold3 | 11,242 / 27 × 11 | New Rust | 0.722222 | 1.651 (1.619–1.824) | 0.002 (0.002–0.007) | 0.065 | 61.1 | 61.4 |
| veterans · LogisticRegression fold3 | 11,242 / 27 × 11 | Python | 0.722222 | 1.746 (1.615–2.042) | 0.046 (0.035–0.078) | 1.719 | 118.1 | 118.2 |
| veterans · LogisticRegression fold4 | 11,370 / 27 × 11 | Old Rust | 0.706790 | 1.820 (1.750–1.907) | 0.002 (0.001–0.005) | 0.066 | 61.3 | 61.5 |
| veterans · LogisticRegression fold4 | 11,370 / 27 × 11 | New Rust | 0.706790 | 1.689 (1.681–1.715) | 0.004 (0.002–0.011) | 0.167 | 61.2 | 61.5 |
| veterans · LogisticRegression fold4 | 11,370 / 27 × 11 | Python | 0.706790 | 1.791 (1.683–1.961) | 0.037 (0.033–0.051) | 1.386 | 118.5 | 118.5 |
| veterans · LogisticRegression fold5 | 11,338 / 27 × 11 | Old Rust | 0.762195 | 1.698 (1.696–1.726) | 0.002 (0.002–0.009) | 0.077 | 61.2 | 61.5 |
| veterans · LogisticRegression fold5 | 11,338 / 27 × 11 | New Rust | 0.762195 | 1.693 (1.676–1.711) | 0.002 (0.002–0.011) | 0.071 | 61.3 | 61.6 |
| veterans · LogisticRegression fold5 | 11,338 / 27 × 11 | Python | 0.762195 | 2.098 (1.883–2.193) | 0.040 (0.035–0.052) | 1.463 | 118.1 | 118.2 |
| cifar · RidgeClassifier | 50,000 / 10,000 × 192 | Old Rust | 0.407100 | 1,326.559 (1,321.877–1,329.212) | 1.599 (1.587–1.618) | 0.160 | 378.1 | 393.1 |
| cifar · RidgeClassifier | 50,000 / 10,000 × 192 | New Rust | 0.407100 | 92.219 (91.929–92.233) | 1.560 (1.550–1.626) | 0.156 | 231.5 | 246.5 |
| cifar · RidgeClassifier | 50,000 / 10,000 × 192 | Python | 0.407100 | 24.016 (23.876–24.081) | 0.696 (0.667–0.740) | 0.070 | 365.8 | 365.9 |
| esc · RidgeClassifier fold1 | 1,600 / 400 × 128 | Old Rust | 0.270000 | 18.024 (17.989–18.233) | 0.145 (0.142–0.148) | 0.363 | 67.1 | 67.5 |
| esc · RidgeClassifier fold1 | 1,600 / 400 × 128 | New Rust | 0.270000 | 2.186 (2.181–2.241) | 0.144 (0.143–0.160) | 0.361 | 64.4 | 64.7 |
| esc · RidgeClassifier fold1 | 1,600 / 400 × 128 | Python | 0.270000 | 1.242 (1.223–1.353) | 0.084 (0.080–0.115) | 0.209 | 124.2 | 124.3 |
| esc · RidgeClassifier fold2 | 1,598 / 400 × 128 | Old Rust | 0.280000 | 17.999 (17.842–18.007) | 0.146 (0.145–0.149) | 0.366 | 67.1 | 67.4 |
| esc · RidgeClassifier fold2 | 1,598 / 400 × 128 | New Rust | 0.280000 | 2.241 (2.214–2.255) | 0.145 (0.142–0.156) | 0.361 | 64.5 | 64.8 |
| esc · RidgeClassifier fold2 | 1,598 / 400 × 128 | Python | 0.280000 | 1.249 (1.233–1.320) | 0.094 (0.083–0.143) | 0.234 | 124.3 | 124.4 |
| esc · RidgeClassifier fold3 | 1,598 / 400 × 128 | Old Rust | 0.260000 | 18.114 (17.853–18.307) | 0.147 (0.145–0.164) | 0.366 | 67.4 | 67.7 |
| esc · RidgeClassifier fold3 | 1,598 / 400 × 128 | New Rust | 0.260000 | 2.214 (2.191–2.307) | 0.146 (0.143–0.162) | 0.365 | 64.5 | 64.7 |
| esc · RidgeClassifier fold3 | 1,598 / 400 × 128 | Python | 0.260000 | 1.301 (1.300–1.445) | 0.085 (0.079–0.095) | 0.212 | 124.0 | 124.1 |
| esc · RidgeClassifier fold4 | 1,597 / 400 × 128 | Old Rust | 0.292500 | 19.379 (19.173–19.540) | 0.149 (0.146–0.158) | 0.373 | 67.1 | 67.4 |
| esc · RidgeClassifier fold4 | 1,597 / 400 × 128 | New Rust | 0.292500 | 2.208 (2.174–2.239) | 0.151 (0.142–0.165) | 0.376 | 64.4 | 64.7 |
| esc · RidgeClassifier fold4 | 1,597 / 400 × 128 | Python | 0.292500 | 1.235 (1.227–1.363) | 0.092 (0.083–0.139) | 0.229 | 124.2 | 124.3 |
| esc · RidgeClassifier fold5 | 1,598 / 400 × 128 | Old Rust | 0.295000 | 17.829 (17.755–17.834) | 0.149 (0.143–0.155) | 0.373 | 66.9 | 67.2 |
| esc · RidgeClassifier fold5 | 1,598 / 400 × 128 | New Rust | 0.295000 | 2.300 (2.268–2.314) | 0.147 (0.146–0.149) | 0.367 | 64.5 | 64.8 |
| esc · RidgeClassifier fold5 | 1,598 / 400 × 128 | Python | 0.295000 | 1.222 (1.202–1.359) | 0.090 (0.081–0.137) | 0.226 | 124.2 | 124.3 |
| mol · ExtraTreesClassifier (32 trees) | 32,901 / 4,113 × 120 | Old Rust | 0.764042 | 2,648.073 (2,639.912–2,651.308) | 10.272 (9.829–10.668) | 2.498 | 128.8 | 133.1 |
| mol · ExtraTreesClassifier (32 trees) | 32,901 / 4,113 × 120 | New Rust | 0.764042 | 872.137 (867.615–890.865) | 4.328 (4.197–4.348) | 1.052 | 127.0 | 131.7 |
| mol · ExtraTreesClassifier (32 trees) | 32,901 / 4,113 × 120 | Python | 0.757127 | 313.524 (298.639–359.870) | 3.900 (3.813–3.985) | 0.948 | 178.3 | 181.9 |
| arxiv · RidgeClassifier | 90,941 / 48,603 × 128 | Old Rust | 0.468695 | 1,414.678 (1,388.583–1,450.516) | 13.859 (13.434–14.267) | 0.285 | 523.8 | 524.1 |
| arxiv · RidgeClassifier | 90,941 / 48,603 × 128 | New Rust | 0.468695 | 112.766 (111.289–114.259) | 14.421 (14.361–14.569) | 0.297 | 346.3 | 347.8 |
| arxiv · RidgeClassifier | 90,941 / 48,603 × 128 | Python | 0.468695 | 40.243 (39.671–41.431) | 4.906 (4.824–5.123) | 0.101 | 522.0 | 522.1 |
| beir · TfidfTransformer | 5,183 / 300 × 35,899 | Old Rust | 0.628553 | 6.269 (6.032–6.853) | 74.109 (73.661–76.107) | 247.031 | 88.9 | 143.9 |
| beir · TfidfTransformer | 5,183 / 300 × 35,899 | New Rust | 0.628553 | 6.599 (6.210–6.895) | 74.856 (74.099–76.757) | 249.521 | 89.2 | 144.1 |
| beir · TfidfTransformer | 5,183 / 300 × 35,899 | Python | 0.628553 | 5.337 (5.143–5.366) | 75.219 (73.862–75.225) | 250.730 | 127.0 | 182.0 |
| credit · LogisticRegression | 246,008 / 61,503 × 28 | Old Rust | 0.737887 | 94.968 (94.366–99.317) | 0.951 (0.920–1.000) | 0.015 | 191.4 | 205.5 |
| credit · LogisticRegression | 246,008 / 61,503 × 28 | New Rust | 0.737887 | 91.400 (89.203–95.402) | 0.862 (0.858–0.867) | 0.014 | 189.6 | 203.8 |
| credit · LogisticRegression | 246,008 / 61,503 × 28 | Python | 0.737893 | 82.032 (73.681–85.735) | 0.510 (0.489–0.534) | 0.008 | 207.3 | 209.6 |
| ieee · LogisticRegression | 472,431 / 118,109 × 35 | Old Rust | 0.768767 | 1,227.477 (1,211.638–1,243.666) | 2.272 (2.217–2.398) | 0.019 | 366.3 | 399.9 |
| ieee · LogisticRegression | 472,431 / 118,109 × 35 | New Rust | 0.768767 | 1,204.103 (1,197.175–1,219.651) | 2.091 (2.087–2.107) | 0.018 | 366.5 | 401.0 |
| ieee · LogisticRegression | 472,431 / 118,109 × 35 | Python | 0.770620 | 597.172 (587.781–625.265) | 1.200 (1.113–1.200) | 0.010 | 294.9 | 296.7 |
| porto · LogisticRegression | 476,169 / 119,043 × 57 | Old Rust | 0.251322 | 254.918 (251.076–255.706) | 3.387 (3.337–3.501) | 0.028 | 548.5 | 602.4 |
| porto · LogisticRegression | 476,169 / 119,043 × 57 | New Rust | 0.251322 | 256.141 (254.005–269.757) | 3.448 (3.406–3.480) | 0.029 | 548.2 | 602.2 |
| porto · LogisticRegression | 476,169 / 119,043 × 57 | Python | 0.251319 | 103.593 (101.169–106.073) | 1.611 (1.553–1.642) | 0.014 | 396.1 | 398.3 |
| santander · LogisticRegression | 160,000 / 40,000 × 200 | Old Rust | 0.859873 | 206.029 (204.915–208.221) | 5.058 (4.790–5.570) | 0.126 | 617.5 | 679.0 |
| santander · LogisticRegression | 160,000 / 40,000 × 200 | New Rust | 0.859873 | 208.757 (207.815–217.631) | 5.427 (5.388–5.669) | 0.136 | 618.2 | 679.7 |
| santander · LogisticRegression | 160,000 / 40,000 × 200 | Python | 0.859862 | 51.252 (51.205–51.670) | 1.563 (1.558–1.577) | 0.039 | 430.2 | 430.3 |
| olist · LogisticRegression | 74,850 / 9,695 × 34 | Old Rust | 0.131817 | 20.887 (20.687–21.024) | 0.175 (0.167–0.189) | 0.018 | 104.5 | 107.2 |
| olist · LogisticRegression | 74,850 / 9,695 × 34 | New Rust | 0.131817 | 20.618 (20.541–20.921) | 0.192 (0.179–0.263) | 0.020 | 104.2 | 107.1 |
| olist · LogisticRegression | 74,850 / 9,695 × 34 | Python | 0.131604 | 12.485 (11.923–13.059) | 0.155 (0.125–0.164) | 0.016 | 142.3 | 142.4 |
| rossmann · Ridge | 804,056 / 46,830 × 3,382 | Old Rust | 0.187606 | 872.456 (872.104–892.823) | 0.606 (0.582–0.645) | 0.013 | 324.4 | 334.0 |
| rossmann · Ridge | 804,056 / 46,830 × 3,382 | New Rust | 0.187606 | 977.125 (950.444–988.175) | 0.597 (0.589–0.653) | 0.013 | 324.5 | 334.0 |
| rossmann · Ridge | 804,056 / 46,830 × 3,382 | Python | 0.187602 | 285.600 (275.555–289.390) | 0.205 (0.197–0.229) | 0.004 | 307.3 | 307.4 |
| amazon · Ridge | 111,835 / 112,433 × 6 | Old Rust | 0.018625 | 1.717 (1.520–1.719) | 0.347 (0.346–0.404) | 0.003 | 76.2 | 81.8 |
| amazon · Ridge | 111,835 / 112,433 × 6 | New Rust | 0.018625 | 1.682 (1.648–1.825) | 0.361 (0.352–0.365) | 0.003 | 76.0 | 81.5 |
| amazon · Ridge | 111,835 / 112,433 × 6 | Python | 0.018625 | 3.403 (3.373–3.516) | 0.348 (0.340–0.378) | 0.003 | 134.1 | 134.6 |
| energy · Ridge fold1 | 576 / 192 × 8 | Old Rust | 3.760723 | 0.048 (0.046–0.061) | 0.003 (0.002–0.007) | 0.014 | 59.0 | 59.3 |
| energy · Ridge fold1 | 576 / 192 × 8 | New Rust | 3.760723 | 0.026 (0.021–0.035) | 0.002 (0.002–0.004) | 0.012 | 58.7 | 59.0 |
| energy · Ridge fold1 | 576 / 192 × 8 | Python | 3.760723 | 0.279 (0.267–0.490) | 0.037 (0.030–0.068) | 0.192 | 118.1 | 118.2 |
| energy · Ridge fold2 | 576 / 192 × 8 | Old Rust | 3.887301 | 0.051 (0.048–0.058) | 0.002 (0.002–0.006) | 0.011 | 58.7 | 59.0 |
| energy · Ridge fold2 | 576 / 192 × 8 | New Rust | 3.887301 | 0.034 (0.030–0.042) | 0.002 (0.002–0.006) | 0.011 | 58.7 | 59.0 |
| energy · Ridge fold2 | 576 / 192 × 8 | Python | 3.887301 | 0.218 (0.193–0.315) | 0.034 (0.027–0.077) | 0.177 | 117.8 | 117.8 |
| energy · Ridge fold3 | 640 / 128 × 8 | Old Rust | 1.834645 | 0.054 (0.049–0.062) | 0.002 (0.002–0.008) | 0.017 | 58.8 | 59.0 |
| energy · Ridge fold3 | 640 / 128 × 8 | New Rust | 1.835323 | 0.026 (0.023–0.030) | 0.002 (0.001–0.006) | 0.014 | 58.7 | 59.0 |
| energy · Ridge fold3 | 640 / 128 × 8 | Python | 1.835323 | 0.220 (0.196–0.311) | 0.037 (0.030–0.065) | 0.293 | 117.6 | 117.7 |
| energy · Ridge fold4 | 640 / 128 × 8 | Old Rust | 5.781733 | 0.069 (0.066–0.103) | 0.005 (0.002–0.005) | 0.037 | 59.3 | 59.5 |
| energy · Ridge fold4 | 640 / 128 × 8 | New Rust | 5.781733 | 0.025 (0.024–0.039) | 0.002 (0.002–0.005) | 0.015 | 58.9 | 59.1 |
| energy · Ridge fold4 | 640 / 128 × 8 | Python | 5.781733 | 0.226 (0.197–0.329) | 0.036 (0.029–0.072) | 0.280 | 117.6 | 117.7 |
| energy · Ridge fold5 | 640 / 128 × 8 | Old Rust | 6.777532 | 0.110 (0.080–0.161) | 0.006 (0.003–0.012) | 0.044 | 59.2 | 59.4 |
| energy · Ridge fold5 | 640 / 128 × 8 | New Rust | 6.777532 | 0.024 (0.022–0.029) | 0.002 (0.002–0.009) | 0.019 | 58.8 | 59.1 |
| energy · Ridge fold5 | 640 / 128 × 8 | Python | 6.777532 | 0.225 (0.196–0.318) | 0.034 (0.027–0.081) | 0.266 | 118.2 | 118.3 |
| m5 · Ridge | 30,490 / 30,490 × 56 | Old Rust | 0.749083 | 92.490 (92.281–92.506) | 2.479 (2.369–2.625) | 0.081 | 144.2 | 144.5 |
| m5 · Ridge | 30,490 / 30,490 × 56 | New Rust | 0.749083 | 12.142 (11.564–12.321) | 2.600 (2.493–3.142) | 0.085 | 118.0 | 118.3 |
| m5 · Ridge | 30,490 / 30,490 × 56 | Python | 0.749083 | 3.793 (3.720–4.071) | 1.012 (0.982–1.069) | 0.033 | 170.0 | 176.6 |
| digits · KMeans seed42 | 1,797 / 1,797 × 64 | Old Rust | 0.515027 | 8.883 (8.191–8.915) | 0.270 (0.269–0.347) | 0.150 | 61.8 | 62.1 |
| digits · KMeans seed42 | 1,797 / 1,797 × 64 | New Rust | 0.515027 | 5.705 (5.678–5.764) | 0.221 (0.214–0.340) | 0.123 | 61.8 | 62.1 |
| digits · KMeans seed42 | 1,797 / 1,797 × 64 | Python | 0.515027 | 2.577 (2.510–2.773) | 0.104 (0.102–0.117) | 0.058 | 128.8 | 128.8 |
| digits · KMeans seed43 | 1,797 / 1,797 × 64 | Old Rust | 0.472154 | 5.533 (5.194–5.689) | 0.283 (0.282–0.293) | 0.157 | 61.8 | 62.0 |
| digits · KMeans seed43 | 1,797 / 1,797 × 64 | New Rust | 0.472154 | 3.724 (3.711–3.731) | 0.217 (0.213–0.239) | 0.121 | 61.9 | 62.2 |
| digits · KMeans seed43 | 1,797 / 1,797 × 64 | Python | 0.472154 | 2.012 (1.865–2.086) | 0.119 (0.116–0.146) | 0.066 | 128.6 | 128.6 |
| digits · KMeans seed44 | 1,797 / 1,797 × 64 | Old Rust | 0.533373 | 6.992 (6.925–7.064) | 0.276 (0.266–0.280) | 0.154 | 61.6 | 61.9 |
| digits · KMeans seed44 | 1,797 / 1,797 × 64 | New Rust | 0.533373 | 4.866 (4.800–4.903) | 0.238 (0.223–0.242) | 0.132 | 61.8 | 62.1 |
| digits · KMeans seed44 | 1,797 / 1,797 × 64 | Python | 0.533373 | 2.373 (2.282–2.542) | 0.109 (0.105–0.125) | 0.061 | 128.2 | 128.3 |
| mnist · KMeans pixels | 60,000 / 10,000 × 784 | Old Rust | 0.403808 | 7,289.053 (7,274.070–7,435.443) | 38.103 (38.014–38.651) | 3.810 | 838.9 | 899.1 |
| mnist · KMeans pixels | 60,000 / 10,000 × 784 | New Rust | 0.403808 | 2,601.970 (2,571.039–2,755.658) | 16.682 (16.558–19.129) | 1.668 | 838.4 | 898.8 |
| mnist · KMeans pixels | 60,000 / 10,000 × 784 | Python | 0.403808 | 519.719 (518.894–543.054) | 2.885 (2.867–3.108) | 0.289 | 910.0 | 910.6 |
| mnist · KMeans PCA32 | 60,000 / 10,000 × 32 | Old Rust | 0.399322 | 136.171 (134.804–136.257) | 0.726 (0.684–0.754) | 0.073 | 92.5 | 95.3 |
| mnist · KMeans PCA32 | 60,000 / 10,000 × 32 | New Rust | 0.399322 | 110.995 (108.851–117.759) | 0.592 (0.591–0.634) | 0.059 | 92.2 | 95.1 |
| mnist · KMeans PCA32 | 60,000 / 10,000 × 32 | Python | 0.399322 | 61.779 (60.822–62.206) | 0.324 (0.315–0.342) | 0.032 | 159.3 | 159.8 |
| electricity · GaussianNB raw | 1,000 / 44,312 × 8 | Old Rust | 0.724883 | 168.366 (166.498–168.817) | 41.216 (41.199–41.683) | 0.930 | 62.7 | 62.7 |
| electricity · GaussianNB raw | 1,000 / 44,312 × 8 | New Rust | 0.724883 | 169.061 (167.120–173.495) | 41.772 (40.958–42.547) | 0.943 | 62.5 | 62.5 |
| electricity · GaussianNB raw | 1,000 / 44,312 × 8 | Python | 0.724883 | 4,401.352 (4,329.121–4,792.916) | 1,902.183 (1,869.691–2,072.574) | 42.927 | 109.9 | 109.9 |
| electricity · GaussianNB history | 1,000 / 44,312 × 3 | Old Rust | 0.899102 | 173.203 (172.280–178.688) | 39.840 (39.682–40.924) | 0.899 | 61.1 | 61.1 |
| electricity · GaussianNB history | 1,000 / 44,312 × 3 | New Rust | 0.899102 | 180.414 (169.241–197.448) | 42.240 (39.907–45.447) | 0.953 | 61.0 | 61.0 |
| electricity · GaussianNB history | 1,000 / 44,312 × 3 | Python | 0.899102 | 4,556.352 (4,336.873–4,682.232) | 1,964.983 (1,877.682–2,029.384) | 44.344 | 108.6 | 108.6 |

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
- **thyroid**: adbench-classical-2; 80/20 by unique vector; unlabelled mixture. prevalence: 0.07898351648351648
- **shuttle**: adbench-classical-32; 80/20 by unique vector; unlabelled mixture. prevalence: 0.07444749974539158
- **veterans**: sksurv-0.25.0; 5 stratified subject folds; mirrored comparable training pairs. training_subjects: 109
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
- **energy**: uci-242; 5 geometry folds, first five design columns.
- **m5**: kaggle; d_1914–1941; 12 levels, 28-day dollar weights, history-only scales.
- **digits**: sklearn-1.8.0; full-set clustering; labels only for ARI.
- **mnist**: openml-554-v1; official 60k/10k, labels only for ARI.
- **electricity**: openml-151-v1; 1000 warmup; predict then update each row, rolling 1000.
