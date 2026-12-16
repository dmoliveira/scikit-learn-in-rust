# What did the experiments establish?

These are dated observations. Follow each link for assumptions, inputs,
commands and raw results. A benchmark, a proof and a comparison against a
specific Python version answer different questions.

## Release questions

1. [Can I rely on an operation?](../reliability/README.md) The evidence
   viewer distinguishes exports and pipeline checks from direct comparisons.
   Ten estimators have ordinary, difficult and invalid cases. A bootstrap
   forest differed by 1/7 in probability despite matching labels. In a
   [binary pipeline](../reliability/README.md#is-that-label-change-leakage-or-rounding),
   a margin difference of just `5.55e−17` changed two labels.
2. [Can an online model beat the last reading?](../streams/replication.md)
   All six historical comparisons favored persistence. In a [fresh 140-minute
   pilot](../streams/replication.md#fresh-pilot-which-signs-repeated-on-16-december)
   three changed sign. The later-week evaluation is a separate, predeclared study.
3. [How large a batch changes the result?](performance.md) The digits k-NN
   crossover fell between one and 32 queries on Apple Silicon. Neither
   784-pixel dataset crossed over. At 32 queries the first byte loop lost
   on Linux, but a revised x86 loop beat the baseline on the same Xeon.
   [Reverse class priority](performance.md#which-tie-affects-the-full-test-sets)
   on 20,000 images: 372 tied votes change even with identical neighbors.
4. [Which pipeline contracts survive?](contracts.md) Clone, names, sparse
   zeros, sample weights and next-update tests, plus failures from running
   scikit-learn's estimator checks.

## Change one assumption

5. [Pool the probability bins](calibration.md): two large errors can cancel.
6. [Move the cutoff](panel.md): a random fold can use future labels.
7. [Remove previously seen movies](ranking.md): full-catalogue ranking for
   the next like measures something different from rating error.
8. [Try to reconstruct the inputs](lineage.md): distinguish dropped fields,
   ambiguous categories and repeated selections. Resample only training rows.
9. [Shuffle a pair of correlated features](permutation.md): a duplicate
   can disguise dependence on a signal.
10. [Check the displayed number](anchors.md): compare all 288 chart settings
    independently and exercise the boundaries of three Lean statements.

## Exploratory results

11. [Masked NMF](pilots.md#11-which-zeros-belong-in-the-loss): treating
    unknown ratings as zero hurt, but a cheap bias fit still won.
12. [Rotation sensitivity](pilots.md#12-does-an-unusual-point-stay-unusual-after-a-rotation):
    a more stable projection did not always produce a better detector.
13. [Prediction intervals](pilots.md#13-who-gets-the-nominal-90): marginal
    coverage near 90% hid a subgroup near 50%.
14. [Resumable search](pilots.md#14-what-work-can-a-restarted-search-skip):
    a fresh process skipped 17 of 40 fits and reproduced every score.
