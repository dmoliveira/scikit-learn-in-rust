# Exploratory studies: decision rules

These are small, single-threaded experiments under `benchmarks/studies`,
outside the estimator catalogue. Run from the repository root with the
[benchmark pins](../../benchmarks/requirements.txt), Python 3.12 and a
clean copy of the study files. Each JSON records its revision, hashes,
versions and individual runs. Use new output paths. All thresholds below
are decisions for **another experiment**, not statistical guarantees.

1. **Unobserved ratings.** Compare masked and zero-filled squared loss
   with the same initialization, number of updates and dense kernels.
   Check monotone descent, equivalence with a dense Gram update if all
   entries are observed and invariance to changes in hidden values.
   Twelve independent synthetic matrices, two missingness mechanisms;
   five initializations on one warm MovieLens slice. Continue model
   development only if the mask beats both filling and the two-bias
   control in at least four of five real fits. Retain a reproducible
   missingness counterexample separately.
2. **Rotations.** Compare axis and oblique splits on the same train and
   test rows, before and after rotation. Fixed tree counts, maximum depth,
   candidates and training subsamples. Require at least +.01 mean balanced
   accuracy or average precision on the corresponding real task, gains in
   both orientations, and at least half the axis prediction throughput.
   Otherwise keep only the demonstration of orientation sensitivity.
3. **Intervals.** Check the split-conformal bounds against MAPIE at
   `1e-10` absolute tolerance. Require mean marginal coverage within two
   percentage points of 90% across 40 exchangeable simulations before
   interpreting the drift contrast. Break out subgroup and period results
   even if the aggregate looks good.
4. **Interrupted search.** Repeat the same candidate and split sequence
   with a mid-fold-series checkpoint. Require bit-identical ordered scores
   and selection, rejection after changing one input and at least one
   third fewer fits after restart than rerunning from scratch. Account for
   checkpoint cost separately. Restoring model coefficients is out of scope.
