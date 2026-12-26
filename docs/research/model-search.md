# How many model searches fit in a minute?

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
