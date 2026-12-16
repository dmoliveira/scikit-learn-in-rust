# Reading linear solver results

`Err` means the fit failed. Check the input dimensions, finite values,
weights and solver settings first. Ridge and logistic regression require
nonnegative sample weights with positive mass. Logistic regression retains
classes with zero weight. Balancing by class frequency requires positive
mass in every class.
SGD allows [opposite sample weights](sample-weights.md#do-opposite-sgd-steps-cancel)
in a batch, provided at least one weight is nonzero.
An error can also indicate numerical overflow or a failed factorization.

An iterative fit can return `Ok` with a useful last iterate before reaching
tolerance. Check `SolverStop` rather than comparing `n_iter` to `max_iter`:
the last step can satisfy the stopping test.

| Solver | Where to look | Meaning of `Converged` |
| --- | --- | --- |
| Sparse Ridge | `Ridge::solve_lsqr` returns `(model, reports)` in target order | The augmented residual or its normal-equation residual meets the relative tolerance. |
| Logistic regression | `model.stop_reason()`, `gradient_norm`, `loss`, `n_iter` | The infinity norm of the gradient (minimum-norm subgradient for L1) is at most `tol`. Loss and gradient are divided by total weight. |
| SGD | `fit.stop_reason()`, `n_iter()`, `samples_seen()` | The epoch objective met the no-improvement rule after any adaptive rate reductions. For multiclass fits every binary solver must stop. This is a patience test, not a gradient bound. |

`IterationLimit` means tolerance was still unmet. `Stalled` means the
solver could not advance, for example when L-BFGS backtracking found no
acceptable step. Check feature scales before increasing the budget.
SGD reports `FixedEpochs` for `tol: None` and `PartialFit` for a one-batch
update. Logistic cross-validation with `refit: false` reports `Evaluated`
on the averaged model; `converged` on that model still tests its gradient.

## Ridge residuals

Dense Ridge uses direct solves. For CSR, `solve_lsqr` takes the same data,
weights and intercept choice as `solve`, followed by `tol` and `max_iter`.
Each `LsqrDiagnostics` contains the iteration count, stopping reason and
recurrence estimates of `‖r‖₂` and `‖Aᵀr‖₂`, where `r = b − Aβ`. With
`s = max(weight)` (one without weights), center `X` and `y` by their
weighted means if fitting an intercept. Multiply each row by `√(weight/s)`,
then append `√(alpha/s) I` to the design and zeros to the target. These
are `A` and `b`. A correct penalized fit can have a large residual and a
small normal-equation residual. Recompute them directly when checking an
ill-conditioned system; recurrence estimates can drift.

## Can a probability of one still have a gradient?

Yes, if it rounded to one. Suppose the correct class leads two others
by 40 each. After subtracting the highest score, the exponential terms
are `1, exp(-40), exp(-40)`. Let `t` be the sum of the last two, about
`8.5e-18`. In double precision `1 + t` rounds to one.

| Quantity | Subtracting from the rounded prediction | Using the tail |
| --- | ---: | ---: |
| Loss | 0 | `log1p(t)` |
| Winning residual | 0 | `-t / (1 + t)` |
| Each other residual | `exp(-40)` | `exp(-40) / (1 + t)` |

The [shared kernel](../src/logit.rs) excludes **one position** from
the sum. A tied maximum contributes another unit. Given the shifted
terms, [Lean](../proofs/LogitTail.lean) shows that any tied maximum
works and that the exact residuals sum to zero. The
[solver test](../tests/solver_stress.rs) checks that Rust retains
the small loss and gradient after one step.

For a confidently *wrong* class the residual itself can round to one
in magnitude. [Boosting](sample-weights.md#why-do-two-labels-contribute-the-same-curvature)
also needs the small probability to compute the second derivative.

## Independent checks

[`tests/solver_stress.rs`](../tests/solver_stress.rs) uses a symmetric
duplicate-column Ridge solution at offset `10¹⁵ + 1`, diagonal normal
equations, a logistic optimum with probability `3/4`, softmax tails and
an SGD prediction error that halves per visit. The exact SGD update is
[`Coordinate.sgd_prediction_step`](../proofs/Coordinate.lean).

### Compare with scikit-learn 1.10.0

[`solver_reference.rs`](../benchmarks/tests/solver_reference.rs) calls the
upstream estimators through PyO3 and NumPy. Use the native runner to set
up the isolated benchmark environment and run the comparisons serially:

```sh
cargo xtask reference solver_reference
```

Run serially because the tests capture Python warning categories. Both
implementations reject NaN sample weights. Interpret the numerical checks
as follows:

- **Dense Ridge:** both fits see the same duplicate and constant columns
  at offset `10¹²`. At `10¹⁵ + 1`, the raw upstream SVD fit gave a slope
  of `0.9898477` instead of `1` in the pinned environment. The test removes
  that common offset from upstream training and prediction inputs. With a
  free intercept this preserves the exact slopes and predictions. Slope
  tolerance is `10⁻¹²`; predictions allow one unit in the last place at
  the scale of the Rust intercept.
- **Sparse Ridge:** compare one and two LSQR steps to upstream `n_iter_`
  and predictions. Recompute both residual norms from the upstream fit
  using the normalization above (`10⁻¹²` absolute tolerance). For targets
  `10⁻²⁰⁰` and `10²⁰⁰`, compare predictions divided by target scale against
  dense SVD so squaring a target cannot invalidate the reference.
- **Logistic regression:** compare converged binary probabilities to `10⁻⁸`.
  The [signed intercept example](sample-weights.md#can-a-positive-total-hide-an-unbounded-loss)
  keeps the total weight fixed and shows why one negative row can make
  the loss unbounded on both dense and CSR inputs.
  The one-step multinomial case checks `ConvergenceWarning` and `n_iter_`.
  At a logit gap of 40 the winning probability rounds to one, so use the
  two losing probabilities to recover loss and gradient (`10⁻¹²` relative
  tolerance). At a gap of 1,000 use the upstream score difference because
  taking the log of an underflowed probability loses the finite log score.
- **SGD:** compare weighted predictions and epochs with fixed row order.
  Two identical rows with weights `+1, −1` test the stopping clock and
  the exact contraction of the prediction error on dense and CSR inputs.
  With tolerance enabled, upstream warns whenever `n_iter_ == max_iter`,
  even if patience was satisfied on that epoch. Raising the budget from
  two to three confirms the same two-epoch fit without the warning. For
  binary log loss, use the reflected probability at −40 and the upstream
  margin at −710 to check tiny tails without subtraction or overflow.
