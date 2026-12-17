# Native multilayer perceptrons

`neural_network::{MLPClassifier, MLPRegressor}` accept finite, nonempty
dense or CSR inputs and, respectively, integer `Labels` or a single finite
`Vector` target. By default the Rust classifier uses softmax cross-entropy,
including for binary problems, with columns ordered by
the sorted class labels. The regressor uses half squared error. Feature scaling
is strongly recommended.

`MlpOptions::default()` uses one 100-unit ReLU hidden layer, L2 `alpha=0.0001`,
constant SGD `learning_rate=0.001`, `batch_size=200`, `max_iter=200`,
`tol=Some(0.0001)`, `n_iter_no_change=10`, `shuffle=true`, and `seed=0`.
Hidden activations can be `Identity`, `Logistic`, `Tanh`, or `Relu`; an empty
hidden-layer vector produces a linear output model. The final layer is linear
for regression and softmax for classification. Glorot uniform initialization
uses MT19937; logistic hidden activation uses the smaller logistic bound.
Biases are initialized uniformly as well and are not regularized.

Each epoch processes chunks of at most `batch_size` rows. For a batch of
`b` rows the gradient uses the average data loss and adds `alpha / b`
times the weights. The last chunk may be shorter.

`loss_curve()` records the row-weighted mean of the batch losses **before
each update**, as in scikit-learn 1.10.0. Earlier versions evaluated all
rows using the final weights of the epoch, which could change when training
stopped. Each batch includes `alpha * sum(weights²) / (2 * b)` at its own
starting weights. Only the reported cross-entropy clips probabilities to
`[f64::EPSILON, 1 − f64::EPSILON]`; the update uses the original softmax.

An epoch stalls when its loss exceeds the best loss minus `tol`; any other
epoch resets the count, so a tie with `tol=0` is not a stall. As in
scikit-learn, training stops once more than `n_iter_no_change` consecutive
epochs stall. Set `tol=None` for exactly `max_iter` epochs.

`fit` starts from scratch. With `shuffle=true`, the first epoch shuffles
`0..n` and each later epoch shuffles the previous order. The fit keeps
one index per row for continuation. Ordered training needs no index buffer.
Calling `warm_start` runs up to another `max_iter` epochs with the original
options, retaining parameters, random state, row order, best loss and stopping
counter. Changing the row count restarts the index list at `0..n`. With
stopping and validation disabled and the same inputs, a fit and a
continuation reproduce one uninterrupted run. Classifier continuation permits
subsets of the original classes but rejects new classes; feature width must
remain unchanged. Failed continuation does not modify the fit.

Run `cargo run --locked --example mlp_comparison` for a small regression and
classification example. Both Python builds use these Rust models, with
Adam and a single logistic output for two classes by default. The Python
labels can be strings. The current scope is SGD or Adam, a single class
label per row or one squared-error response. The optional FerroLearn
models are still available under `neural_network::backend`.

## Can a perfect prediction move after a restart?

There is one input, always zero. With no hidden layers, only the bias
affects the prediction. A unit SGD step takes the bias from `b` to the
target, 2. Save the fit. If the next two targets are also 2, will the
prediction stay put?

```python
import pickle
from sklearn_rust import MLPRegressor

x, y = [[0.], [0.]], [2., 2.]
model = MLPRegressor(hidden_layer_sizes=(), solver="sgd", alpha=0.,
                     learning_rate_init=1., momentum=.5, nesterovs_momentum=False,
                     max_iter=1, random_state=42, warm_start=True).fit(x, y)
saved = pickle.dumps(model)
stream, refit = pickle.loads(saved), pickle.loads(saved)
stream.partial_fit(x, y)
refit.fit(x, y)
print([round(float(m.predict(x)[0]), 6) for m in (model, stream, refit)])
# [2.0, 2.21934, 2.0]
```

The first MT19937 uniform draw initializes the unused weight. The
second sets `b ≈ 1.561320`. The new gradient is zero, but `partial_fit`
still moves by half the previous velocity: `0.5 × (2 − b)`. The warm
refit starts with zero velocity. Scikit-learn 1.10.0 gives the same three
predictions. [Switch between the recorded calls](https://dmoliveira.github.io/scikit-learn-in-rust/reliability/?model=neural_network.MLPRegressor&revision=5d5d67cedeb8ee33185d80ad6e010a8d5e8c7310&fixture=4e8eed9218a11e40fdc414be0978714c45e6651acd7ccfdaa1a266cf0e56bae1&step=partial_fit)
or [try a classifier where the label changes](reliability/README.md#can-the-same-loss-give-two-different-labels).

Both fitted MLPs support [same-version Python transfers](fitted-state.md#resume-a-fitted-python-model)
and native Rust `serde`. The v1 Python record keeps the layers, histories,
stopping counter, learning rate and optimizer clock. SGD with momentum
needs one extra number per parameter; Adam needs two. The native state
also saves the random stream and the last shuffle order. A validation
call draws a fresh split, so its training subset is discarded. Python
keeps the fitted class labels and any supplied `RandomState` in the outer
object. Editing `classes_` or `loss_curve_` cannot reassign the outputs or
change the number of iterations reported by the next call.

Each training call draws one seed after checking the feature and target
arrays, weights, layer sizes and solver options. A wrong feature count
therefore leaves the next draw available. A later error, such as a failed
validation split, can still consume that seed. An integer seed repeats;
`None` uses the caller's global NumPy stream, which is outside the record.

The [Rust checks](../tests/mlp_state.rs) compare a restart with six
uninterrupted epochs and reject malformed records. Training also rejects
a non-finite next learning rate or optimizer buffer. For example, an Adam
gradient of order `10²⁴⁰` has a finite value but an overflowing square.
The weight can still look finite because dividing by infinity gives zero.

```sh
cargo test --locked --features serde --test mlp_state --test mlp
cargo test --locked --features serde --lib -- patience::tests
python -m pytest -q tests/test_mlp_state.py
python benchmarks/check_mlp_state.py
```

### Which training histories can explain a saved state?

Suppose the first call trained on three rows in batches of one. The next
call trained on five rows in batches of two. `t_` is eight either way.
But the last epoch took **three** optimizer steps: two full batches and
one short batch. A warm refit ends at step three; `partial_fit` ends at
six. A saved count of two or seven cannot be right.

The [reader](../src/neural_network/optimizer.rs) can recover the most recent
training size from the saved shuffle, or from `t_` after just one epoch.
If the last epoch used `n` rows in `k` chunks, the step count lies between
`k` and `t_ − n + k`. [Lean](../proofs/EpochClock.lean) checks these
bounds even when earlier batches used different widths. They need not
identify the actual sequence of updates.

The stopping counter has a separate check. For example, losses `[4, 1]`
at tolerance 1 cannot explain a best of 1 and one stalled epoch. A fresh
monitor at 1 has no stalls. Starting at 4 makes 1 a clear improvement.
Checking the last loss against the *final* best misses this contradiction.

The [reader](../src/patience.rs) finds the lowest possible best just
before the claimed run of stalls, then replays those observations.
[Lean](../proofs/MonitorSuffix.lean) shows why a single replay suffices:
lowering that starting best makes each stall easier to satisfy. The check
allows a change of monitor and a counter reset before the run, because the
record omits their dates. It assumes the computed cutoff is monotone. For
validation, the observations are negated scores.

### What if the next validation split is harder?

If the second epoch scores worse than the first, can it still supply
the prediction? Start with four zero rows and change only the targets.

```python
import pickle
from sklearn_rust import MLPRegressor

x = [[0.]] * 4
model = MLPRegressor(hidden_layer_sizes=(), solver="sgd", alpha=0.,
                     learning_rate_init=.5, momentum=0., max_iter=2,
                     random_state=42, shuffle=False, warm_start=True,
                     early_stopping=True, validation_fraction=.5)
model.fit(x, [0.] * 4)
model = pickle.loads(pickle.dumps(model))
model.fit(x, [4., -1., 4., 1.])
print([round(float(s), 6) for s in model.validation_scores_])
print(round(float(model.predict(x)[0]), 6))
# [0.0, 0.0, -5.713678, -10.20908]
# 3.195165
```

**Yes.** Seed 42 holds out indices 1 and 3 both times. The first fit
scores zero twice and returns the first bias, 0.780660. In the next fit
each step moves halfway toward 4. On the held-out targets `[-1, 1]`,
R² is `−bias²`. The two biases are 2.390330 and 3.195165. Neither
score beats zero, so both implementations keep the **last** update.
Removing the pickle line gives the same answer.

On a warm `fit`, scikit-learn 1.10.0 [updates the previous best arrays
in place](https://github.com/scikit-learn/scikit-learn/blob/1.10.0/sklearn/neural_network/_stochastic_optimizers.py#L43)
until a [strict improvement saves a copy](https://github.com/scikit-learn/scikit-learn/blob/1.10.0/sklearn/neural_network/_multilayer_perceptron.py#L794-L819).
If any epoch beats the previous record, the first epoch with the highest
new score wins. A tie alone cannot replace a saved copy. `tol` controls
patience, not this choice. Rust `refit` uses the stored validation scores
to make the same choice, including after loading a v1 checkpoint.

[Lean](../proofs/ValidationRecord.lean) shows exactly when history changes
the selected epoch: **the old record is at least as high as the new best,
and the first new maximum comes before the last epoch**. Both comparisons
use the scores actually observed, so the result also applies to a run cut
short by patience. It assumes their order, including ties.

In [4,320 scalar refits](../benchmarks/check_mlp_state.py) the two rules
chose different epochs 2,858 times. The check derives every bias from
`target + (initial − target) × (1 − rate)ᵏ`, then scores those predictions
against a separate pair of targets. All returned predictions agreed within
`1e-13`, including after a training-only update and a pickle round trip.

Try changing the first targets to `[0., -1., 0., 1.]` and the second to
`[4., 1., 4., 3.]`. Now the first new score beats the old best and the
next one is worse. The prediction is **2.195165**. The [classification
and regression checks](../tests/test_neural_network.py) also exercise
the next refit and a rejected holdout.

[Inspect the original discrepancy at `5d5d67ce`](https://dmoliveira.github.io/scikit-learn-in-rust/reliability/?model=neural_network.MLPRegressor&revision=5d5d67cedeb8ee33185d80ad6e010a8d5e8c7310&fixture=62e008640f33c295850769d61501b8b325ca3bf04cedf943f1ee959fe7b49d09&step=fit).
That Rust build chose the better epoch of the new call alone (2.390330).
[Compare the same step after the fix](https://dmoliveira.github.io/scikit-learn-in-rust/reliability/?model=neural_network.MLPRegressor&revision=e2461938dde54b1fafeee365f8c878329c47eb9f&fixture=62e008640f33c295850769d61501b8b325ca3bf04cedf943f1ee959fe7b49d09&step=fit)
or run this at
[`e2461938`](https://github.com/dmoliveira/scikit-learn-in-rust/tree/e2461938dde54b1fafeee365f8c878329c47eb9f)
with the [benchmark versions](../benchmarks/requirements.txt):

```sh
python benchmarks/operations.py --fixture 62e008640f33c295850769d61501b8b325ca3bf04cedf943f1ee959fe7b49d09
```

## What does a new call remember?

For the Python defaults in Rust, pass these settings to
`fit_with_training(x, y, weights, training)`:

```rust
use sklearn_rust::neural_network::{MlpSolver, MlpTraining};

let training = MlpTraining {
    solver: MlpSolver::Adam { beta_1: 0.9, beta_2: 0.999, epsilon: 1e-8 },
    validation_fraction: None,
    binary_logit: true,
};
```

* `partial_fit` takes one epoch and keeps the optimizer. Declare all
  classes on the first call (`fit_with_classes` and `max_iter: 1` in
  Rust). With an integer seed each new call starts a fresh permutation.
* Python `fit` with `warm_start=True` calls Rust `refit`. It keeps the
  weights but initializes a fresh optimizer. Native `warm_start` instead
  continues the optimizer and the shuffle stream.
* With validation enabled, split **after** initializing the layers. A
  single logistic output stratifies the split. Initial training and native
  `warm_start` select the first best epoch on the current split. A Python
  warm `fit` [also checks the previous record](#what-if-the-next-validation-split-is-harder).
  The loss curve still describes the training rows. Python rejects
  validation stopping during `partial_fit`.

Why can these paths disagree even on the same two rows? Let the old
velocity be 0.4, momentum 0.5 and the rate times gradient 0.1. The new
velocity is `0.5 × 0.4 − 0.1 = 0.1`. Nesterov applies momentum once more:
the weight moves by `0.5 × 0.1 − 0.1 = −0.05`. Restarting at zero instead
moves it by **−0.15**. The difference is the old velocity times momentum
squared. [Lean checks this identity](../proofs/Streaming.lean).

The first layer reads only stored CSR entries for both the forward product
and its gradient. Python combines repeated coordinates before training and
prediction, so `2⁶⁰ + 1 − 2⁶⁰` at one site supplies a feature value of one.
With sample weights each batch divides its loss and
gradient by that batch’s weight sum, including the penalty. The epoch
still weights batch losses by **row count**. A rejected update leaves
the model and optimizer available for the next call.

## Which labels count for validation?

The [splitter](../src/holdout.rs) uses the labels present in this call.
A single logistic output uses a [stratified split](sample-weights.md#does-stratification-put-every-class-on-both-sides).
Regression and classifiers with several output columns, including a
two-column softmax, take the validation rows from the front of a shuffled
list. MLP requires at least two validation rows. Even with `shuffle=False`
for minibatches, the initial split still shuffles rows.

The [score](../src/neural_network/train.rs) uses the **fitted vocabulary**,
just like `predict`. Consider three rows labeled `13` and one logistic
output. Setting aside two rows gives one observed group, with one row
left for training. If the positive probability is 0.6:

| Declared labels | Predicted label | Validation accuracy |
|---|---:|---:|
| `[13]` | 13 | 1 |
| `[13, 29]` | 29 | 0 |

With two declared labels a tie at 0.5 predicts the first label. With only
one, every valid epoch gets full accuracy. Initial training restores the
first epoch. A warm Python refit following that perfect score keeps the
last update. Previously, a probability above 0.5 could count as an error
even when `predict` returned the only possible label.

[Lean](../proofs/Holdout.lean) checks the decoding rule in exact probability
units and the first-best result for positive validation mass. [Rust tests](../tests/mlp.rs)
compare the learned layer with a separate fit on just the training rows.
[Python checks](../tests/test_neural_network.py) compare validation histories,
restored probabilities and iteration counts with scikit-learn on dense and
CSR inputs, with and without sample weights.

## What does one flipped pixel tell us?

`BernoulliRBM` learns a hidden representation of binary inputs. A visible
pixel `x` contributes `x × w` to a hidden unit before its sigmoid.
Flip it to `1 − x` and the change is `(1 − 2x) × w`. A missing CSR
entry is zero, so its flip **adds** the weight. A lit pixel loses it.

`score_samples` chooses one pixel per row. Rust updates each hidden
logit with that one column and computes the change in free energy,
without copying the image or performing a second matrix multiplication.
The result is a scaled log conditional probability, not a normalized
probability of the whole image. Scoring with an integer seed is repeatable
and does not advance the Gibbs chain. `partial_fit` processes the supplied
rows in one step; the negative samples retain the original chain length.

[Compare the sampler on 32,771 images](../BENCHMARKS.md#can-a-binary-sampler-reuse-a-batch-without-changing-the-next-draw)
or run `cargo xtask reference rbm_reference` for the
[eleven comparisons](reliability/runs/neural-2026-12-16.txt), including
8,195 sparse images and 4,099 weighted neural training rows.

## Why does the loss curve say 4.83?

Try the [Rust notebook](../notebooks/batch-loss.ipynb),
[play the chart](https://dmoliveira.github.io/scikit-learn-in-rust/notebooks/batch-loss.html)
or [change the order in 3D](https://dmoliveira.github.io/scikit-learn-in-rust/#models/batch-loss).
Use three zero inputs, no hidden layers, no penalty, a unit step and two rows
per batch. Only the bias moves. Each step sets it to the batch mean.

| Second epoch | Targets | Prediction before update | Mean half squared error | Bias after update |
|---|---|---:|---:|---:|
| First batch | 1, 3 | 5 | 5 | 2 |
| Last batch | 5 | 2 | 4.5 | 5 |

The epoch loss is `(2 × 5 + 1 × 4.5) / 3 = 4.833…`. Averaging the batches
equally gives 4.75. Rescoring the same rows at the final bias gives 3.333….
To measure performance on unseen data, predict on a separate holdout.

This distinction affects stopping even with one batch. On four zero inputs
and targets `[1, 3, 1, 3]`, the first two losses are 2.86358 and 0.5
(two features, seed 7). With `tol=0.1` and patience 2, three more ties
stop training at epoch **5**, up from 4 when the initial loss was skipped.
With `tol=0`, the same fit reaches the cap of 12.

`cargo xtask reference rbm_reference` compares the complete curves, including
the first loss, with scikit-learn 1.10.0. The [nine checks](reliability/runs/mlp-2026-12-16.txt)
include a 4,099-row run ending in three rows, repeated shuffles, saturated
probabilities and the persistent Bernoulli RBM. The MLP tests allow `1e-10`
absolute error for floating-point reductions and require equal epoch counts.
[Lean](../proofs/Streaming.lean) checks row weighting, plateau counting,
permutation composition and one-hot subtraction in exact arithmetic.

## Can we avoid another copy of all the pixels?

For full images, follow the [download guide](../BENCHMARKS.md) and run:

```sh
cargo xtask benchmark mnist-mlp --repeats 3
cargo xtask benchmark fashion-mnist-mlp --repeats 3
```

Both engines used seed 42, 32 ReLU units, 128-row batches, constant
learning rate 0.05, L2 0.0001, zero momentum, three ordered epochs and
one thread. The fixed epoch cap can produce a convergence warning. Each
fit saw 60,000 rows of 784 normalized pixels. All 10,000 predicted labels
per dataset agreed with scikit-learn 1.10.0 on this run.

| Data | Accuracy | Macro F1 | Fit ms, Rust / scikit-learn | Prediction ms | Fit peak MiB | Extra fit MiB |
|---|---:|---:|---:|---:|---:|---:|
| [MNIST](reliability/runs/mnist-mlp-compact.json) | 0.922 | 0.92096 | 426.49 / 181.79 | 13.03 / 3.64 | 367.58 / 476.59 | 0.95 / 6.84 |
| [Fashion-MNIST](reliability/runs/fashion-mnist-mlp-compact.json) | 0.829 | 0.82768 | 433.23 / 179.68 | 12.91 / 3.57 | 367.59 / 477.22 | 0.97 / 6.83 |

These are single-machine medians of three timed calls after a separate memory
pass (Apple M5 Pro, Rust 1.100.1 release). The Rust workers used less peak
memory but took longer to fit and predict. The fit baseline already includes
the training data. The shared input preparation runs in another process.

The first Rust version cloned the full input and computed unused gradients
to record each epoch's loss. The pixel copy alone cost 359 MiB. Borrowing
ordered row slices and evaluating the final weights one batch at a time
reduced measured extra fit RSS from 409 MiB to about 6 MiB.

Earlier trials: MNIST [before](reliability/runs/mnist-mlp-before.json) /
[after](reliability/runs/mnist-mlp.json), Fashion-MNIST
[before](reliability/runs/fashion-mnist-mlp-before.json) /
[after](reliability/runs/fashion-mnist-mlp.json).

## What did each training change buy?

[Run the paired experiment](../BENCHMARKS.md#mnist-and-fashion-mnist-how-does-the-same-classifier-handle-different-images)
with `cargo xtask profile-mlp`. Each row below compares two frozen Rust
executables, alternating their order for four rounds. Each cell gives the
median of four worker results. Compare **within** a row: the two experiments
ran separately. All 32 workers produced identical parameters, probabilities
and labels for their respective datasets, checked by SHA-256.

| Change and raw trials | Fit ms | Faster pairs | Extra fit MiB | `predict_proba` ms |
|---|---:|---:|---:|---:|
| [Pre-update loss · MNIST](profiles/mlp-loss-mnist.json) | 620.21 → 428.39 | 4/4 | 5.97 → 5.85 | 12.86 → 12.96 |
| [Pre-update loss · Fashion](profiles/mlp-loss-fashion.json) | 697.41 → 484.40 | 4/4 | 6.27 → 6.34 | 13.90 → 13.62 |
| [Compact targets · MNIST](profiles/mlp-targets-mnist.json) | 469.62 → 473.72 | 2/4 | 6.25 → 1.08 | 13.41 → 13.84 |
| [Compact targets · Fashion](profiles/mlp-targets-fashion.json) | 429.11 → 421.27 | 4/4 | 5.79 → 0.88 | 12.88 → 12.85 |

1. **Reuse the forward pass** (`c555fea` → `39ca0b7`). Recording the loss
   during backpropagation removed a second pass over the images. The first
   MNIST loss changed from 0.37872 to 0.65596. The fixed epoch count and
   ordered batches isolate the accounting change from early stopping.
2. **Read the target directly** (`34cc9ee` → `1bb5d1b`). The classifier
   reads the true class probability and subtracts one in that column.
   This saves a `60,000 × 10` indicator matrix. It borrows zero-based class
   indices and uses one index per row to remap other labels. The regressor
   borrows the target vector. This revision also checks finite weights in
   packed blocks. All three losses stayed identical. Extra fit memory fell
   in all eight pairs, while median MNIST fit time rose 0.9%.

The compact-target workers started prediction at a lower RSS. The median
increase **during** prediction grew from 0.47 to 2.47 MiB on both datasets,
even as prediction peaks fell from 433.30 to 430.43 MiB on MNIST and
433.03 to 430.13 MiB on Fashion. Both measurements matter when budgeting
memory across several phases.

## Does adding a solver cost memory when it is off?

Repeat the same one-thread, three-epoch plain SGD fit on all 60,000
training images. Each row uses four alternating pairs of fresh workers,
each timing three fits after a separate memory pass. Adam moments and
momentum buffers are both disabled in this control.

| Change and raw trials | Fit ms | Faster pairs | Extra fit MiB | `predict_proba` ms |
|---|---:|---:|---:|---:|
| [Solver support · MNIST](profiles/mlp-solvers-mnist.json) | 440.96 → 436.93 | 1/4 | 1.08 → 1.73 | 13.17 → 13.06 |
| [Solver support · Fashion](profiles/mlp-solvers-fashion.json) | 508.34 → 560.64 | 3/4 | 1.34 → 2.02 | 14.40 → 15.15 |
| [Release sort buffer · MNIST](profiles/mlp-labels-mnist.json) | 690.66 → 675.79 | 2/4 | 1.91 → 1.39 | 19.80 → 19.23 |
| [Release sort buffer · Fashion](profiles/mlp-labels-fashion.json) | 427.01 → 424.52 | 2/4 | 1.58 → 0.92 | 13.00 → 12.83 |

Comparing `1bb5d1b` with `fc34f84`, the direction of the timing change
depends on whether you compare medians or count wins within pairs.
Peak fit memory rose in **all eight** pairs. The class list had only ten
distinct values, but its sorting buffer still had space for 60,000.
The [classifier](../src/neural_network.rs) now shrinks that buffer before
allocating the layers and transfers the sorted classes directly to the fit.

The follow-up (`fc34f84` → `1c5f477`) reduced extra fit RSS and peak
fit RSS in **all eight pairs**. Peak RSS fell from 368.48 to 367.94 MiB
for digits and from 368.16 to 367.47 MiB for clothing. Timing varied
substantially, and the last digit worker briefly overlapped the start
of the clothing run. Only half of the fits were faster, so this is
evidence of a memory saving, not a consistent speedup. All 32 workers
across both comparisons reproduced their dataset’s three losses,
parameters, 10,000 labels and 100,000 probabilities exactly.
