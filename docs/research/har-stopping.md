# Does tighter stopping explain the HAR logistic gap?

[Issue #689](https://github.com/dmoliveira/scikit-learn-in-rust/issues/689)
· [Protocol](iteration-budget.md#protocol)
· [Raw measurements](har-stopping.jsonl)

Tighter stopping closed the observed HAR decision gap: the released
Rust and scikit-learn wheels disagreed on **12 of 2,947** labels at the
archived defaults, **one** at `1e-6` and **none** at `1e-8`. The gap at
the default is consistent with the solvers stopping at different
points on the same objective. At `1e-8` both hit the iteration limit,
and their probabilities still differed slightly.

## Results

Every pair is **Rust v0.14.0 / scikit-learn 1.10.0**. Scores and
diagnostics were identical across all six rounds within each engine and
setting. The archived default reproduced both output hashes and both
iteration counts.

| Tolerance | Steps | Training gradient ∞-norm | Held-out macro F1 ↑ | Held-out log loss ↓ | Different labels | Largest probability gap |
|---|---:|---:|---:|---:|---:|---:|
| `1e-4` | 123 / 111 | `8.43e-5` / `9.67e-5` | 0.954473 / 0.954675 | 0.139629 / 0.138981 | 12 | 0.384517 |
| `1e-6` | 1,138 / 891 | `8.35e-7` / `8.92e-7` | 0.954747 / 0.954367 | 0.134321 / 0.134247 | 1 | 0.009039 |
| `1e-8` | 2,000 / 2,000 | `2.97e-8` / `3.51e-8` | 0.954747 / 0.954747 | 0.134420 / 0.134417 | 0 | 0.000647 |

At `1e-6` both met the independent `1e-6` gradient target and both
reported convergence. At `1e-8` neither met the requested tolerance:
Rust emitted its iteration-limit warning and SciPy returned status 1
with `TOTAL NO. OF ITERATIONS REACHED LIMIT`. Between the default and
tightest settings, the absolute difference in the independent training
objective shrank from `4.60e-5` to `7.22e-11`. Tighter training
also lowered log loss relative to the defaults on this holdout, though
sitting recall fell in both libraries.

| Activity | Recall at `1e-4` | Recall at `1e-6` | Recall at `1e-8` (both) |
|---|---:|---:|---:|
| Walking | 0.99395 / 0.99395 | 0.99395 / 0.99395 | 0.99395 |
| Walking upstairs | 0.94480 / 0.94692 | 0.94692 / 0.94692 | 0.94692 |
| Walking downstairs | 0.94048 / 0.93810 | 0.94286 / 0.94048 | 0.94286 |
| Sitting | 0.87780 / 0.87576 | 0.87169 / 0.87169 | 0.87169 |
| Standing | 0.97556 / 0.97368 | 0.97368 / 0.97368 | 0.97368 |
| Lying down | 0.98696 / 0.99255 | 0.99255 / 0.99255 | 0.99255 |

| Tolerance | Median fit elapsed, s | Median fit CPU, s |
|---|---:|---:|
| `1e-4` | 1.43 / 0.74 | 1.19 / 0.55 |
| `1e-6` | 14.36 / 6.72 | 10.61 / 4.49 |
| `1e-8` | 20.92 / 18.19 | 17.36 / 10.35 |

The tightest fits used 10.4–20.4 CPU seconds for Rust and 5.1–12.5
for scikit-learn across rounds. That cost buys closer agreement on this
split; it does not establish a better default for other datasets.

## Method

The Human Activity Recognition case has 7,352 training and 2,947 test
rows, with 561 features and six activities. The
[BenchAtlas loader](../../benchmarks/atlas/prepared.py)
verifies the dataset, ID and participant-group hashes, rejects any
overlap between training and test participants, and fits the scaler on
training rows only. Both standardized splits, the label order and the
default prediction hashes are checked against the
[v9 recording](benchatlas-v9/screen.jsonl).

Both libraries use multinomial logistic regression with an intercept,
unit L2 regularization and no class or sample weights. For $n$ training
rows, the independent check evaluates

$$
  L(W,b)=\frac{1}{n}\left[
     \sum_i \bigl(\log\sum_k e^{z_{ik}}-z_{i,y_i}\bigr)
     + \frac{1}{2}\lVert W\rVert_F^2
  \right],
  \qquad z=XW^\top+b.
$$

It measures the largest absolute component of the gradient, including the
unpenalized intercept, using training rows only. Before evaluating HAR,
a three-class fixture checks the objective and both gradients against
hand-computed values and a central finite difference. The runner checks
each engine's reported objective and gradient, and reconstructs holdout
probabilities from the exported coefficients to within `3e-13` absolute.

The exact archived default uses tolerance `1e-4` and a 500-iteration
cap. The two controls tighten the tolerance to `1e-6` and `1e-8`, both
with a 2,000-iteration cap. An independent training gradient norm of
`1e-6` is the common convergence target for the comparison. The runner
also records the SciPy L-BFGS-B termination message from the public
scikit-learn fit, since its relative loss threshold can stop an optimizer
before it reaches the requested gradient tolerance. No holdout
observations select a tolerance or change an estimator default.

## Reproduce

Use the released Rust wheel and environment from the
[K-means study](iteration-budget.md#reproduce) with the same local
BenchAtlas checkout. Every setting uses six fresh-process fits per
engine in alternating order on one thread. Imports, input preparation,
objective checks and holdout evaluation are outside the two fit clocks.
Only hashes, aggregate scores and diagnostics are recorded.

```sh
python -B benchmarks/benchatlas_har_stopping.py "$ATLAS" --rust "$OLD" \
  --output target/har-stopping.jsonl
```
