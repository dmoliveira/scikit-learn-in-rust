# How much should each probability model count?

`ensemble::SoftVotingWeights` fits a binary probability blend. Give each
training row one out-of-fold probability of label `1` from each member,
then give the row's true label, `0` or `1`. Both labels must be present.

The objective is the **mean** Brier loss plus a pull toward equal weights:

```text
mean((P w − y)²) + λ sum((w − 1/m)²),  sum(w) = 1,  w ≥ 0.
```

`m` is the number of columns and `λ` is finite and positive. Repeating
every training row equally leaves the objective unchanged. Each column
receives its own weight and penalty, so repeating a forecast column can
change the blend. If each source should count once in the penalty, give
it one column. Positive regularization makes the optimum unique even
when several members predict identical probabilities.

Consider these two rows:

| Label | Member 1 | Member 2 |
|---:|---:|---:|
| 0 | 0.25 | 0.75 |
| 1 | 0.75 | 0.25 |

Write `w = [t, 1 − t]`. The objective becomes
`(0.75 − 0.5 t)² + 2 λ (t − 0.5)²`. The constrained optimum is
`min(1, (0.75 + 2 λ) / (0.5 + 4 λ))`. At `λ = 0.375` the weights are
`[0.75, 0.25]` and the objective is `0.1875`. At `λ = 0.125` the second
member reaches zero weight; its gradient is still equal to the first's.

```rust
use sklearn_rust::{array, ensemble::SoftVotingWeights};

fn main() -> sklearn_rust::Result<()> {
    let p = array![[0.25, 0.75], [0.75, 0.25]];
    let y = array![0, 1];
    let blend = SoftVotingWeights::fit(&p, &y, 0.375)?;
    assert!((blend.weights()[0] - 0.75).abs() < 1e-14);
    assert!((blend.objective() - 0.1875).abs() < 1e-14);
    let q = array![[0., 1.], [1., 0.]];
    let forecast = blend.predict_proba(&q)?;
    assert!((forecast[0] - 0.25).abs() < 1e-14);
    assert!((forecast[1] - 0.75).abs() < 1e-14);
    Ok(())
}
```

For example, take labels `[0, 0, 1, 1]`, training forecasts
`T = [0.1, 0.5, 0.9, 0.5]` and `W = [0.5, 0.1, 0.5, 0.9]`,
and `λ = 0.16`. For the same new row with `T = 0.8` and `W = 0.1`,
the number of columns changes the learned probability:

| Columns | Weights | Training Brier loss | New probability |
|---|---|---:|---:|
| `T, W` | `[0.50, 0.50]` | 0.0900 | 0.45 |
| `T, W, T` | `[0.30, 0.40, 0.30]` | 0.0916 | 0.52 |
| `T, W, W` | `[0.40, 0.30, 0.30]` | 0.0916 | 0.38 |

The solver moves between faces of the simplex. On a face it eliminates
one weight using the sum constraint and solves an augmented least-squares
problem. For `n` rows and `m` members a face solve uses at most
`O((n + m) m)` temporary storage. There is no subset enumeration in the
estimator. The returned `kkt_residual()` measures the largest active
gradient minus the smallest gradient over all members. It uses the
gradient of **half** the objective and divides by `max(1, λ)`. Fitting
returns an error if it cannot certify a residual at most `1e-12`.

Use the same member order for new rows. The fitted weights can also be
supplied to `VotingClassifier::soft(...).with_weights(...)`.
Out-of-fold predictions are **training data for the blend**. Use a
separate holdout or a nested evaluation to measure the blend's quality.
If multiple rows belong to one group, keep whole groups together when
creating out-of-fold predictions. The estimator cannot verify how the
probabilities were generated.
