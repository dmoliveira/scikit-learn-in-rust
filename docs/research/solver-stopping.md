# Does tighter logistic stopping close the ranking gaps?

[Study #726](https://github.com/dmoliveira/scikit-learn-in-rust/issues/726)
· [Protocol](model-search.md#protocol) · [Binary recordings](quality-binary.jsonl)
· [CoverType recording](quality-cover.jsonl) · [Multiclass HAR](har-stopping.md)

**Keep the defaults.** Across eight binary splits the engines disagreed
on 11 of 430,636 decisions at the archived settings. With either tighter
tolerance all decisions agreed. The largest absolute ranking difference
fell from 0.002868 to 0.0000840 to 0.000000117. Both engines' Fraud
average precision fell as their rankings came into agreement. Matching
solutions and improving future predictions are different objectives.

## Same training problem

The [runner](../../benchmarks/benchatlas_quality.py) uses the v0.14.0
release build and scikit-learn 1.10.0. The inputs and labels, class
order, split, solver settings, default iteration counts and both
default probability hashes matched [v9](benchatlas-v9/screen.jsonl).
Fraud and IEEE-CIS keep boundary ties in the later partition. Olist
uses the original time gap and only orders delivered before the
training cutoff for fitting. All fitted transforms use training rows.
The other splits are stratified except for Adult's official split.

For each exported slope vector `w` and intercept `b`, the independent
calculation uses logits `z = Xw + b` and residuals `r = sigmoid(z) − y`.
Its objective is the mean binary log loss plus `wᵀw/(2n)` at `C=1`;
the gradient is `((Xᵀr + w)/n, mean(r))`. The intercept is unpenalized.
The runner checks this calculation by hand at zero and by central
differences away from zero. It compares the objective and largest
absolute gradient component to Rust or SciPy, reconstructs probabilities
from the coefficients (absolute tolerance `1e-11`) and checks predicted
classes against the first maximum in sorted label order.

An initial Fraud check matched both scores and step counts but missed
both output hashes. Its CSV loader yielded column-major features. The
v9 worker reconstructs **row-major float64** inputs, which can change
the rounding of dot products. Restoring that layout restored the hashes;
we used the same layout in every reported replay.

## Ranking and termination

Scores below read **Rust / scikit-learn**. Higher is better. AP is
average precision. Porto uses normalized Gini with original row order
breaking ties. The initial limit
was 500 steps; both tighter fits allowed 2,000. Each cell is a single
fit per engine at fixed settings. Timing fields are diagnostic only.

| Dataset · metric | `1e-4` | `1e-6` | `1e-8` | Steps at `1e-4` → `1e-8` |
|---|---:|---:|---:|---:|
| Bank · AP | .41090571 / .41091383 | .41088918 / .41089270 | .41089480 / .41089478 | 12 / 12 → 29 / 27 |
| Fraud · AP | .73754424 / .74041188 | .73735161 / .73738170 | .73698979 / .73698979 | 18 / 22 → 78 / 74 |
| Home Credit · AUC | .73788724 / .73789343 | .73788847 / .73788798 | .73788822 / .73788821 | 20 / 21 → 89 / 87 |
| IEEE-CIS · AUC | .76876674 / .77062002 | .77000166 / .76997965 | .77000177 / .77000165 | 108 / 100 → 569 / 499 |
| Adult · AUC | .90437442 / .90436729 | .90435231 / .90435056 | .90435298 / .90435303 | 30 / 33 → 197 / 166 |
| Santander · AUC | .85987298 / .85986188 | .85987208 / .85987221 | .85987224 / .85987223 | 8 / 8 → 12 / 12 |
| Porto Seguro · Gini | .25132168 / .25131901 | .25119754 / .25119563 | .25119682 / .25119686 | 14 / 14 → 36 / 35 |
| Olist · AP | .13181744 / .13160353 | .13190558 / .13182163 | .13182071 / .13182071 | 11 / 11 → 36 / 36 |

The largest absolute training-objective gap fell from `2.51e-5` to
`3.76e-9` to `1.35e-11`. Both engines met the requested gradient norm
at the first two settings. At `1e-8` Rust met it on all eight; SciPy
terminated on relative objective reduction for Bank, Home Credit,
IEEE-CIS, Adult and Olist, with norms from `1.52e-8` to `5.78e-8`.
The other three reached the gradient criterion. Equal tolerance
parameters do not guarantee equal termination criteria. All eight binary
fits used class order `[0, 1]`. The largest absolute intercept differences
were 0.133, 0.000343 and 0.0000181. For example, Fraud's intercepts went
from −8.402381 / −8.535453 to −8.547157 / −8.547151. An intercept alone
can change calibration and threshold decisions, but it cannot reverse
the ordering of distinct logits.

## Probability quality

Signed differences below are **Rust minus scikit-learn**. Negative
means lower loss in Rust. Brier is mean squared error of the positive
probability. These proper scores respond to discrimination as well as
calibration. Neither proves good calibration on a new population.

| Dataset | Δ log loss `1e-4` → `1e-8` | Δ Brier `1e-4` → `1e-8` | Largest probability gap `1e-4` → `1e-8` |
|---|---:|---:|---:|
| Bank | −4.79e-6 → −1.58e-9 | −1.05e-6 → −6.18e-10 | .000861 → 4.11e-7 |
| Fraud | 2.90e-5 → 5.99e-9 | 7.53e-6 → 1.07e-9 | .1300 → 1.19e-5 |
| Home Credit | 1.32e-6 → −8.79e-7 | 2.57e-8 → 3.91e-10 | .0135 → 3.28e-6 |
| IEEE-CIS | .000371 → 1.16e-7 | 4.20e-5 → 8.21e-9 | .0587 → 5.27e-5 |
| Adult | 2.73e-5 → 1.33e-7 | −9.38e-7 → 1.57e-10 | .00794 → 2.39e-6 |
| Santander | −7.24e-6 → 1.06e-9 | −1.08e-6 → 3.29e-10 | .00228 → 2.66e-7 |
| Porto Seguro | 5.43e-7 → 1.84e-10 | 1.78e-7 → 2.56e-11 | .00279 → 7.86e-7 |
| Olist | 3.66e-7 → 4.32e-9 | 6.78e-7 → 2.05e-9 | .00173 → 4.75e-7 |

The original decision disagreements were Fraud 1, IEEE-CIS 3, Adult 2
and Santander 5. On Fraud, the 99.9th percentile of positive probability
was .304035 / .315678 initially and .300066 / .300068 at `1e-8`.
Both engines had 241 repeated probabilities beyond the first occurrence
at all three settings. On Adult the analogous counts changed from
28 / 25 to 27 / 27. Scoring uses the same [metric implementation](../../benchmarks/atlas/case.py)
for both probability arrays, including tied ranks. The evidence is
consistent with differences in where the solvers stopped. It does not
identify one solver as more accurate on unseen data.

## Multiclass control: CoverType

We used the v9 stratified split (464,809 training rows, 116,203 held out,
54 features), with class order 1–7. The independent [multinomial
calculation](har-stopping.md) replaces the sigmoid with a softmax and
penalizes all seven slope vectors. We checked the fitted probabilities
against that softmax. Multiclass Brier here sums squared errors over
classes before averaging over rows. Both engines reproduced their v9
probability hashes at `1e-4`.

| Measure · Rust / scikit-learn | `1e-4` | `1e-6` and `1e-8` (identical within each engine) |
|---|---:|---:|
| Steps | 188 / 227 | 2,000 / 2,000 |
| Objective | .62836765 / .62829773 | .62821298 / .62821299 |
| Gradient infinity norm | 9.74e-5 / 7.20e-5 | 1.05e-5 / 1.89e-6 |
| Accuracy | .723579 / .723458 | .723518 / .723561 |
| Macro F1 | .530213 / .531089 | .531353 / .531416 |
| Log loss | .63127704 / .63117028 | .63109760 / .63109794 |
| Brier | .38238793 / .38238241 | .38233123 / .38233159 |
| Largest probability difference | .0738 | .00442 |
| Different labels | 171 | 7 |

Both engines met the gradient criterion at the original tolerance.
Both exhausted the step limit and warned at each tighter setting.
The largest difference between corresponding intercepts fell from
0.510 to 0.0486 (both vectors sum to zero within `2e-11`). The tiny
objective difference at the cap does not establish convergence. In
particular, lowering the requested tolerance again provided no more
steps. These seven residual disagreements and the small accuracy
reversal are reasons to report the stopping status alongside scores.

## Reproduce

Use the [release environment](iteration-budget.md#reproduce) with
`pandas==2.2.3`. Use fresh output paths; each recorder requires its
own file. The report checks the archived data without loading datasets.
It also prints the intermediate gradients and scores for every tolerance.

```sh
python -B benchmarks/benchatlas_quality.py "$ATLAS" --rust "$OLD" \
  --study binary --output target/quality-binary.jsonl
python -B benchmarks/benchatlas_quality.py "$ATLAS" --rust "$OLD" \
  --study cover --output target/quality-cover.jsonl
python -B benchmarks/benchatlas_quality_report.py docs/research
```
