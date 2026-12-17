# Can a change in storage order change a model?

Try [35,000 rows](https://dmoliveira.github.io/scikit-learn-in-rust/notebooks/variance-layout.html#result-variance-layout-6)
and [40,000 rows](https://dmoliveira.github.io/scikit-learn-in-rust/notebooks/variance-layout.html#result-variance-layout-7).
In each case half the readings equal `10¹²` and half equal `10¹² + 1`.
Should a selector keeping variances strictly above 0.4 keep this sensor?

| Rows | Row-major estimate | Column-major estimate | Subtract a trillion first, either layout |
|---:|---:|---:|---:|
| 35,000 | .387892 · drop | .250000 · drop | .250000 · drop |
| 40,000 | .400118 · keep | .250000 · drop | .250000 · drop |
| 100,000 | .456874 · keep | .250000 · drop | .250000 · drop |

The exact deviations are ±½, so the population variance is ¼. Both
input values are representable. Summing many of them to compute the
mean can lose low bits. Change the reduction order and the estimated
mean changes. Run the [offset control](../../benchmarks/notebook_anchors.py):
all 20 sizes then give ¼ with either layout. This is a numerical example
for these implementations and versions, not a general recommendation
about which memory layout to use.

## Can a reading hide its own error?

Now change the **data**, keeping the fit procedure fixed. In [RidgeCV](https://dmoliveira.github.io/scikit-learn-in-rust/notebooks/ridge-cv.html#result-ridge-cv-14),
take `x = 0,…,5`, `y = x + 1`, an unpenalized intercept and penalty 1.
Replace `y[4]` by `5 + δ`. Which prediction should stay put?

| Fifth reading | Fit all six rows | Leave that row out |
|---:|---:|---:|
| 5 | 4.92 | 4.89 |
| 12 | 6.94 | 4.89 |

With six rows, the prediction at `x = 4` is `182/37 + (32/111)δ`.
The multiplier is the leverage `1/6 + (4 − 5/2)²/(35/2 + 1)`. Leave the
row out and the slope is `74/79` with means `11/5` and `16/5`, giving
`386/79` at 4. The gap is real even in exact arithmetic: judging this
reading by a fit that included it makes the error look smaller.

## Which part of each chart is checked?

All [15 notebooks](../../notebooks/README.md) have tables for **288
settings**. Move the slider with the arrow keys, press Tab and follow
**Reproduce this result**. The link selects a row in the static table.
Open that link in a new tab to load the chart at the same setting. Each
reader gives the fixture hash, model, calculation revision, inputs and
expected outputs. Download the notebook to change the data. The slider
plays saved Rust frames; the 3D lab illustrates the ideas in the browser.

| Change just one assumption | What to check in the table |
|---|---|
| KDE, K-means, repeated sensor | The grid loses its second peak at bandwidth 1.90. With three centers, starting in the same neighborhood costs 0.601 instead of 0.171 km². Seven readings halve the one-reading signal standard deviation. |
| Target encoding, RidgeCV, RFECV, SelectFdr | Omit the café's sole review: its prediction becomes 2.99 instead of 5.00 without smoothing. Omit the sensor's own reading: its prediction stays at 4.89. Removing two sensors skips the best width. At 5% FDR, rank two rescues rank one. |
| Blank note, variance layout, sigmoid step, batch loss | Compare a centered projection to the zero vector, a rounded variance to ¼, a stationary point to the feasible endpoints, and the recorded loss to rescoring after the last update. |
| Fourth row, signed votes, rain rule, calibration gap | Move a zero-weight row past the cut, include a zero vote total, change the cutoff without replay, and separate two probabilities into different bins. |

## Reproduce from the repository root

```sh
cargo xtask notebooks
cargo xtask notebook-check variance-layout
cargo xtask notebook-check ridge-cv
cargo xtask notebook-check
cargo test --locked -p xtask -- notebook_readers --ignored
cargo test --locked --test proof_contracts
```

Use `uv` for the pinned CPython 3.12 reference and Chrome for the
reader test. `notebook-check` prints the calculations for a named chart
or a count for each chart when run without a name. The Rust runner
executes the cells, checks their saved output and matches each summary,
SVG title and table value to
the [reference archive](notebook-anchors.json). The archive records the
calculation at [`01f75936`](https://github.com/dmoliveira/scikit-learn-in-rust/tree/01f75936df115161a29f478ae7c5911601d65dca);
use the checkout containing the table to check it. Its hash checks cover
the `.ipynb` files and the calculation script.
The [independent check](../../benchmarks/notebook_anchors.py) reproduces
every frame's text at display precision, using the pinned Python estimators,
an explicit constrained quadratic for the sigmoid step, and an independent
two-epoch calculation with NumPy's MT19937 for batch loss. It checks the
GP mean and variance against the closed form, checks both Ridge predictions
against rational arithmetic within `1e−13` and compares a five-row refit
with RidgeCV's stored squared error within `1e−10`. The numbers cover
the displayed summaries, not every pixel or intermediate model state.

To refresh intentionally, run `cargo xtask notebooks --write`, review and
commit the fixture and calculation first. Run
`cargo xtask notebook-check --record` and check the diff. Re-run both
checks without write flags.
When reporting a clean-checkout attempt include the git revision, OS, Rust,
Python and browser versions, which command failed and the first differing
frame. A generated table alone is not evidence of an independent rerun.

### Clean-checkout check · 17 December 2026

At `9d8f9cf4653967a3ab373ff2f61b4781b64ccb0c`, a depth-one GitHub clone with
an empty `target` and a fresh Python environment reproduced all **288**
captions, all **15** local readers and all three Rust proof-boundary tests.
The clone stayed clean. This was an automated run on macOS arm64, Rust
1.100.1, CPython 3.12.16 and Chrome 159.0.8154.59, using cached dependency
downloads. It did not rely on an existing Jupyter kernel or compiled model.

The local Chrome test compares downloads byte for byte and exercises
keyboard navigation, the calibration reveal, reduced motion and 320 px
layouts. `cargo xtask site` followed by `cargo xtask lessons` checks the
gallery links across all frames, including after resizing the same page.
For the deployed readers run
`cargo test --locked -p xtask -- published_notebook_controls --ignored`.
`cargo xtask live` also compares the published archive to the checkout.

## What do the proofs say about executable code?

[Rust boundary tests](../../tests/proof_contracts.rs) generate small integer
cases, then change scales. Run `cargo xtask proofs` with the repository's
Lean toolchain to check the mathematical proofs separately.

| Statement and executable path | Hypothesis | Boundary case |
|---|---|---|
| [coordinate_minimum](../../proofs/Coordinate.lean) → [Lasso coordinate update](../../src/linear_model/coordinate/solver.rs) | Nonnegative curvature `a`, residual `b−aw` in `[−t,t]`, and `(b−aw)w=t·abs(w)` | Drop the last equality: `a=b=t=w=1` passes the residual bound but loss at 1 exceeds loss at 0. Check 2,375 integer comparisons and three floating-point scales. At `t=1`, `1+2⁻⁵³` rounds to 1 and gives zero; `1+2⁻⁵²` activates the coefficient. |
| [cutoff_safe](../../proofs/Neighbors.lean) → [panel scan and top-k partition](../../src/neighbors/search.rs) | All `k` retained distances are at most the cutoff and have **smaller IDs** than the arriving row. Its distance is at least the cutoff. | With `k=1`, keeping `(distance=1,id=1)` and discarding `(1,0)` breaks tie order. Compare the scan, including its short final panel, with a full sort at scales `1e−200,1,1e200`. Squaring can underflow or overflow. |
| [centered_merge](../../proofs/Streaming.lean) → [RidgeStats::merge](../../src/linear_model.rs) | Polynomial identity over exact integers. Interpreting it as a mean requires positive total weight; the test uses two nonempty constant shards and penalty 1. | Without a positive total, two empty shards imply division by zero. Without representable inputs, `10¹⁶` and `10¹⁶+1` collapse in `f64`. For targets 0,1 the exact slope is ⅓; Rust sees a constant and returns 0. |

The tests cover specific floating-point paths. The theorems do not prove
the implementation's rounding, input checks or stopping decisions.
