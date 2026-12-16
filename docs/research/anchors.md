# Which part of the chart is checked?

All [15 notebooks](../../notebooks/README.md) have checked tables for
**288 settings**. The [Ridge notebook](../../notebooks/ridge-cv.ipynb) asks whether a sensor
reading can hide its own error. The [variance notebook](../../notebooks/variance-layout.ipynb)
asks whether layout alone can change a decision. In any reader, move the
slider with the arrow keys, then follow **Reproduce this result**. The link
points to the selected row of a static table. Download the notebook to
change the fixture. The slider plays saved Rust frames; a 3D browser
illustration is not an independent model run.

| Change just one assumption | What to check in the table |
|---|---|
| KDE, K-means, repeated sensor | The grid loses its second peak at bandwidth 1.90. With three centers, starting in the same neighborhood costs 0.601 instead of 0.171 km². Seven readings halve the one-reading signal standard deviation. |
| Target encoding, RidgeCV, RFECV, SelectFdr | Omit the café's sole review: its prediction becomes 2.99 instead of 5.00 without smoothing. Omit the sensor's own reading: its prediction stays at 4.89. Removing two sensors skips the best width. At 5% FDR, rank two rescues rank one. |
| Blank note, variance layout, sigmoid step, batch loss | Compare a centered projection to the zero vector, a rounded variance to ¼, a stationary point to the feasible endpoints, and the recorded loss to rescoring after the last update. |
| Fourth row, signed votes, rain rule, calibration gap | Move a zero-weight row past the cut, include a zero vote total, change the cutoff without replay, and separate two probabilities into different bins. |

## Reproduce from the repository root

```sh
cargo xtask notebooks
python -m pip install -r benchmarks/requirements.txt
python benchmarks/notebook_anchors.py
cargo test --locked -p xtask -- notebook_readers --ignored
cargo test --locked -p xtask -- published_notebook_controls --ignored --nocapture
cargo test --locked --test proof_contracts
```

Use CPython 3.12 and Chrome. The Rust runner executes the cells, checks
the saved output and matches each summary to the [reference archive](notebook-anchors.json).
The [independent check](../../benchmarks/notebook_anchors.py) reproduces
every frame's text at display precision, using the pinned Python estimators,
an explicit constrained quadratic for the sigmoid step, and an independent
two-epoch calculation with NumPy's MT19937 for batch loss. It checks the
GP mean and variance against the closed form, refits Ridge on five rows
and checks against RidgeCV's stored squared error within `1e-10`.
The numbers cover captions, not every pixel or intermediate model state.
For the layout test the exact variance is ¼, but NumPy's reduction order
can change the mask. This is a version-specific numerical example.

To refresh intentionally, run `cargo xtask notebooks --write`, review and
commit the fixture and calculation first. Run the Python command with
`--record` and check the diff. Re-run both checks without write flags.
When reporting a clean-checkout attempt include the git revision, OS, Rust,
Python and browser versions, which command failed and the first differing
frame. A generated table alone is not evidence of an independent rerun.

### Clean-checkout check · 16 December 2026

At `09ec3383af1730e3391c5370f237750c1a85d2d0`, a depth-one clone with
an empty `target` and a fresh Python environment reproduced all **288**
captions, all **15** local readers and all three Rust proof-boundary tests.
The clone stayed clean. This was an automated run on macOS arm64, Rust
1.100.1, CPython 3.12.16 and Chrome 159.0.8154.59, using cached dependency
downloads. It did not rely on an existing Jupyter kernel or compiled model.

The separate public Pages check passed the keyboard, reduced-motion,
mobile and download checks on the **14** previously published notebooks.
At that time **0/14** had the new links. The calibration lesson and the
result links require a new deployment. After deployment, `cargo xtask live`
requires all 15 readers to have matching controls and links.

## What do the proofs say about executable code?

[Rust boundary tests](../../tests/proof_contracts.rs) generate small integer
cases, then change scales. Run `cargo xtask proofs` with the repository's
Lean toolchain to check the mathematical proofs separately. The six
libraries built with Lean 4.36.0 (`611c117`) on Apple Silicon, including
the three statements below.

| Statement and executable path | Hypothesis | Boundary case |
|---|---|---|
| [coordinate_minimum](../../proofs/Coordinate.lean) → [Lasso coordinate update](../../src/linear_model/coordinate/solver.rs) | Nonnegative curvature `a`, residual `b−aw` in `[−t,t]`, and `(b−aw)w=t·abs(w)` | Drop the last equality: `a=b=t=w=1` passes the residual bound but loss at 1 exceeds loss at 0. Compare the fitted coefficient for exact integer data and powers-of-two scales. Rounding near `abs(b)=t` can change activity. |
| [cutoff_safe](../../proofs/Neighbors.lean) → [panel scan and top-k partition](../../src/neighbors/search.rs) | All `k` retained distances are at most the cutoff and have **smaller IDs** than the arriving row. Its distance is at least the cutoff. | With `k=1`, keeping `(distance=1,id=1)` and discarding `(1,0)` breaks tie order. Compare the scan, including its short final panel, with a full sort at scales `1e−200,1,1e200`. Squaring can underflow or overflow. |
| [centered_merge](../../proofs/Streaming.lean) → [RidgeStats::merge](../../src/linear_model.rs) | Polynomial identity over exact integers. Interpreting it as a mean requires positive total weight; the test uses two nonempty constant shards and penalty 1. | Without a positive total, two empty shards imply division by zero. Without representable inputs, `10¹⁶` and `10¹⁶+1` collapse in `f64`. For targets 0,1 the exact slope is ⅓; Rust sees a constant and returns 0. |

The tests cover specific floating-point paths. The theorems do not prove
the implementation's rounding, input checks or stopping decisions.
