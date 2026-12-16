# Which part of the chart is checked?

The [Ridge notebook](../../notebooks/ridge-cv.ipynb) asks whether a sensor
reading can hide its own error. The [variance notebook](../../notebooks/variance-layout.ipynb)
asks whether layout alone can change a decision. On both readers, move the
slider with the arrow keys, then follow **Reproduce this result**. The link
points to the selected row of a static table. Download the notebook to
change the fixture. The slider plays saved Rust frames; a 3D browser
illustration is not an independent model run.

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
The [independent check](../../benchmarks/notebook_anchors.py) compares all
15 Ridge and 20 variance settings at display precision. It refits on five
rows and checks against RidgeCV's stored squared error within `1e-10`.
For the layout test the exact variance is ¼, but NumPy's reduction order
can change the mask. This is a version-specific numerical example.

To refresh intentionally, run `cargo xtask notebooks --write`, review and
commit the fixture and calculation first. Run the Python command with
`--record` and check the diff. Re-run both checks without write flags.
When reporting a clean-checkout attempt include the git revision, OS, Rust,
Python and browser versions, which command failed and the first differing
frame. A generated table alone is not evidence of an independent rerun.

## What do the proofs say about executable code?

[Rust boundary tests](../../tests/proof_contracts.rs) generate small integer
cases, then change scales. Run `cargo xtask proofs` with the repository's
Lean toolchain to check the mathematical proofs separately.

| Statement and executable path | Hypothesis | Boundary case |
|---|---|---|
| [coordinate_minimum](../../proofs/Coordinate.lean) → [Lasso coordinate update](../../src/linear_model/coordinate/solver.rs) | Nonnegative curvature `a`, residual `b−aw` in `[−t,t]`, and `(b−aw)w=t·abs(w)` | Drop the last equality: `a=b=t=w=1` passes the residual bound but loss at 1 exceeds loss at 0. Compare the fitted coefficient for exact integer data and powers-of-two scales. Rounding near `abs(b)=t` can change activity. |
| [cutoff_safe](../../proofs/Neighbors.lean) → [panel scan and top-k partition](../../src/neighbors/search.rs) | All `k` retained distances are at most the cutoff and have **smaller IDs** than the arriving row. Its distance is at least the cutoff. | With `k=1`, keeping `(distance=1,id=1)` and discarding `(1,0)` breaks tie order. Compare the scan, including its short final panel, with a full sort at scales `1e−200,1,1e200`. Squaring can underflow or overflow. |
| [centered_merge](../../proofs/Streaming.lean) → [RidgeStats::merge](../../src/linear_model.rs) | Polynomial identity over exact integers. Interpreting it as a mean requires positive total weight; the test uses two nonempty constant shards and penalty 1. | Without a positive total, two empty shards imply division by zero. Without representable inputs, `10¹⁶` and `10¹⁶+1` collapse in `f64`. For targets 0,1 the exact slope is ⅓; Rust sees a constant and returns 0. |

The tests cover specific floating-point paths. The theorems do not prove
the implementation's rounding, input checks or stopping decisions.
