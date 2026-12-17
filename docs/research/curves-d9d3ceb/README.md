# Would you choose the same engine on both machines?

For **32 queries against 60,000 MNIST images**, no. On Linux the
scikit-learn default fit and predicted faster. On the virtual M1, Rust
predicted faster but needed **two batches** to recover the extra fit
time. Both returned the same labels. Rust used more resident memory on
both machines.

[Measured code](https://github.com/dmoliveira/scikit-learn-in-rust/tree/d9d3ceb0da4a40e8ff6100f3c62494c885987b05) ·
[Successful jobs](https://github.com/dmoliveira/scikit-learn-in-rust/actions/runs/49919930612) ·
[Second pair of hosts](../curves-e3e5f13/README.md#did-the-timing-reversals-repeat) ·
[Run the comparison](../performance.md#compare-two-new-machines) ·
[Original three-round M5 study](../performance.md)

## Find the reversal

Each cell gives the median **scikit-learn default time / native Rust time**
for prediction, with a 95% paired bootstrap interval. **Above one favors
Rust.** Read across to change machines or down to change batch size. The
machines used the same training, target and query bytes in the same order.

| Data | Train | Queries | [Linux · EPYC](x86_64/images.jsonl) | [macOS · M1](arm64/images.jsonl) |
|---|---:|---:|---:|---:|
| Digits | 1,437 | 1 | 3.430 [3.411, 3.511] | 1.670 [1.524, 1.804] |
| | 1,437 | 32 | 1.038 [1.028, 1.099] | 1.601 [1.512, 1.623] |
| | 1,437 | 360 | 0.701 [0.694, 0.706] | 1.504 [1.307, 1.779] |
| | 1,437 | 4,096 | 0.601 [0.593, 0.613] | 1.322 [1.169, 1.371] |
| MNIST | 1,437 | 1 | 0.609 [0.593, 0.634] | 0.715 [0.546, 0.745] |
| | 1,437 | 32 | 0.495 [0.475, 0.522] | 1.338 [1.327, 1.484] |
| | 1,437 | 360 | 0.468 [0.459, 0.477] | 1.706 [1.634, 1.806] |
| | 1,437 | 4,096 | 0.459 [0.454, 0.463] | 1.717 [1.693, 1.752] |
| | 60,000 | 32 | 0.470 [0.466, 0.481] | 1.395 [1.299, 1.430] |
| Fashion-MNIST | 1,437 | 1 | 0.601 [0.596, 0.619] | 0.574 [0.523, 0.713] |
| | 1,437 | 32 | 0.498 [0.483, 0.515] | 1.415 [1.367, 1.491] |
| | 1,437 | 360 | 0.462 [0.460, 0.467] | 1.713 [1.624, 1.779] |
| | 1,437 | 4,096 | 0.461 [0.456, 0.468] | 1.733 [1.678, 1.802] |
| | 60,000 | 32 | 0.469 [0.458, 0.476] | 1.436 [1.293, 1.502] |

On EPYC the digits crossover lies **between 32 and 360**. The cheaper
Rust fit saved 0.236 ms at 360, but the first prediction cost an extra
0.657 ms. On M1 no sampled digits batch crossed. On both 784-pixel
prefixes the M1 crossover was between 1 and 32; EPYC favored scikit-learn
throughout. The default selected brute force every time. An independent
explicit-brute run gave the same directions, including ratios of 0.466
and 1.372 for the full-size MNIST row. The 4,096 batches cycle through
360 images; they do not supply 4,096 independent test examples.

**Did the answers match?** A stable full sort reproduced all 15 native
graph and vote hashes per host, including the duplicate-point challenge:
13,540 queries and 67,700 distances. Scikit-learn reordered 184 query
results and chose different tied sets in 25 of them, counting repeats.
All votes agreed. Maximum distance error was below `1.7e-13`.

Two separate [Linux](x86_64/full-images.json) and [macOS](arm64/full-images.json)
checks reproduced the [full-sort fingerprints](../pixel-full-800e0d7.json)
on **all** 10,000 distinct test rows from each dataset. MNIST scored
9,688 correct and Fashion-MNIST 8,554. Reversing the class order to break
vote ties gave 9,691 and 8,516. The [one-step distance counterexample](../performance.md#does-it-matter-if-the-nearest-pixels-tie)
changed all 32 votes when the ranking used integer distances instead.

### What did the speed cost?

For MNIST at 60,000 × 784 and 32 queries, these are separate medians of
ten process measurements in MiB. Growth is relative to the start of
that phase. The baseline includes the inputs and any earlier live state.

| Host | Engine | Fit peak | Fit growth | Prediction peak | Prediction growth |
|---|---|---:|---:|---:|---:|
| EPYC | Rust | 722.88 | 360.04 | 768.02 | 45.02 |
| | Default | 496.15 | 4.21 | 496.04 | 1.88 |
| M1 | Rust | 723.06 | 359.95 | 769.48 | 45.38 |
| | Default | 479.80 | 3.24 | 481.97 | 0.17 |

The fitted Rust model owns its inputs. One extra byte per pixel alone
needs 44.86 MiB. Short peaks may escape sampling. The isolated distance
panel took 245 ms on [EPYC](x86_64/probes.txt) and 271 ms on
[M1](arm64/probes.txt), versus 1.03 and 1.13 ms for selection. Those
probes materialize distances separately; adding their times cannot
reconstruct a packed prediction.

## Would more predictions pay for the fit?

For logistic regression on 8,192 × 64, subtract scikit-learn fit time
from native fit time within each round. Then subtract native prediction
time from scikit-learn time. Take each median separately. When both are
positive, divide the fit cost by the saving and round **up**.

| Host | Design | Queries | Extra fit (ms) | Saved per batch (ms) | Batches to recover | Prediction ratio [95%] |
|---|---|---:|---:|---:|---:|---:|
| [EPYC](x86_64/linear.jsonl) | Regular | 32 | 1.576 | 0.05984 | 27 | 40.284 [40.114, 40.729] |
| | Regular | 4,096 | 1.602 | −0.07326 | Never | 0.674 [0.671, 0.677] |
| | Collinear | 32 | 1.559 | 0.05833 | 27 | 40.581 [40.362, 41.060] |
| | Collinear | 4,096 | 1.599 | −0.07433 | Never | 0.669 [0.637, 0.684] |
| [M1](arm64/linear.jsonl) | Regular | 32 | 3.819 | 0.05873 | 66 | 28.998 [26.981, 29.845] |
| | Regular | 4,096 | 4.897 | −0.07010 | Never | 0.754 [0.693, 0.921] |
| | Collinear | 32 | 2.550 | 0.08400 | 31 | 34.894 [29.365, 46.432] |
| | Collinear | 4,096 | 1.780 | −0.04581 | Never | 0.853 [0.622, 0.921] |

“Never” refers to this constant-cost projection. At the regular 32-query
threshold only **six out of ten** individual rounds on each host had
recovered the fit cost. Recompute the projection in each of the 3,125
ordered resamples of five reversed pairs: the middle 95% of counts span
26–28 on EPYC and 54–69 on M1. For 4,096 queries 3,125 and 3,093
resamples respectively never recover. A zero in the archive means no
initial deficit. As the digits example shows, a later loss is possible.

Reproduce the table from the repository root with the
[offline Rust command](../../../BENCHMARKS.md#how-many-prediction-batches-repay-a-slower-fit):

```sh
cargo xtask curve-summary docs/research/curves-d9d3ceb/arm64/linear.jsonl docs/research/curves-d9d3ceb/x86_64/linear.jsonl
```

Or check the first-batch calculation independently in Python:

```python
# From the repository root. Change the batch to 4096 and check the infinities.
from itertools import product
import json, math
from pathlib import Path
from statistics import median

for host in ("x86_64", "arm64"):
    path = Path("docs/research/curves-d9d3ceb") / host / "linear.jsonl"
    header, *rows = map(json.loads, path.read_text().splitlines())
    row, = [r for r in rows if r["name"] == "regular" and r["model"] == "logistic"
            and r["shape"] == [8192, 64, 32]]
    assert header["balanced"] and len(row["trials"]) == 10
    def recovery(blocks):
        rounds = [row["trials"][2 * b + j] for b in blocks for j in (0, 1)]
        def gap(phase):
            return median(t["native"][phase]["median_ms"] - t["sklearn"][phase]["median_ms"]
                          for t in rounds)
        cost, saving = gap("fit"), -gap("predict")
        return 0 if cost <= 0 else math.ceil(cost / saving) if saving > 0 else math.inf
    counts = sorted(recovery(ids) for ids in product(range(5), repeat=5))
    print(host, recovery(range(5)), counts[78], counts[-79], counts.count(math.inf))
```

For regular 32-query predictions, median times in microseconds for native
Rust / its Python binding / scikit-learn were **1.50 / 2.59 / 61.33** on
EPYC and **2.10 / 3.33 / 60.79** on M1. Changing the API changes the
cost even with the same algorithm. All three took ten solver steps on
that fixture. Across all 16 linear cases, maximum scaled gradient was
`8.30e-9` or less, maximum reconstruction error below `3.56e-15` and
maximum prediction disagreement below `1.33e-7`. In all eight Ridge
cases per host native fit and prediction medians of paired differences
favored Rust. The 12-column logistic cases also had no initial deficit.

## What was held fixed?

Both runs used rustc 1.100.1, release defaults, Python 3.12, NumPy 2.3.5,
SciPy 1.18.1, scikit-learn 1.10.0, seed 42 and one thread per engine.
The [Linux runtime](x86_64/libraries.json) used OpenBLAS on an AMD EPYC
9V45 with four visible CPUs. The [macOS runtime](arm64/libraries.json)
used Accelerate on a virtual M1 with three. Linux reported an NVMe
temperature, not CPU temperature. macOS reported no thermal warning.
The one-minute load at the start of the linear run was 4.54 and 24.64,
respectively. The comparison changes both hardware and software.

Both [Linux](x86_64/linear-inputs.json) and [macOS](arm64/linear-inputs.json)
matched all 16 linear buffers after **one** adjacent-float correction at
Gaussian draw 113,982 on Linux. All 15 [Linux](x86_64/images-inputs.json)
and [macOS](arm64/images-inputs.json) image buffers matched too. The
[incomplete earlier attempt](../performance.md#compare-two-new-machines)
contributes no timings. This study uses only the two complete artifacts
from run `49919930612`, identified by their original ZIP SHA-256:

| Architecture | Artifact ID | SHA-256 |
|---|---:|---|
| x86_64 | 17056061789 | `7c7d0457c43ec73e2a7138d9c93010f4824b57321708d6e26152acca83018de3` |
| arm64 | 17058331729 | `8ea0f4e33a09eb8d10bf07521bc9c46fc73a5f1ec88c69890f055e291aa72827` |

Across both jobs, **1,860 processes** each made seven timed calls per
phase after warm-up: 26,040 calls. Each round used a fresh process per
engine. The next round reversed the order. Prediction intervals take the
2.5th and 97.5th percentiles of the ten-ratio median over all `5⁵`
resamples of whole pairs. They describe timing variation on these runners,
not uncertainty on new datasets. The M5 study used different code and
three rounds; its timings are separate.

**Exception: the untimed forest control.** The generated training and
test bytes differed. The two reports do share the same 16 bootstrap
draw arrays (`fc347ecc…`). Compare prediction RMSE **within each split**:

| Split | Median cross-engine gap, 8 seeds | Median within Rust / scikit-learn, 28 pairs each | Shared-draw gap |
|---|---:|---:|---:|
| [Linux `03a6691f…`](x86_64/forest.json) | 6.792 | 6.676 / 6.768 | 2.366 |
| [macOS `4605477e…`](arm64/forest.json) | 6.775 | 6.674 / 6.791 | 2.331 |

On Linux, seed-42 Rust target RMSE went from 26.479 to 26.790 with
the shared draws; on macOS it went from 26.484 to 26.812. Closer
predictions did not mean better forecasts. These draws come from a
separate generator, unlike [reusing scikit-learn's own samples](../../forest-draws.md).
See [how to exchange the exact input buffers](../performance.md#did-the-two-machines-grow-trees-on-the-same-houses)
and [why 22 answers still changed](../curves-e3e5f13/README.md#follow-query-1).
