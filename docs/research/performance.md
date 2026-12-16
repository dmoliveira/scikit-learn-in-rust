# Where does prediction overtake fit?

[Raw image calls](images-curve-aa2865e.jsonl) · [Kernel probes](profile-neighbors-aa2865e.txt) ·
[Linear calls](linear-curve-aa2865e.jsonl) · [Forest controls](forest-gap-aa2865e.json)

Reproduction at `aa2865e902922ef3594bfa13e823998745826284`, 16 Dec 2026.
These measurements come from **one shared Apple M5 Pro** running macOS
26.4.1, rustc 1.100.1 release, CPython 3.12.16, NumPy 2.3.5 (Accelerate)
and scikit-learn 1.10.0. No thermal warning was recorded at launch; load
was high and variable. Use the paired comparisons within a row. Neither
absolute times nor differences between datasets isolate a CPU effect.
Native Linux x86-64 results are still needed.

## Exact k-NN: ask one question or a whole class?

At **one** digits query native Rust was quicker; by **32** queries it was
slower. The sweep brackets the change, without estimating an exact crossing.
Neither 784-pixel dataset crossed over. `k=5`, uniform Euclidean voting.
Rust selects its exact scan above 12 columns. Scikit-learn selected `brute`
by default in **every** case. We ran the explicit brute setting separately;
differences between those two columns illustrate timing noise.

| Data | Train | Queries | Rust ms | Brute ms | Default ms | Default/Rust [95%] |
|---|---:|---:|---:|---:|---:|---:|
| Digits | 1437 | 1 | 0.114 | 0.281 | 0.208 | 1.828 [1.770, 2.432] |
| | 1437 | 32 | 1.134 | 0.473 | 0.444 | 0.439 [0.248, 0.543] |
| | 1437 | 360 | 10.862 | 2.651 | 2.648 | 0.270 [0.190, 0.293] |
| | 1437 | 4096 | 98.661 | 25.861 | 24.075 | 0.252 [0.236, 0.297] |
| MNIST | 1437 | 1 | 1.264 | 0.678 | 0.681 | 0.579 [0.511, 0.588] |
| | 1437 | 32 | 9.911 | 1.990 | 1.836 | 0.185 [0.120, 0.194] |
| | 1437 | 360 | 94.316 | 12.492 | 12.500 | 0.123 [0.117, 0.165] |
| | 1437 | 4096 | 902.501 | 131.815 | 49.236 | 0.055 [0.050, 0.095] |
| | 60000 | 32 | 240.263 | 35.345 | 34.725 | 0.143 [0.123, 0.145] |
| Fashion-MNIST | 1437 | 1 | 0.958 | 0.348 | 0.377 | 0.375 [0.362, 0.392] |
| | 1437 | 32 | 5.240 | 0.825 | 0.791 | 0.141 [0.136, 0.151] |
| | 1437 | 360 | 64.234 | 4.638 | 4.871 | 0.074 [0.068, 0.084] |
| | 1437 | 4096 | 748.545 | 38.968 | 44.119 | 0.058 [0.057, 0.067] |
| | 60000 | 32 | 178.912 | 28.798 | 23.367 | 0.122 [0.121, 0.158] |

Digits uses the published seed-42 split. The others use training prefixes
and the first 360 official test images scaled by 255. Batches cycle through
these held-out rows; 4,096 measures throughput, not extra independent tests.
All labels agreed. Accuracy on the 360-row batches was 97.5%, 85.0% and
78.3%. A full stable sort of SciPy distances checked ordered IDs for Rust.
For each engine we also checked uniqueness, distance order, the distance
of each returned ID and the vote. Scikit-learn reordered 15 digits rows
including two different tied sets. On two zero-distance duplicates plus
four unit-distance points it returned the same set in a different order.
The largest absolute distance error was below `1.7e-13`.

**Where to look next:** on 32 digits queries the isolated eight-lane
distance loop took 0.621 ms (scalar 1.342), selection 0.072, packing
0.0033, cloning queries 0.0010 and voting 0.00074. On full MNIST the
distance loop alone took 335 ms vs 1.02 ms for selection. The probes
check exact scalar equality but materialize distances separately; they
are not additive fractions of the fused production call. Tile sizes 32
and 256 offered no consistent gain. Optimizing voting alone cannot explain
the reversal. This study measures the cost of the Rust distance loop; it
does not identify a particular BLAS instruction as the cause.

On 60,000 Fashion-MNIST rows the fitted Rust model owned another copy:
median fit peak RSS **726 MiB**, growth **360 MiB**, versus **484 MiB**
and **2.9 MiB** in Python. Prediction peak/growth was 726/0.2 vs
485/0.2 MiB. Phase baselines include runtime, inputs and earlier live state.
Short peaks may fall between samples. Each median is computed separately.

## How many batches repay a more expensive fit?

For native vs scikit-learn take the median paired fit difference (native
minus reference) and divide by median prediction savings (reference minus
native). Round up. Zero means no initial debt. With positive debt and
nonpositive savings there is **no** break-even. These figures describe
alternating independent process rounds, not a service-level guarantee.

| Train × columns | Ridge 32 | Ridge 4096 | Logistic 32 | Logistic 4096 |
|---|---:|---:|---:|---:|
| 512 × 12 | 0 | 0 | 0 | 0 |
| 8192 × 12 | 0 | 0 | 5 | 14 |
| 8192 × 64 | 31 | 42 | 74 | none |
| 8192 × 64, last column ≈ first | 24 | 69 | 61 | none |

At 8192 × 64, logistic on 32 queries cost 0.00129 ms native, 0.00200
through the Python binding and 0.03862 in scikit-learn. On 4096 it cost
0.15767, 0.20496 and 0.10733. Extra fit time of 2.87 ms could never be
recovered at that batch size. The wrapper comparison includes conversion,
validation and output allocation. Tiny calls approach clock granularity.

The Gaussian fixtures use PCG64 seed 42, an unpenalized intercept and
unit L2 penalty. The near-copy adds `1e-5` times the previous last column.
Ridge has a direct solve; logistic L-BFGS used 11/11, 10/8, 10/10 and
10/10 iterations (native/reference, table order). Largest infinity norms
of the penalized gradient divided by row count, including the unpenalized
intercept residual, were `4.6e-15` or less for Ridge and `8.3e-9` or less
for logistic. Maximum prediction differences: `3.2e-14` and `1.33e-7`.

## Forest: quality is different from agreement

On the published synthetic housing split (10,000/2,000), 16 trees, depth
10 and all eight features, seed 42 reproduced RMSE **26.4844** vs
**26.6318** against truth, yet **6.8699** between predictors. Across
seeds 42–49 the median cross-engine distance was 6.7750. All 28 within-
engine seed pairs gave medians 6.6738 for Rust and 6.7913 for scikit-learn.
Those pairs share models; they are descriptive, not independent replicates.

Using identical PCG64 bootstrap counts as sample weights on 16 separate
trees reduced the distance to **2.3311** (truth RMSE 26.8123 vs 26.8519).
It doesn't synchronize feature traversal or finite-precision split ties.
For example, both columns of `[0,0,1,1]` perfectly predict the same target.
At the root, seed 3 chooses column 1 in Rust and 0 in Python. On `[0,1]`
and `[1,0]` the stumps therefore give opposite answers despite zero training
error. This counterexample does not apportion the remaining housing gap.

## Reproduce

Use a Python 3.12 environment at `benchmarks/.venv` and the dataset
[terms and cache commands](../../BENCHMARKS.md). From the root:

```sh
python -m pip install -r benchmarks/requirements.txt psutil==7.2.2 maturin
maturin develop --release --locked
cargo build --release --locked -p sklearn-bench --example workload_curve --bin sklearn-bench
cargo xtask dataset fetch mnist
cargo xtask dataset fetch fashion-mnist
export RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
target/release/sklearn-bench profile-neighbors
python benchmarks/workload_curve.py images --output target/images.jsonl
python benchmarks/workload_curve.py linear --output target/linear.jsonl
python benchmarks/forest_gap.py
```

`digits` skips external datasets. Every row archives a buffer SHA-256 and
three rounds of shuffled engine order with fresh processes, one profiled
warm-up and seven timed calls. The table gives medians of process medians
and **medians of paired ratios**, not ratios of table entries. Intervals
resample the three ratios 2,000 times (seed 42); with three rounds these
usually reduce to the observed range. Repeat with `--rounds 10` on a quiet
machine before choosing an implementation. Kernel probes are a separate
single-process diagnostic. Native and binding builds use the benchmark
and maturin manifests respectively, with their default features.
