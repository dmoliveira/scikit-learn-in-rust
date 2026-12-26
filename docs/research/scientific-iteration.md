# Learning Rust Through Machine Learning

**An Experimental Study of Faster Scientific Iteration with Scikit-Learn-Compatible Estimators**

[Manuscript source](scientific-iteration.tex) · [Build script](../../benchmarks/benchatlas_paper.py)
· [Study protocol](model-search.md#protocol) · [BenchAtlas v9](benchatlas-v9/README.md)

This working draft asks how many complete experiments finish before a
deadline. The strongest evidence is the [paired Ridge comparison](model-search.md):
the CPU speedup over released Rust on Digits was 24.73× on an M5 Pro
and 30.10× on an M1. In two one-minute runs the M1 finished 168
searches with modified Rust each time, versus 43 and 42 with
scikit-learn. Across the 56 Fashion-MNIST partitions, four distinct
penalties won at least once. The pilot measures the opportunity to
check fold sensitivity on fixed data. It cannot establish improved
learning outcomes or higher accuracy from making more attempts.

## Evidence by question

| Question | Evidence |
|---|---|
| Does reducing a memory peak increase completions? | [K-means, four-second runs and Figure 1](iteration-budget.md) |
| When does a faster batch buy another trial? | [K-means, revised query and M1 deadline](prediction-products.md) |
| How many complete grid searches fit in a minute? | [Paired timings, replication, minute pilot and Figure 2](model-search.md) |
| How many scored resamples fit in four seconds? | [Leave-one-out Ridge and independent replay of 309 seeds](leave-one-out-and-retrieval.md#four-seconds-for-resampling) |
| Does the choice of retrieval method improve quality? | [SciFact: fixed BM25, TF-IDF and full-sort controls](leave-one-out-and-retrieval.md#scifact-the-cost-of-changing-ranking-methods) |
| Where does histogram training spend time? | [Native phase profiles and a rejected optimization](histogram-sample.md) |
| How sensitive is agreement to stopping? | [HAR](har-stopping.md) · [Binary ranking, probability scores and CoverType](solver-stopping.md) |
| Does changing the forest seed change which score is higher? | [Extra Trees on 20 seeds, including ECG class recall](forest-seeds.md) |
| Which historical cases can we compare? | [v1](benchatlas-746357ff/README.md) · [v9](benchatlas-v9/README.md) · [Case checks](../../benchmarks/benchatlas_iteration_report.py) |

For the historical check we require the same dataset, variant, model,
seed, shape, target shape, sparsity, input and holdout hashes, estimator,
metric, recorded Rust options, source revision, file hashes and split.
We exclude preprocessing time from that identity. The six Isolation
Forest cases have different recorded options, and Taxi is absent in v1.
The remaining **64 cases on 33 datasets** include **62 byte-identical
Rust outputs**. The other two are Rossmann (score change `+2.88e-12`)
and M5 (`+4.44e-15`). Version 1 used three calls per phase and lacks a
CPU clock. Use the paired measurements for performance conclusions.

## Try the two implementation exercises

With this branch's release wheel installed, the
[fold reuse](../../tests/test_ridge.py) and
[whole-query overflow](../../tests/test_cluster.py) exercises in Section 6
run on synthetic inputs. They require no BenchAtlas downloads.

```sh
RAYON_NUM_THREADS=1 python -m pytest -q tests/test_ridge.py tests/test_cluster.py \
  -k 'tall_fold_products or tall_classifier or wide_prediction'
```

In the first exercise check whether two uses of the same penalty have
the same validation score. In the second, compare calling `predict`
once with calling it on three blocks separately. The individual blocks
can succeed even when the full query must report overflow.

## Verify and typeset

From the repository root, run the following with Python 3.12.16. The
reports and replay tests use the standard library. The paper build needs
Matplotlib 3.11.2, the default DejaVu fonts and Tectonic on `PATH`.
It runs both reports, checks the wheel identities across studies, derives
both tables from the Ridge recordings and checks every cell against the
standalone LaTeX. It regenerates the figures and compares the SVGs byte
for byte. The first Tectonic run can download TeX resources. Use
`--offline` after the bundle is cached.

```sh
python -B benchmarks/benchatlas_iteration_report.py docs/research
python -B benchmarks/benchatlas_quality_report.py docs/research
python -B benchmarks/test_benchatlas_iteration.py
python -SB benchmarks/benchatlas_throughput_report.py docs/research
python -SB benchmarks/test_benchatlas_throughput.py
python -B benchmarks/benchatlas_paper.py target/paper
```

The leave-one-out and retrieval results are a follow-up to the manuscript.
Their verification commands run independently. The paper build writes
`target/paper/scientific-iteration.pdf` and
`target/paper/manuscript-source.zip` into a new directory. The archive
contains the LaTeX source and both PDF figures. The reports identify
regressions in the discarded prediction and binning experiments. Those
recordings are retained so the decisions can be checked. The paper links to the
[recordings at a fixed revision](https://github.com/dmoliveira/scikit-learn-in-rust/tree/ff7961cf4446b2a2b348980651f2920e1951eab3/docs/research).
The draft leaves authorship and affiliations for author review. Before
submission, review the AI assistance disclosure and check original
dataset terms and required citations. The recordings
contain aggregate measurements and hashes; the data and fitted models
stay outside the repository.
