# Contributing

Pick a model in the [inventory](docs/estimators.json). Start with a small
example where you know what should happen. Add a failure case or an independent
reference comparison. Keep commits focused on one feature.

If you’re new here, a small example, a clearer explanation or a reproducible
counterexample is a useful contribution. Check the
[open issues](https://github.com/dmoliveira/scikit-learn-in-rust/issues)
and leave a short note about what you’re trying so others can coordinate.
For an experiment, name the question, the baseline and what would count
as an improvement before running the comparison.

## Release notes

**Contributors:** If users will notice your change, add one short bullet
under [Unreleased](CHANGELOG.md#unreleased) in the same PR. Name the
command, lesson or estimator, explain what people can do now and link the
issue or example. Leave the version and date to the maintainer. For an
internal refactor, test or typo, a brief reason in the PR is enough.

Use the first heading that fits. Add it as a `###` heading if missing.

| Heading | What to tell readers |
|---|---|
| Added | What they can try and where to start. |
| Changed | What behaved differently before, including defaults and performance tradeoffs. |
| Deprecated | What to use instead and when support will end, if known. |
| Removed | What stopped working and how to migrate. |
| Fixed | Which input triggered the problem and what now happens. |
| Security | Who is affected, the fixed version and any action needed. |
| Known limits | Which inputs or settings still differ from the reference. |

Example under **Fixed**: “`LabelEncoder` now accepts a generator without
losing its labels on a second pass ([#256](https://github.com/dmoliveira/scikit-learn-in-rust/issues/256)).”
Use full links so they also work on GitHub Releases. For a numerical change,
link the comparison and say when results can still differ.

### Publishing a version

1. Group related changes. During `0.x`, bump the patch for compatible fixes
   and optimizations, or the minor for new features or breaking changes.
   Flag breaking changes in the opening paragraph and give a migration.
2. Move the bullets below a new `## X.Y.Z — YYYY-MM-DD` heading, newest
   first. Keep `## Unreleased` empty above it. Start with who benefits and
   one way to try it. Omit empty categories and credit contributors.
   Pin links to source and examples in this release to `blob/vX.Y.Z/`
   instead of `blob/main/`. For interactive examples, use the published
   [Pages site](https://dmoliveira.github.io/scikit-learn-in-rust/) and
   keep the query settings in the link.
3. Set `workspace.package.version` in the root [Cargo.toml](Cargo.toml).
   All six crates inherit it, and Maturin reads the bindings version for
   the wheel. Run `cargo check -p xtask` to refresh `Cargo.lock`, then
   `cargo ml --version` and `cargo xtask release-notes`. Review the notes
   in `target/release-notes-vX.Y.Z.md` and include the lockfile in the PR.
4. After the merged `main` commit passes Test and deploys the playbook,
   regenerate the notes from that exact checkout. Tag that commit `vX.Y.Z`
   and publish a [GitHub release](https://github.com/dmoliveira/scikit-learn-in-rust/releases)
   using the generated file. Check that the tag and tested commit match.
   Correct a published version with a new release rather than moving its tag.

## Local checks

Use stable Rust and system OpenBLAS for `full`. All project commands are
Rust binaries. `cargo ml --help` lists the [CSV commands](cli/src) and
`cargo xtask --help` lists the commands in [tools/src](tools/src).
Install [elan](https://github.com/leanprover/elan) for the pinned Lean proofs.

```sh
cargo fmt --all --check
cargo clippy --locked --workspace --exclude sklearn-rust-python --all-targets --all-features -- -D warnings
cargo test --locked
cargo test --locked --example prequential_lesson
cargo test --locked --features full,serde
cargo test --locked -p sklearn-cli
cargo test --locked -p sklearn-bench
cargo xtask catalog
cargo xtask terrain
cargo xtask proofs
```

`cargo xtask proofs` runs `lake build` with the project's pinned Lean
toolchain and checks the [evidence dashboard](docs/reliability/README.md),
including the links from estimators to theorem declarations.
Run `cargo xtask` from inside the checkout you want to check. The launcher
and tests that open the checkout compare their compiled source fingerprint
with `tools/Cargo.toml` and the Rust and HTML files under `tools/src`.
If Cargo reused a different implementation, they stop before opening the
browser or writing a report. Older executables can lack this check.
`cargo test --locked -p xtask` exercises both identical and changed sources.

For [paired builds](BENCHMARKS.md#comparing-two-native-builds) and release
checks, give each revision fresh output and intermediate directories.
This also isolates dependencies and binaries outside the launcher check.
For example, from the exact release checkout:

```sh
CARGO_TARGET_DIR="$PWD/target/review" CARGO_BUILD_BUILD_DIR="$PWD/target/review" cargo xtask release-notes
```

Use a different path for the other revision. The notes still go to
`target/release-notes-vX.Y.Z.md` in the selected checkout.

`cargo xtask catalog` checks both feature sets by compiling external imports.
It builds `full` to populate Cargo's offline cache. Use `--write`
to update the source and binding flags in the pinned inventory, including
after changing `__all__`. Keep the README totals synchronized. A matching
import is a first check; compare behavior before claiming equivalence.
For clusters, compare partitions rather than IDs.

The optional Python reference suite checks the inventory against upstream
discovery, runs the Python lesson snippets and compares numerical behavior:

```sh
uv venv --python 3.12
uv pip install . pytest -r benchmarks/requirements.txt 'maturin>=1.12,<2' 'pandas==3.1.2'
uv run --no-project pytest -q tests
uv run --no-project maturin develop --locked --release --features full
uv run --no-project pytest -q tests
```

On macOS with Homebrew OpenBLAS, use the editable `maturin develop`
command above for `full` tests. If you need to test a wheel installation
and Maturin [cannot locate a GCC library](https://github.com/dmoliveira/scikit-learn-in-rust/issues/538)
such as `@rpath/libgcc_s.1.1.dylib` during repair, build a **local** wheel:

```sh
uv run --no-project maturin build --locked --release --features full --auditwheel skip --out target/local-full
```

Install the exact `.whl` path Maturin prints with `uv pip install --reinstall-package scikit-learn-in-rust PATH`.
This wheel loads OpenBLAS from the build machine’s Homebrew installation.
Keep it local. The default wheel needs neither OpenBLAS nor this option.

To check type hints in the installed wheel, run these commands after
installing the default build and before switching to `full`:

```sh
uv pip install 'mypy==2.4.1'
uv run --no-project python -I -m mypy -p sklearn_rust
uv run --no-project python -I -m mypy --follow-imports=silent benchmarks/*_types.py
```

The first check reports errors inside the package. The second checks
what callers see: an example using `assert_type` can catch a return
type that became `Any` even when the package check passes.

Use `cargo xtask api-gaps` for the offline summary or, for example,
`cargo xtask api-gaps ensemble` to see the missing names on each estimator.
Each missing constructor key counts once per estimator. Output naming
methods count separately. When you add a key or `get_feature_names_out`,
remove it from the [snapshot](tests/fixtures/estimator_gaps.txt), dropping
the line if it becomes empty. The protocol test compares the sorted lines
with both rebuilt packages against the pinned reference. A matching name
doesn't establish which values work: add a comparison showing the effect
on fitted output.

### Replay the encoder suite

With the wheel and test dependencies installed above, run the same
scikit-learn 1.10.0 tests in two fresh processes:

```sh
uv run --no-project cargo run --locked -p sklearn-bench --features reference --example encoder_suite -- --upstream
uv run --no-project cargo run --locked -p sklearn-bench --features reference --example encoder_suite
```

Check the printed import paths and compare the two SHA-256 values
(test source and ordered case names) across runs. The [Rust runner](benchmarks/examples/encoder_suite.rs)
selects the two encoder classes before pytest parameterization and
restores the original imports before running the cases. It requires
267 passes, including the pandas examples. Pandas is optional for wheel
users. Keep [our own regression cases](tests/test_encoder_inputs.py) for
boundaries the upstream suite misses, including checkpoint reloads.

For `DictVectorizer`, run `--dictionary --upstream` and `--dictionary`
in separate processes. Both must collect all 38 cases in the same
order. The only supplied fixture is seed 566 for the vocabulary shuffle.
Run `cargo xtask reference dictionary_reference` for wide numeric
records and [test the Python key identities](tests/test_dict_vectorizer.py)
after selection and reload. Display names alone can hide a swapped column.
For integer output, compare the stored dtype and values **before** any
float conversion. Try [two adjacent counters](docs/fitted-state.md#can-a-counter-go-up-without-the-matrix-changing),
a tag that shares a numeric column, and an out-of-range unknown key.
Check both the original CSR positions and the sum when tags repeat.

For [dictionary timings](BENCHMARKS.md#does-a-numeric-dictionary-need-the-training-values),
keep each wheel's `feature_extraction.py` beside its extension. Check
the archived comparison with `cargo xtask dictionary-repeat --check`.
For new timings use the same frozen driver for both wheels and both
controls. Compare query starting RSS as well as its peak: memory left
over from fitting can make the next call look unusually cheap.

For `FeatureHasher`, pass `--feature-hasher` first. This mode runs the
12 public cases without requiring pandas. It excludes the one test that
only calls scikit-learn's private Cython seed function.

```sh
uv run --no-project cargo run --locked -p sklearn-bench --features reference --example encoder_suite -- --feature-hasher --upstream
uv run --no-project cargo run --locked -p sklearn-bench --features reference --example encoder_suite -- --feature-hasher
cargo xtask reference hashing_reference
```

The last command checks the Rust API separately, including the
[difference between zero input and cancellation](docs/hashing.md).

For `HashingVectorizer`, replace `--feature-hasher` with
`--hashing-vectorizer` in both runs. Keep the reference file intact.
The runner selects nine tests that construct the vectorizer directly
and 19 cases that receive its class or an instance. All 28 must pass.
If the module fails to import, report that failure separately: no test
cases ran. The [local checks](tests/test_hashing_vectorizer.py) also
exercise borrowed streams, subclass analyzers and float32 rounding.

For `CountVectorizer` and `TfidfVectorizer`, run `--vocabulary --upstream`
and `--vocabulary` in separate processes, then `cargo xtask reference
text_restart_reference`. The Rust runner selects 89 public cases from
the pinned text suite. It checks both hashes and opts into CSR for our
two classes before collection. It excludes the private SciPy column
reindexer. Check that the import path points to the intended wheel.
For changes to [vocabulary selection](docs/vocabulary.md), also exercise
the dense default, narrow counters, empty batches and one-shot streams in
[the local tests](tests/test_vocabulary.py). A suite import failure has
no pass count.

For [dense query changes](BENCHMARKS.md#how-much-memory-does-a-dense-query-need),
compare the same fitted columns on mixed and all-absent notes. Sample RSS
before inspecting the output: reading every zero can change residency.
Keep each wheel's `_vocabulary.py` beside its extension. Run `cargo xtask
query-repeat --check` for the archived controls. A new measurement needs
both same-build replays from its own comparison, in the same launch order.

For `PatchExtractor`, run `--patches --upstream` and `--patches`. The
six pinned tests use a synthetic 768 × 1024 ramp and seed 561 in place
of the two upstream fixtures. No image download is needed. The upstream
downsampling and color conversion still run. The public tests mostly
compare shapes. Use `cargo xtask reference patch_reference` for every
pixel, and [the installed-wheel checks](tests/test_patches.py) for
strided views, independent output, stream position and older pickles.

### How CI chooses checks

[Test](.github/workflows/ci.yml) checks the PR merge tree. The
[planner](.github/ci.rs) narrows checks for recognized Python, PyO3, Rust
integration test, guide, notebook and proof changes. For example, a binding
module runs formatting, Clippy and both Python builds; a change to a Rust
integration test runs the native job. A changelog entry adds the playbook
check. Exports, shared inputs, uncertain diffs and pushes to `main` get
the full set. The required `rust` check verifies every planned result,
including deliberate skips.

The planner uses the runner's preinstalled Rust compiler. The final gate
runs on `ubuntu-slim`. When [comparing CI routes](https://github.com/dmoliveira/scikit-learn-in-rust/issues/343),
record both elapsed time and the sum of active job times for the same
patch. Parallel jobs can reduce one while increasing the other.
When editing the routing, run these checks from the root:

```sh
rustc --edition 2024 --test .github/ci.rs -o target/test-ci
target/test-ci
actionlint
```

Playbook deployment requires a successful run on the current `main` commit.

Changes to SVM, seed handling and model selection also run focused reference
tests, for example `cargo xtask reference svm_reference`.
[Extended checks](.github/workflows/extended.yml) run the full reference
suite, a Python 3.10 NumPy-only wheel check and macOS ARM64 parity nightly.
Sunday and manual runs also audit dependencies and save timing, memory and
quality reports for 30 days. Compare like-for-like workloads; shared-runner
timings are observations, not pass criteria. External datasets stay opt-in.

## Bounded input regressions

The [input cases](tests/input_fuzz.rs) enumerate small CSR layouts and
classification outcomes, check failed updates, and truncate checkpoints
at every byte. The [IDX tests](benchmarks/src/real/idx.rs) exercise
compressed streams in memory. Run them offline after caching dependencies:

```sh
cargo test --locked --offline -j 2 --features serde --test input_fuzz
cargo test --locked --offline -j 2 -p sklearn-bench --bin sklearn-bench compressed_idx
```

Minimize new failures to an explicit input or fixed seed. Keep the regression
in the ordinary test suite so CI never needs a public dataset.

## Compare Rust and scikit-learn

`cargo xtask reference` runs the opt-in Rust comparison tests serially using
the pinned benchmark environment. Use `cargo xtask reference solver_reference`
to run just the [linear solver checks](docs/solver-stress.md). The runner uses
`uv` to install the reference packages and PyO3 to call the upstream models.

With `uv` installed, `cargo xtask benchmark all --quick --repeats 2` runs the
seven paired experiments on small inputs. The [integration test](tools/tests/benchmarks.rs)
runs that command and checks numerical agreement and report contents without
setting timing thresholds:

```sh
cargo test --locked -p xtask --test benchmarks -- --ignored
```

For a new public snapshot, run `cargo xtask benchmark all --publish` on an
otherwise idle machine. Review the generated tables, CSV and JSON under
`docs/benchmarks/` and update the [benchmark guide](BENCHMARKS.md).
Keep early performance results out of the main README. Staging uses this saved run, so CI and
local previews show the same measurements.

## Try one streaming experiment

Start with the [36-reading traffic exercise](docs/streams/README.md#try-your-own-csv).
The data is in the checkout. Try to predict the next value without
learning from it first:

```sh
cargo ml forecast cli/examples/traffic.csv --target vehicles_per_hour --level-scale 6000 --change-scale 120 --time event_s --max-gap 180
cargo xtask streams scorecard
```

The first command uses only the order and measurement times in the small
CSV. The second replays all three sources with the original issue times.
Pick one row of the scorecard. Can you explain its answer count? For
example, an update can train the model during warm-up without earning
a score.

| What changed? | Focused check |
|---|---|
| Forecast timing or scoring | `cargo test --locked -p sklearn-bench --bin sklearn-bench streams::` |
| CSV parsing or restart | `cargo test --locked -p sklearn-cli --test stream_series` |
| A study or its archived evidence | `cargo xtask streams verify` |
| Agreement with scikit-learn | `cargo xtask reference stream_reference` |

For a speed change, [save a before/after pair](benchmarks/fixtures/README.md)
using identical observations. Share the commands, revision, thread count,
score differences and slower cases too. Timings in a replay belong to
the recording host; use `streams bench` to measure your checkout.
New observations and multi-hour trials are opt-in.

## Preview the playbook

```sh
cargo xtask site
cargo xtask lessons
cargo xtask serve 8000
```

Visit `http://127.0.0.1:8000/`. Staging builds the Rust API, checks every
estimator link, runs the visual notebooks and caches the Three.js archive
under `target/`. The Rust builder checks the SHA-512 pin in `package-lock.json`
before extracting just two browser modules and their MIT license. It runs
`examples/forest_surface.rs` to export tree splits and leaf values for the forest
and gradient boosting labs, plus the winning bins and scores at seven probes
for every signed voting weight. `examples/kernel_surfaces.rs` exports RBF coefficients
for kernel ridge and kernel PCA, plus the graph distributions and an
independent prediction for the label spreading lab at each slider setting.
`examples/imputation_surface.rs` supplies the partial observations and five
reference queries per setting of the KNN imputation lab.
`examples/uncertainty_surface.rs` exports the Bayesian ridge posterior and
five independent standard deviation checks per set of training pairs.
`examples/validation_surfaces.rs` trains the ridge, logistic and quantile
labs. Its leave-one-out probes refit on the other 16 rows to check the
deleted residuals independently of the fast solver.
`examples/online_surfaces.rs` exports successive SGD updates, novelty scores,
an ICA filter and sensor likelihoods. The browser checks each slider position
against predictions from the corresponding fitted Rust model.
`examples/nonnegative_surfaces.rs` fits a spectrogram at four ranks and
updates a pickup map at 21 memory settings. Its probes use the complete
Rust reconstructions to check the compact factors used by Three.js.
It also exports topic proportions for 289 notes at each prior setting;
the browser checks entropy against both posterior columns in Rust.
`examples/sparse_surfaces.rs` learns five image patterns and fits sparse
principal axes to 1,089 temperature sensors. The browser combines the
atoms and expands the nonzero loadings, checking each slider setting.
`examples/marginal_surfaces.rs` fits delivery quantiles and a rainfall
power map. The viewer recomputes the ranks and transformed heights from
the landmarks and exponent, then checks them against Rust predictions.
`examples/feature_surfaces.rs` fits terrain bands, hourly and weekly spline
bases, and café target means. Browser probes check bucket boundaries, cycle
wrapping and prior smoothing at every slider setting.

`cargo xtask lessons` drives Chrome directly, checks desktop and mobile layouts,
animation controls, chart frames, notebook downloads, the WebGL-free fallback
and PNG exports, then compiles and runs the rendered Rust snippets.
Set `CHROME_PATH` if Chrome or Chromium is outside the default location.
If Chrome stays alive for 25 seconds without publishing its DevTools
endpoint, the command closes it and tries once with a fresh profile.
An early exit or failed lesson is reported immediately.
Use `cargo xtask live` to compare the published site with the checkout.
It checks downloaded bytes by SHA-256 and reports HTTP failures separately.
On HTTP 502, 503 or 504 it reports the affected file and retries that
download once after one second. A `Retry-After` header, another HTTP error
or a digest mismatch stops the check. Run the local recovery exercise with
`cargo test --locked -p xtask --bin xtask playbook::published_file_recovery -- --ignored --exact`.

Notebook charts use the same one-retry rule for their frame files.
`cargo xtask lessons` simulates temporary and persistent failures on
loopback. It checks the static preview, the **Retry** button and the
linked frame after recovery. To run just this exercise after staging:
`cargo test --locked -p xtask --bin xtask playbook::charts::notebook_chart_recovery -- --ignored --exact`.

The stream audit checks each raw timing log once against `timings.json`.
It compares the manifest the page actually loaded at each screen width
with the checkout, then checks every pair, control and download link.
To count the requests across all three layouts on loopback, run
`cargo test --locked -p xtask --bin xtask playbook::stream_studies -- --ignored --exact --nocapture`.
The browser clicks one forecast download per format and hashes the other
linked files before decoding any text. To check a temporary error, a
misdirected link and a byte mismatch on loopback, run
`cargo test --locked -p xtask --bin xtask playbook::stream_download_recovery -- --ignored --exact`.

Both preview and live checks open every operation in the evidence viewer,
including the separate tree replays. To check just the viewer in Chrome
from `docs/` without building the site, run this at the repository root:

```sh
cargo test --locked -p xtask --bin xtask playbook::evidence_viewer -- --ignored --exact --nocapture
```

`cargo xtask figures` exports all default PNGs and WebP previews into
`target/figures`. Pass model IDs to render a subset. `cargo xtask cover`
renders the README banner there. To publish new art, run:

```sh
cargo xtask figures --write kernel-ridge kernel-pca
cargo xtask cover --write
cargo xtask terrain --write
cargo xtask site
```

The bundled Space Grotesk and IBM Plex Mono fonts are distributed under the
[Space Grotesk](docs/space-OFL.txt) and [Plex](docs/plex-OFL.txt) OFL licenses.

### Edit a visual notebook

Edit the `.ipynb` cells in [notebooks](notebooks/README.md). Keep a single
question, three steps and one experiment. Build a `frames` vector of
`sklearn_notebooks::Chart` values and call `.show()` on the settings to
save. Use `cargo xtask notebooks --write` to refresh the inline SVGs and
stdout, then `cargo xtask site` to preview. The default `cargo xtask notebooks`
checks saved outputs and writes the readers and frame data to `target/notebooks`.

The Rust runner compiles each notebook's cells in sequence in a downstream
crate, replacing the Evcxr `:dep` line with a local Cargo dependency. Give
variables shared across cells explicit types and check **Run All** in a fresh
Rust kernel: Evcxr infers types one cell at a time. Register new books in
`tools/src/notebooks.rs` and add a matching card in `docs/index.html`.
