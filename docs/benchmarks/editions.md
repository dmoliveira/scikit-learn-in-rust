# BenchAtlas editions

[Benchmarks](https://dmoliveira.github.io/scikit-learn-in-rust/benchmarks/)
opens the newest full recording. The overview, charts and recorded calls
share one case, reference and clock. Select a square to inspect a case, or
focus a row of squares and use the arrow keys and Enter.

**Full report** opens the original three-engine tables for that edition.
They keep their published order, clocks and comparisons. Choose a case name
in a table to chart it. **Find in report** returns to the three matching
timing rows. For example, compare the [third Energy fold](https://dmoliveira.github.io/scikit-learn-in-rust/benchmarks/?run=v9&case=energy-ridge-fold3&vs=baseline#report-case)
with its [timed calls](https://dmoliveira.github.io/scikit-learn-in-rust/benchmarks/?run=v9&case=energy-ridge-fold3&vs=baseline#spread).
Use **Downloads** for the Markdown, CSV, JSONL and exact replay command.

Choose a metric and a version. Each miniature bar
shows the fraction of eligible cases where Rust strictly beat the selected
reference. Open **Compare this case across versions** to see actual values.
The bars in that table share a scale across both engines and all editions.
**Copy link** keeps the edition, case, comparison, metric, clock and chart type.

| Report | Cases | What changed | Reproduction guide |
|---|---:|---|---|
| [v1](https://dmoliveira.github.io/scikit-learn-in-rust/benchmarks/?run=v1) | 70 | Original 35 datasets, three calls per phase | [Original screen](../research/benchatlas-746357ff/README.md) |
| [v2](https://dmoliveira.github.io/scikit-learn-in-rust/benchmarks/?run=v2) | 71 | Added Taxi, matched Isolation Forest sampling, two calls per phase | [Three-way comparison](../research/benchatlas-v2/README.md) |
| [v3](https://dmoliveira.github.io/scikit-learn-in-rust/benchmarks/?run=v3) | 71 | Compared all cases with scikit-learn | [v3](../research/benchatlas-v3/README.md) |
| [v4](https://dmoliveira.github.io/scikit-learn-in-rust/benchmarks/?run=v4) | 71 | Joint quality, timing and memory criteria | [v4](../research/benchatlas-v4/README.md) |
| [v5](https://dmoliveira.github.io/scikit-learn-in-rust/benchmarks/?run=v5) | 71 | Reported phase memory increases | [v5](../research/benchatlas-v5/README.md) |
| [v6](https://dmoliveira.github.io/scikit-learn-in-rust/benchmarks/?run=v6) | 71 | First process CPU clock | [v6](../research/benchatlas-v6/README.md) |
| [v7](https://dmoliveira.github.io/scikit-learn-in-rust/benchmarks/?run=v7) | 71 | Gaps that repeated on both clocks | [v7](../research/benchatlas-v7/README.md) |
| [v8](https://dmoliveira.github.io/scikit-learn-in-rust/benchmarks/?run=v8) | 71 | One fit plus repeated prediction batches | [v8](../research/benchatlas-v8/README.md) |
| [v9](https://dmoliveira.github.io/scikit-learn-in-rust/benchmarks/?run=v9) | 71 | Recurring memory costs and [case findings](https://github.com/dmoliveira/scikit-learn-in-rust/issues/724) | [v9](../research/benchatlas-v9/README.md) |

Case numbers follow each JSONL file's row order after the header. The same
case can have a different number in v1. Links and transitions track the
dataset, model, tag and (for Isolation Forest) tree count instead. The v2
charts include Taxi; the original v2 summary compares the initial 70 separately.

## Read the measurements

- Each full screen is one round. The line and boxplot describe **different
  cases**, not timing uncertainty. Ratios are reference ÷ candidate. Above
  1× favors Rust. Quality uses each metric's direction at six decimals.
- All screens have elapsed calls and sampled RSS. Phase increases use each
  worker's peak minus its starting RSS. Zero is a valid observation: it counts
  in the comparison and appears beside the logarithmic chart, outside the
  positive-ratio distribution. A short peak can escape sampling.
- CPU time starts in v6. A dash means unavailable. Electricity interleaves
  predictions and updates, so its two replays have a shared peak and no
  batch projection. The replay chart sums the elapsed update and prediction
  intervals per call through v5 and shows measured replay CPU from v6.
- Changes in counts are descriptive. Confirm speedups with paired, reversed
  runs. The [follow-up studies](https://dmoliveira.github.io/scikit-learn-in-rust/benchmarks/#insights)
  link to their own recordings under **Recording → Focused studies**. The
  [quick suite](https://dmoliveira.github.io/scikit-learn-in-rust/benchmarks/experiments.html)
  uses a separate native Rust benchmark and keeps its standalone HTML export.

## Rebuild without measuring

From the repository root, Python 3.10+ and the standard library are sufficient
to regenerate the [edition index](editions.js). The generator reuses the
[reporter](../../benchmarks/benchatlas_report.py) to validate the workers,
inputs, medians, scores and predecessor chain. It regenerates every `report.md`
in memory and rejects missing or changed text before publishing. The first two
recordings have different schemas; from v3 it requires a complete matched replay.

```sh
python3 -S benchmarks/benchatlas_editions.py --check
cargo xtask site
cargo xtask lessons
cargo xtask serve 8000
```

Open `benchmarks/` under the printed preview URL. The site build stages
the pinned D3 bundle and converts each report to HTML under a filename
containing its Markdown SHA-256. The browser verifies the recording before
displaying it. Opening **Full report** loads only the selected edition's
tables. Opening case history loads the other recordings on demand.

## Publish the next full screen

1. Follow the [wheel and data setup](../research/benchatlas-v9/README.md#measure-the-wheels)
   using the current [recorder](../../benchmarks/benchatlas.py). Keep the
   historical wheel, inputs, engine order and timing settings. Record the
   candidate's actual source commit. `--suite local --verify-screen` advances
   the edition from the previous full screen. Use a fresh output path.
2. Verify against that predecessor and write the report. For example, to
   follow v9 with v10, set `ATLAS`, `OLD`, `NEW` and `CANDIDATE` as in the
   guide (`CANDIDATE` is the full commit of the wheel in `NEW`):

   ```sh
   previous=docs/research/benchatlas-v9/screen.jsonl
   next=docs/research/benchatlas-v10
   PYTHONPATH="$NEW${PYTHONPATH:+:$PYTHONPATH}" python -B benchmarks/benchatlas.py "$ATLAS" \
     --suite local --tol 1e-4 --three-way --baseline "$OLD" \
     --check-bytecode --check-ridge --rounds 1 --repeats 2 \
     --old-revision fdfa44132d8e16ef243500d90043070a6d5f2d42 \
     --new-revision "$CANDIDATE" --verify-screen "$previous" --output "$next/screen.jsonl"
   python3 -S benchmarks/benchatlas_report.py "$next/screen.jsonl" \
     --verify-replay "$previous" > "$next/report.md"
   ```

3. Add `$next/README.md` with the builds, environment, reproduction steps,
   limitations and a `benchmarks/?run=v10` link. Keep focused studies outside
   `benchatlas-vN/screen.jsonl`. If inputs or controls change, establish a
   new comparison protocol before extending the matched series.
4. Run `python3 -S benchmarks/benchatlas_editions.py` and review the new
   `docs/benchmarks/editions.js` entry. Run the checks above and commit the
   edition directory and index together. The version strip, case history,
   recording selector, full report, downloads, previous-version links and
   latest default use this index.
   Pages checks it before publishing. No chart template or list of versions
   in the application needs editing.
