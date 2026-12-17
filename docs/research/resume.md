# What work survives an interrupted search?

**17 of 40 fits survived.** Every restarted run chose the same model
with the same 40 scores. The search itself finished sooner in all four
pairs. Including Python startup, the restarted process finished sooner
in only two.

[Paired runs and ordered scores](resume-53c90568.json) ·
[Search](../../benchmarks/studies/resume.py) ·
[Independent replay](../../benchmarks/studies/check_resume.py) ·
[Failure tests](../../benchmarks/studies/test_resume.py)

## Which fit comes next?

Suppose each candidate has five folds. You have finished 17 fits.
Should the next process start candidate four from scratch?

No. Three complete candidates took 15 fits, and two folds of the fourth
are already scored. The next job is **candidate 3, fold 2** in zero-based
order. Its seed is `197860369`. A fresh Rust histogram regressor fits
only those training rows and gets RMSE `60.968200` on that fold. No tree
needs to survive the interruption. This experiment saves the *search
schedule and results*, independently of any estimator's warm-start or
[fitted state](../fitted-state.md).

Try it from the repository root with Cargo and `uv`. The first call
prepares the pinned Python 3.12 environment and builds the Rust extension.
Use a new checkpoint path. Each call verifies the search plan before
continuing.

```sh
cargo xtask resume --checkpoint target/search.json --stop-after 17
cargo xtask resume --checkpoint target/search.json
cargo xtask resume --checkpoint target/search.json
cargo xtask resume --uninterrupted
```

Read the number of new fits: **17 → 23 → 0**. The third call should
leave the completed checkpoint byte-identical. Compare the history and
state hashes from the last three calls. The uninterrupted control fits
all 40 models and should reach exactly the same state. `--stop-after`
counts completed fits **including** any already saved.

## Decision rule for the repeat

Keep the [original rule](https://github.com/dmoliveira/scikit-learn-in-rust/blob/22ab0a9a36e62dfc1d6669f24277f606c6ea25d9/docs/research/pilots.md)
and [original workload](resume-8942545.json). Continue only if the
resumed search:

1. Matches all ordered fold scores **bit for bit**, the winner and the
   generator position of a fresh 40-fit search.
2. Rejects a changed input before another fit or checkpoint write.
3. Requires at least one third fewer fits after restart. Measure saved
   work separately from elapsed time.

Use the same data, eight configurations, five folds, per-fit seed
sequence, scoring and interruption after 17 completed fits. Compare four
fresh-process pairs. In each pair measure a saved prefix, then compare
two ways to finish: rerun all fits without writes or resume and continue
checkpointing. Alternate order, twice each way. Record search time, time
spent writing checkpoints and whole-process time. Count the prefix as
sunk for both restart options. Show the total cost separately.

Before trusting a restart, test an abrupt process exit between flushing a
new file and replacing the previous one. The last complete checkpoint
must remain readable and resuming it must produce the uninterrupted
state. Also check damaged records with recomputed checksums: a digest
alone cannot validate the meaning of a field.

## Same training problem, three records

Use the unscaled diabetes regression data bundled with scikit-learn:
442 rows and ten features. The grid has 18 combinations, in this order
from slowest to fastest varying: L2 penalty `0, 1, 10`, feature fraction
`.5, .8`, leaf limit `5, 9, 15`. Each model fits 50 boosting iterations
with early stopping off.

* NumPy PCG64 seeded at 42 draws eight distinct grid indices:
  `1, 12, 13, 8, 14, 6, 0, 9`. Continue that **same** generator for one
  seed per fit in candidate-major order, from `[0, 2³¹)`. Saving its
  position also preserves the cached 32-bit half of a draw.
* Separately, `KFold` shuffles with MT19937 seeded at 42. All candidates
  share the five held-out sets of sizes `89, 89, 88, 88, 88`. Within a
  fold, training and validation rows each stay in original row order.
* Minimize the unweighted mean of the five fold RMSEs, taking the first
  candidate on an exact tie. The study ends at selection. Its score is
  a tuning score; there is no final refit or independent test score.

The [original run](resume-8942545.json), [stricter checkpoint repeat](resume-c9a2e9bf.json)
and [buffered writer repeat](resume-53c90568.json) agree on every fold
score, generator position at completion and winning index. **Candidate
6** (no L2 penalty, half the features, at most five leaves) won with
**55.473626**. The runner and checkpoint format changed across runs, so
their full state digests differ. Agreement is checked *within* a run
before comparing the results across revisions.

## Did skipping 42.5% of fits save 42.5% of the time?

No. These are medians of the four paired runs with the buffered writer,
on a shared Apple Silicon host with one thread per worker. Search time
includes identifying inputs, verifying any saved prefix, fitting,
predicting, scoring and writing each new checkpoint. The enclosing
process time also includes imports, loading the data and reporting.

| Work | Fits run | Search ms | Of which writes ms | Process s |
|---|---:|---:|---:|---:|
| Save the prefix | 17 | 109.964 | 24.855 | 2.184 |
| Restart from scratch | 40 | 197.795 | 0.000 | 2.238 |
| Resume | 23 | 168.879 | 36.206 | 2.983 |
| Prefix + restart from scratch | 57 | 306.205 | 24.855 | 4.495 |
| Prefix + resume | 40 | 279.201 | 61.061 | 5.002 |

Sum costs within each pair before taking the median. Likewise, the
median **paired** change (resume minus restart from scratch) was
**−10.111 ms** for the search and **+602.669 ms** for the whole process.
Subtracting column medians answers a different question. Resume avoids
repeating 17 fits, but still writes 23 checkpoints. An uninterrupted
search with no checkpoints pays for none of those writes.

**Decision: the saved-work threshold passed.** In all four comparisons
changing a single feature value caused a refusal before training, and
the original file remained byte-identical. Continue testing on expensive
fits. These small runs give no reliable whole-process speedup.

### Why write one string?

In the first four-pair repeat, the median time spent writing after
restart was 38.600 ms. To isolate that cost, replay the same 23 packets
through both writers on the same filesystem, without fitting models.
Compare every byte first. Alternate which writer goes first in ten
pairs. Both flush, sync the file, replace by name and sync the directory
on this host. The final JSON file occupies 13,998 bytes.

| Writer | Median ms for 23 writes | Minimum–maximum ms | Peak traced Python bytes |
|---|---:|---:|---:|
| Stream JSON pieces | 55.121 | 46.816–71.846 | 160,349 |
| Encode once, then write | 24.721 | 19.344–42.992 | 48,763 |

The single string was faster in 10/10 pairs. The peak is from one
separate `tracemalloc` pass per writer over the same packets. It covers
Python allocations while writing, excluding the prepared states. It
does not measure resident memory. For larger folds a single JSON
buffer also needs space proportional to the packet size.

## What can go wrong?

The version 2 file contains the ordered candidates and exact fold
indices, data and code hashes, environment versions, metric, generator
state and completed scores. Checkpoint identity includes the actual
native library and Python wrapper bytes. Rebuilding can therefore
require a fresh search even when predictions agree.

* **Bad input or damaged state.** Rebuild the plan and seed sequence
  before fitting. Even with a recomputed checksum, reject a Boolean
  masquerading as index zero, a negative RMSE, repeated folds or a
  wrong generator position. A checksum detects damage; it cannot prove
  that a plausible score is correct. The independent replay refits it.
* **Writer dies during fit 18's publication.** Exit the child process
  after the new file is flushed but before replacement. The temporary
  file contains 18 results; the published file still has 17. Restart
  recomputes fit 18 exactly once and finishes with the original state.
  A failed flush or replacement also preserves the previous file.
  This is a single-writer, local-file exercise. The crash test covers
  process loss, not a power failure or concurrent writers.

### Check all results

Run the first command on its own to replay the published study and run
six recovery tests, including the abrupt exit before replacement. The
last two commands generate and check a new report. Give the report its
own unused path, separate from the checkpoint.

```sh
cargo xtask resume
cargo xtask resume --output target/search-repeat.json
cargo xtask resume --check target/search-repeat.json
```

The launcher copies the wrappers and the hash-verified extension into
one temporary package. The timed processes and the interrupted writer
use that same package. The study uses the diabetes data bundled with
scikit-learn.

The checker reads the compressed feature and target files directly,
partitions a seeded permutation, enumerates the Cartesian product and
calls the Rust extension directly. It scores with scikit-learn's
`root_mean_squared_error` and adds the five scores in the original
binary64 order. It checks all 40 scores, reconstructs 27 worker states
across the three reports and verifies 23 packet hashes. The two
implementations share the fitted-tree engine. Timings are recorded
observations; the checker verifies their structure and ordering.
