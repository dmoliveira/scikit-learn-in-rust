# Does predicting a change beat repeating the last reading?

[Frozen split and thresholds](replication.json) · [Source credits, clocks and terms](README.md#source-credits-and-transformations)

The historical run and any capture before 17 December UTC are **pilots**.
Start a fresh 28-day series at that boundary. Days 1–14 are development;
15–28 are evaluation by UTC **issue** day. No tuning during evaluation.
Continue online updates from earlier labels. Allow one final day to resolve
pending issues; never add its issues to evaluation. A day counts only if at
least 80% of the scheduled polls were attempted and every horizon has at
least 12 scored answers. For a feed with fewer than 12 complete evaluation
days, extend by whole weeks until it has 12. Report incomplete days too.

Use the [recorder's acceptance and gap rules](README.md#what-counts-as-a-forecast).
Keep each raw directory and its manifest, including failures and skipped
slots. Horizons count accepted observations, **not** minutes of warning.
Discard pending issues on a source gap. Require target measurement strictly
after issue; learn only at receipt. Resolve older questions before issuing
the next one. Preserve features, predictions, issue, measurement and arrival
clocks; no retrospective training on revised values.

For each feed and horizon compare the same answered issues after 12 updates:

* Repeat the last reading; EWMA including the current reading (start at first
  value, reset on gaps); SGD on **level**; and the recorder's current SGD on
  **change**, added to the last reading. Both fits use the original clipped
  features, intercept, squared error, no penalty or shuffle. An independent
  learner per horizon receives one update per eligible answer.
* Seasonal persistence uses the last observation at or before issue's
  source time minus one day plus the nominal horizon (360 s per weather
  tick, 60 s otherwise), at most one gap old and available by issue.
  Compare all methods again on this smaller common intersection.
* Flag a transition when the absolute difference of the two recorded
  **decimal levels** meets the frozen threshold, using zero on resets.
  This subgroup is descriptive.

Primary contrast: current residual SGD minus persistence MAE, in each feed's
own units, by horizon. Report daily differences and their equally weighted
mean. Resample consecutive blocks of days with replacement, truncated to
the original length; retain paired errors. Report percentile intervals at
all three block sizes. A win requires **all** upper endpoints below the
negative practical threshold, adequate complete days and the entire frozen
window. Other contrasts are exploratory. Never pool feeds or infer that a
short recording establishes improvement. Report missingness, time and
memory separately from point error.

## Pilot: what happens if we ask five readings ahead?

The [original replay](replication-pilot.json) of the 600 minutes reproduces
all three short-horizon scorecard counts and errors. Residual SGD lost to
the last reading on **all six** comparisons. Positive Δ means higher MAE.
These are paired observations within a short recording, not independent
days. The recording is too short for the seasonal comparison or an interval.

| Feed | Readings ahead | Pairs | Last | EWMA | Level SGD | Residual SGD | Δ residual |
|---|---:|---:|---:|---:|---:|---:|---:|
| Weather (°C) | 3 | 74 | 0.1770 | 0.1889 | 2.1489 | 0.1917 | +0.0147 |
| Weather (°C) | 5 | 68 | 0.2191 | 0.2314 | 2.3211 | 0.2499 | +0.0308 |
| Traffic (vehicles/h) | 1 | 375 | 35.4240 | 49.9783 | 87.9653 | 35.7555 | +0.3315 |
| Traffic (vehicles/h) | 5 | 361 | 72.5319 | 75.1814 | 102.1273 | 74.4646 | +1.9327 |
| Bikes | 1 | 578 | 0.3841 | 0.8547 | 20.7871 | 0.4248 | +0.0407 |
| Bikes | 5 | 566 | 1.2085 | 1.4412 | 21.2825 | 1.3112 | +0.1027 |

Level SGD starts at zero. After twelve updates the intercept can still
be far from the level of a fleet of a thousand bikes. On just the **67**
traffic transitions five readings ahead, the sign flipped (−1.8881
vehicles/h); this is descriptive and below the practical threshold.
Of 1,400 slots, 19 were missed and 299 polls yielded no accepted reading.
Median replay work, including Python and both Rust updates, was 6–7 µs
per accepted reading; process peak RSS was 63.4 MiB. Per-feed p99 and
per-day denominators are in the JSON. RSS includes imports and the recording.

### Does 15.3 to 15.6 count as a change of 0.3 degrees?

Yes, in either direction. But `15.6 - 15.3` gives `0.29999999999999893`
in binary64. The [first checked replay](capture/replay.json) missed two
such transitions: minute 57 was still in warm-up and minute 333 was scored.
The [corrected replay](capture/replay-72d8c14.json) compares the decimal
readings for subgroup assignment, checked independently with integer tenths.
It keeps the recorder's floating-point inputs for fitting and prediction.

| Weather horizon | Transition count, before → after | Residual − last MAE on transitions (°C), before → after |
|---|---:|---:|
| 3 readings | 5 → 6 | +0.02441 → +0.01567 |
| 5 readings | 4 → 5 | +0.05514 → +0.03875 |

All six overall scores, daily errors, clock digests and model checks match
exactly. Only the weather subgroup summaries and timings changed. Try
**Transitions** in the [paired replay](./#replication-panel). The correction
at `72d8c14` precedes the frozen study start; the split, threshold and
decision rule in the original plan are unchanged.

## Fresh pilot: which signs repeated on 16 December?

The 140-minute run started with **fresh models** at 07:54 UTC on
16 December, after the first pilot had finished. The source times do not
overlap. **Three of six** residual-minus-last differences changed sign.
Neither pilot covers a complete day. The targets overlap across horizons
and neither a confidence interval nor a seasonal comparison is available.

| Feed | Readings ahead | Pairs | Last | EWMA | Level SGD | Residual SGD | Δ residual |
|---|---:|---:|---:|---:|---:|---:|---:|
| Weather (°C) | 3 | 7 | 0.3571 | 0.6836 | 3.5122 | 0.1650 | −0.1921 |
| Weather (°C) | 5 | 3 | 0.7000 | 0.9935 | 3.7684 | 0.2921 | −0.4079 |
| Traffic (vehicles/h) | 1 | 77 | 54.7013 | 61.3580 | 137.9349 | 55.7319 | +1.0306 |
| Traffic (vehicles/h) | 5 | 65 | 92.3077 | 79.1372 | 145.3100 | 92.9400 | +0.6323 |
| Bikes | 1 | 127 | 1.1181 | 2.6297 | 61.4956 | 1.2026 | +0.0845 |
| Bikes | 5 | 119 | 3.5126 | 4.9549 | 63.8522 | 3.4642 | −0.0484 |

* **Traffic:** try [five readings ahead after a transition](./?pilot=3f397ce9f6da978f0c94f008fe3ba1109ccfd8646fb28ed52b19bea351b14e52&revision=b7d130345bb0a66a628c45802e8b24f2cfaeeda6&feed=traffic&horizon=5&group=transitions#replication-panel).
  Residual SGD had lower MAE on transitions in both runs (−1.8881 on 67
  targets, −10.3883 on 26). It lost on smaller changes in both (+2.8035
  on 294, +7.9794 on 39). Weight the second pair by **26 and 39**, not
  equally, to recover +0.6323 overall. The weighted mean beat both methods
  in the second run. These are descriptive subgroups.
* **Weather:** temperatures fell from 12.2 to 8.8 °C. All three five-step
  targets were lower than their last reading, and **none** was issued at
  a transition. The tiny score cannot test an advantage during jumps.
* **Bikes:** the five-step difference is smaller in magnitude than the
  frozen practical threshold of 0.05 bikes. The one-step difference went
  the other way.

All **327** planned polls were attempted. Weather had one network failure
and 22 duplicates; traffic had two failures and 47 duplicates. A 242-second
traffic source gap discarded one short and five long issues. Bikes accepted
all 140 readings. Median fetch times were 764, 141 and 1,256 ms respectively;
the recorder peaked at 20.3 MiB at polls. Median replay work took 16–18 µs
per accepted reading per horizon, with p99 from 20 to 707 µs and process
peak 136.7 MiB including the reference libraries.

[Raw events](pilot-2026-12-16/events.jsonl) · [Manifest](pilot-2026-12-16/manifest.json) ·
[Recorder](pilot-2026-12-16/report.json) · [Calendar](pilot-2026-12-16/calendar.json) ·
[Paired results](pilot-2026-12-16/replay.json) · [Provider credits and terms](README.md#source-credits-and-transformations)

The debug recorder and calendar worker `bfc5d1e` had SHA-256
`999e8aa31453068a064c68e5ab09ba469cc244099101b7b23a6ee726e40a9125`.
The release binding and replay at `b7d1303` matched all **255** original
short-horizon predictions and all six calendar cells. Across **484**
answered questions including warm-up, neither SGD control differed from
its scikit-learn counterpart by more than `1.14e-13`. The two pilots
are kept separate from each other and from the evaluation.

### Reproduce offline

From a clean checkout with a Python 3.12 virtual environment, install the
benchmark pins, the optional River check and this checkout's bindings:

```sh
python -m pip install -r benchmarks/requirements.txt river==0.27.0 maturin
maturin develop --release --locked
python benchmarks/test_replication.py
python benchmarks/replication.py docs/streams/capture --check-sgd --output target/pilot.json --pairs target/pairs.jsonl
fresh=docs/streams/pilot-2026-12-16
cargo xtask streams calendar "$fresh" --output target/dec16-calendar.json
python benchmarks/replication.py "$fresh" --calendar target/dec16-calendar.json \
  --check-sgd --output target/dec16-replay.json --pairs target/dec16-pairs.jsonl
```

The script checks the SHA-256 and poll slots of each input, reuses
accepted observations and checks each horizon's issue/answer order against
River `simulate_qa`. The restart test delivers the second label first.
`--pairs` includes warm-up answers (`ready=false`), timestamps, past-only
features, predictions and errors. Choose fresh output paths for every run.
The report identifies the replay code, loaded native extension, versions,
raw recordings and protocol by their hashes or version numbers.

`--check-sgd` fits two additional scikit-learn regressors in River's event
order. At each question it checks the **stored** level and residual predictions;
only at the answer may the controls update. In a [rerun of the original pilot](capture/replay.json)
with scikit-learn 1.10.0, the largest absolute gap across 2,108 answered
questions (including warm-up) was `2.28e-13` or less. The comparison uses
the same features, with an absolute tolerance of `1e-9`. Its cost is outside
the replay timer but included in process memory.

Separately, all 1,082 original short-horizon issues matched the recorder,
even those whose answers never arrived. This check applies to the first
file only: the recorder starts over in each new file while the study keeps
learning across files. The [Rust calendar](capture/calendar.json) verifies
each local recorder. `cargo xtask streams verify` recomputes the archived
calendars, compares scored cohorts at both horizons and rechecks the original
MAEs. The Python tests check the additional losses and subgroups.

The [interrupted pilot on 16 December](pilot-2026-12-16/interrupted/README.md)
had 14 polls in six complete minutes. No feed finished warm-up. Keep its
prefix for debugging, outside the score tables.

For a new series use [one recorder](README.md#run-fresh-experiments)
with `--minutes 1440` in a fresh directory each UTC day. Pass completed
capture directories in chronological order, including the follow-up
day. Use `--evaluation --calendar target/calendar.json` for the frozen
calendar, giving the Rust and Python commands the same ordered directories.
The evaluation command checks the protocol bytes frozen at `49941c1`.
A changed threshold, wrong start, overlap or incomplete window cannot
produce a positive claim under this protocol.
Daily `missed` counts scheduled slots the recorder skipped; `outside_recordings`
counts slots with no recorder, including whole missing days. The development
table gives coverage and scored counts but contributes no losses to the
held-out mean. A development day with no polls at all or absent follow-up
leaves the window incomplete. A laptop waking up a day late cannot create
an extra scheduled day. Keep
the original raw files with their checksums and [provider credits](README.md#source-credits-and-transformations).

For example, put each day's capture in its own `YYYY-MM-DD` directory
under `target/study` with no other files at that level. For the initial
window use 17 December 2026 through 14 January 2027 inclusive (the last
day is follow-up). Extend by seven directories at a time if needed.

```sh
cargo xtask streams calendar target/study/????-??-?? --output target/study-calendar.json
python benchmarks/replication.py target/study/????-??-?? --evaluation \
  --calendar target/study-calendar.json --output target/study-summary.json \
  --pairs target/study-pairs.jsonl
```

Only `daily` contributes to evaluation. `outside_evaluation` provides
clock digests and persistence controls for development, follow-up and
any extra days collected for other feeds. The audit covers these dates
too. An altered development cohort aborts both outputs, even if every
held-out timestamp agrees.

### Are both implementations scoring the same questions?

```sh
cargo xtask streams calendar docs/streams/capture --output target/calendar.json
python benchmarks/replication.py docs/streams/capture --calendar target/calendar.json --output target/checked.json
```

The [Rust calendar](README.md#which-day-gets-the-answer) independently
indexes the target within each contiguous source run. Python uses a queue.
Both assign an issue to its UTC date, even across a file boundary. Compare
the input manifests, attempted and rejected polls, completeness, issues
lost to gaps, nonpositive leads, pending questions, warm-up, scored counts,
later-day receipts, repeat-last MAE and SHA-256 of the ordered triples of
millisecond clocks. A discrepancy stops publication of the score summary. All twelve
historical feed × date × horizon cells matched. On 14 December three of
15 scored short weather questions and five of 13 longer ones received
their answers **the next day**. Resetting at midnight changes this cohort.

### Rehearse a whole study without a network

```sh
cargo build --release --locked -p sklearn-bench --bin sklearn-bench
python benchmarks/test_replication_calendar.py
```

The [integration test](../../benchmarks/test_replication_calendar.py)
creates 36 artificial daily recordings in temporary storage. Each day's
level is constant, so a local recorder predicts zero change. Across a
midnight jump of one unit exactly the last *h* issues of a continuous
day miss by one at horizon *h*. The test checks that identity, seasonal
predictions and all **216** feed × day × horizon cells against the Rust
calendar. One repeated source tick is ignored at a join. Three days of
failed bike polls extend just that feed to 21 evaluation days, of which
18 count. This checks the protocol, not whether any feed is predictable.
