# Does predicting a change beat repeating the last reading?

[Run it in Rust](#replay-the-decision-in-rust) · [Frozen split and thresholds](replication.json) · [Source credits, clocks and terms](README.md#source-credits-and-transformations)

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

## Replay the decision in Rust

Start with the 600-minute pilot. Before you look at the results, guess
which method will handle a five-tick delay better: predict a change or
repeat the last reading? Run each pilot separately. The two recordings
on 16 December overlap.

```sh
cargo xtask streams decisions
cargo xtask streams decisions docs/streams/pilot-2026-12-16
cargo xtask streams decisions docs/streams/pilot-2026-12-16-long
```

The first command answers **2,108** questions: 86 during warm-up and
2,022 scored. For weather three ticks ahead, 14 answers arrive for
forecasts issued before the model had 12 updates. They train the model.
The remaining 74 count toward MAE. Predicting a change adds **0.0147 °C**
of error on average. All six rows favor the last reading in this pilot.
A pilot gives no study decision.

Now try a signal that **can** be learned. The commands below generate
temporary recordings locally. No download, Python environment or running
recorder is needed.

```sh
cargo xtask streams decisions --weather-control 384
cargo xtask streams decisions --weather-control 383
cargo xtask streams decisions --rehearsal --output target/rehearsal.json
```

The [weather control](#can-one-missed-poll-change-the-decision-without-changing-a-forecast)
alternates between 15.3 and 15.6 °C. Both runs use the same 493 readings
and answer the same 754 questions. Change a single failed request on
2 January into a skipped slot. Which column changes first?

| Attempts on 2 January | Ticks ahead | Complete / planned days | Mean daily Δ (°C) | Largest upper bound (°C) | Decision |
|---:|---:|---:|---:|---:|---|
| 384 | 3 | 12 / 14 | −0.200322 | −0.182774 | Win |
| 384 | 5 | 12 / 14 | −0.180684 | −0.162810 | Win |
| 383 | 3 | 11 / 21 | −0.202922 | — | Incomplete |
| 383 | 5 | 11 / 21 | −0.183299 | — | Incomplete |

The day still supplies the same 14 and 12 scored answers, but 383/480
falls below 80%. Losing that day makes the mean look **better** while
leaving too few days to decide. The requested window grows by seven
days. The former follow-up day moves inside it, so the first table now
counts 210 rather than 196 scored three-tick forecasts. The all-period
total stays fixed. [Lean's `Streaming.coverage_cliff`](../../proofs/Streaming.lean)
shows exactly when one attempt makes that difference: 11 other complete
days, 384 attempts and at least 12 scored answers at each horizon.

In contrast, the [36-day rehearsal](#rehearse-a-whole-study-without-a-network)
has enough evidence for six **no win** results. One repeated traffic
tick is ignored. Only bikes need an extra week: 18 of 21 days qualify,
compared with 14 of 14 for the other feeds. Neither exercise measures
predictability on live data.

**How to read the tables.** Warm-up and total answer counts cover all
periods. The first table weights each scored answer in the displayed
window equally, including answers on incomplete days. The second weights
each complete day equally. Negative Δ favors the residual model. The
[Rust resampler](../../benchmarks/src/streams/replay/calendar/decisions/blocks.rs)
uses 2,000 draws per block size and compares the unformatted upper
endpoints. A tie at the cutoff is a **no win**.

For completed study recordings, pass the directories in order:

```sh
cargo xtask streams decisions --evaluation target/study/????-??-?? --output target/decisions.json
```

Use a new output path. The JSON keeps the input digests, skipped and
failed polls, daily paired losses, clock digests, seasonal intersection,
transition groups and both interval ends. `outside_evaluation` keeps
development and follow-up counts out of the estimate. To compare against
an independent [answer log](#can-the-clocks-match-when-the-scores-are-wrong),
add `--check-pairs FILE` to the matching run. Rust checks one answer at
a time, including warm-up, and reports the count and SHA-256. A missing,
extra or different answer stops the run before it writes the report.

### Does saving one bike of error in twenty forecasts count as a win?

**No.** Suppose every evaluation day has 20 scored pairs. Repeating the
last reading misses by one bike once; the residual model is always right.
The paired MAE difference is −1/20 each day. Every resample must have
the same mean. The rule requires an upper bound **strictly below** −0.05.
At [`ede42f3c`](https://github.com/dmoliveira/scikit-learn-in-rust/tree/ede42f3c8693aae70a5a25efcb445054a35282fb),
averaging fourteen copies of −0.05 gave `−0.05000000000000001` on the
pinned environment. All three blocks incorrectly signalled a win.

Now change the first six days to 100 questions each, saving 13 bikes of
absolute error per day. What changes if the good days occur together?

| Synthetic bike example | Equal-day mean Δ | Upper bound, 1 day | 2 days | 4 days | Win? |
|---|---:|---:|---:|---:|---|
| Fourteen days at −1/20 | −0.050000 | −0.050000 | −0.050000 | −0.050000 | No |
| Six at −13/100, then eight at −1/20 | −0.084286 | −0.061429 | −0.055714 | −0.050000 | No |

Long blocks can miss all six good days. Pooling the 760 questions would
give −86/760, over-weighting the days with more answers. The primary
comparison gives every complete day one vote. It keeps incomplete dates
in the calendar, truncates the last sampled block to the window length,
then skips excluded dates and draws with no eligible dates.

The [replay](../../benchmarks/replication.py) uses the recorded binary64
absolute errors as inputs. It computes the primary daily differences,
resampled means and linear percentile interpolation as exact fractions.
Only the reported values are rounded to binary64. The decision compares
the reported upper bounds with the parsed threshold, with no tolerance.
The [offline tests](../../benchmarks/test_replication.py) check equality
and the adjacent gains for all three feeds, and compare the endpoints on a
21-day calendar with holes against independent decimal arithmetic.

With the default wheel and benchmark pins installed, run just the six
decision controls below. CI also runs the three pilot replays and
[answer checks](#can-the-clocks-match-when-the-scores-are-wrong) with River.

```sh
python benchmarks/test_replication.py ForecastDecisionTests
```

These are arithmetic controls. The [36-day rehearsal](#rehearse-a-whole-study-without-a-network)
at [`1562ee9d`](https://github.com/dmoliveira/scikit-learn-in-rust/tree/1562ee9d0f192b24e0c147348870ee2f26f7370c)
and `ede42f3c` produced byte-identical logs of 215,972 synthetic answered
questions. Twenty of 36 interval endpoints moved by at most `3.47e−18`;
all six decisions agreed. Neither example uses live study outcomes.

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
16 December. Its source times are disjoint from the 14–15 December run,
but overlap the [longer recording](#what-changed-over-ten-hours-on-16-december)
below. **Three of six** residual-minus-last differences changed sign from
14–15 December. The targets overlap across horizons and neither a confidence
interval nor a seasonal comparison is available.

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
its scikit-learn counterpart by more than `1.14e-13`.

## What changed over ten hours on 16 December?

From **06:41 to 16:40 UTC** the previously losing residual model had lower
MAE on both weather horizons. Repeating the last reading still beat it on
traffic and bikes at both horizons. Positive Δ means the model lost.

| Feed | Readings ahead | Pairs | Last | EWMA | Level SGD | Residual SGD | Δ residual |
|---|---:|---:|---:|---:|---:|---:|---:|
| Weather (°C) | 3 | 76 | 0.3211 | 0.5517 | 1.6210 | 0.2857 | −0.0354 |
| Weather (°C) | 5 | 68 | 0.5029 | 0.7260 | 1.6707 | 0.4396 | −0.0633 |
| Traffic (vehicles/h) | 1 | 348 | 81.5172 | 106.0848 | 203.4737 | 83.2925 | +1.7753 |
| Traffic (vehicles/h) | 5 | 320 | 155.4375 | 154.7588 | 237.5999 | 156.6498 | +1.2123 |
| Bikes | 1 | 587 | 1.0647 | 2.1847 | 20.4381 | 1.1455 | +0.0808 |
| Bikes | 5 | 579 | 3.0622 | 3.7633 | 21.6516 | 3.1474 | +0.0852 |

Try [traffic transitions five readings ahead](./?pilot=ad1570ac4d032a0ce9e7c62d143f5c9057de4b5c993053a733e8544874a1ccbe&revision=893cbf66aa39320fa968f757002dbcbed111ca18&feed=traffic&horizon=5&group=transitions#replication-panel).
The short recording suggested a large advantage (−10.3883 vehicles/h on
26 targets). In the longer one the sign reversed: **+0.4980 on 184**.
The smaller changes gave +2.1788 on 136. The weighted mean had the lowest
overall MAE at this horizon. These comparisons describe the recorded hours;
they cannot establish a benefit during transitions.

**Why not pool the December 16 scores?** The short recorder ran entirely
inside the longer window. Of its accepted readings, **23 of 24** weather
and **91 of 91** traffic measurements had identical source times and values
in the long recording. The bike polls sampled different source seconds in
the same hours. Learners started at different times and saw different gaps.
The [overlap test](../../benchmarks/test_replication.py) checks these counts
and rejects a combined replay. All three recordings precede the frozen
start, contribute zero evaluation days and have no seasonal or interval estimate.

* All **1,400** polls were attempted. Weather had 5 network failures and
  96 duplicates, traffic 28 failures and 198 duplicates, bikes none. This
  left 99, 374 and 600 accepted readings. Four one-step traffic targets
  were measured too early to give warning. Gaps discarded 6 and 10 weather
  issues and 9 and 36 traffic issues at the two respective horizons.
* Median fetch times were 902, 658 and 1,284 ms. The recorder peaked at
  14.7 MiB at polls. Replay medians were 11–14 µs per reading per horizon;
  p99 ranged from 18 to 101 µs. Replay process peak was 155.9 MiB including
  imports, the reference controls and the recording.
* The release recorder at `1268d66` had SHA-256
  `43335691fbf864210a6df4a3a3751cfe4e9a6aaacd99236274bb6075358f1e9e`.
  The calendar worker at `893cbf6` had SHA-256
  `61687352cd990386851367d22514a8417ed22fd629c08d40eed6bb9cafca11ac`.
  The release replay at `893cbf6` reproduced all **1,073** original issues.
  The Rust and River-ordered controls agreed across **2,064** answers
  including warm-up (maximum absolute prediction gap `4.55e-13`).
  **1,978** answers were scored. The six calendar cells matched exactly.

[Raw events](pilot-2026-12-16-long/events.jsonl) · [Manifest](pilot-2026-12-16-long/manifest.json) ·
[Recorder](pilot-2026-12-16-long/report.json) · [Calendar](pilot-2026-12-16-long/calendar.json) ·
[Paired results](pilot-2026-12-16-long/replay.json) · [Provider credits and terms](README.md#source-credits-and-transformations)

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
long=docs/streams/pilot-2026-12-16-long
cargo xtask streams calendar "$long" --output target/long-calendar.json
python benchmarks/replication.py "$long" --calendar target/long-calendar.json \
  --check-sgd --output target/long-replay.json --pairs target/long-pairs.jsonl
cargo xtask streams verify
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
calendars and compares scored cohorts at both horizons. Its
[independent loss check](../../benchmarks/src/streams/replay/calendar/pilot.rs)
indexes each target within its run of continuous readings, rather than using
the Python queue. It rebuilds the four predictions and checks overall, daily,
transition and smaller-change MAEs and paired differences within `1e-9`.
Changing a forecast error and its paired difference together must fail even
if the timestamps and counts still agree. The Python tests also check both
SGD fits against scikit-learn in River order.

The [interrupted pilot on 16 December](pilot-2026-12-16/interrupted/README.md)
had 14 polls in six complete minutes. No feed finished warm-up. Keep its
prefix for debugging, outside the score tables.

For a new series use [one recorder](README.md#how-do-i-record-a-utc-day)
with `--utc-day YYYY-MM-DD` in a fresh directory each UTC day. Pass completed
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
python benchmarks/check_replication.py target/study/????-??-?? \
  --calendar target/study-calendar.json --summary target/study-summary.json \
  --pairs target/study-pairs.jsonl
```

Only `daily` contributes to evaluation. `outside_evaluation` provides
clock digests and persistence controls for development, follow-up and
any extra days collected for other feeds. The audit covers these dates
too. An altered development cohort aborts both outputs, even if every
held-out timestamp agrees.

### Can the clocks match when the scores are wrong?

**Yes.** In the synthetic rehearsal, raise the five-step traffic residual model's
31 December MAE and its difference from persistence by one vehicle/h.
All 1,440 forecasts still have the same issue and receipt times. All
216 calendar cells still agree. Which file tells you the error is wrong?

The answer log records what each model predicted **before** the target
arrived. Check its count and SHA-256 in the summary's `pair_log`. A
checksum alone cannot detect a mistake made while generating the file.
The [independent checker](../../benchmarks/check_replication.py) uses
only Python 3.12 and NumPy 2.3.5. It reads the raw recordings and a
fresh Rust calendar. It counts attempted polls by scheduled date,
including failed requests, and checks for skipped slots and repeated
readings at file boundaries. It indexes each target within the same
continuous run as its question. The checker starts both regressions at
zero and updates them using scalar arithmetic, checking even the warm-up
answers. It keeps the fitted weights across source gaps but resets the
change feature and the exponentially weighted mean.

Try it on the short December 16 pilot after running the
[replay commands](#reproduce-offline) above:

```sh
python benchmarks/check_replication.py docs/streams/pilot-2026-12-16 \
  --calendar target/dec16-calendar.json --summary target/dec16-replay.json \
  --pairs target/dec16-pairs.jsonl
```

Expect **86 warm-up + 398 scored answers**. Use fresh outputs for this
check: the original pilot summaries predate `pair_log`. The checker
requires exact agreement on each saved prediction, error, timestamp,
feature and subgroup flag. It checks descriptive means and differences
within `1e-9` absolute error. For evaluation it reconstructs the stopping
week per feed, averages exact fractions by issue day, draws calendar
slices with PCG64 and uses inclusive 40-quantiles for the interval ends.
The primary daily differences, reported bounds and decisions must match
exactly. Timing and memory are measurements, not replay targets.

At [`30b21673`](https://github.com/dmoliveira/scikit-learn-in-rust/tree/30b21673aaa20754a0d8e796cd742801c35bcc9d),
the [36-day rehearsal](#rehearse-a-whole-study-without-a-network)
produced the same 104,923,938 answer bytes as before adding the log
digest: 86 warm-up and 215,886 scored answers across **all** periods,
including development. SHA-256:
`022f6ad5295fdbe73fae27ffabe784cb87f76afa50d3b657995ae53a681c55c0`.
The checker reproduced all 36 interval endpoints and six negative
decisions. The tests reject a changed daily loss, a different seasonal
score and a warm-up forecast moved to the next representable number,
even with its error and digest updated.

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

### Can one missed poll change the decision without changing a forecast?

Yes. Try the [two Rust commands](#replay-the-decision-in-rust) above.
For an independent check, use the [reference environment](#reproduce-offline)
and `sklearn-bench` from the previous step to run the
[weather control](../../benchmarks/test_replication_coverage.py):

```sh
python benchmarks/test_replication_coverage.py
```

Each of 29 artificial days starts with 17 readings alternating between
15.3 and 15.6 °C, six minutes apart. Each file holds at most three
readings, so a recorder starting fresh in each file never learns. The
continuous replay answers 14 questions per day at three ticks and 12 at
five. Both horizons are odd: repeating the last reading misses by 0.3 °C,
while yesterday's reading at the target time is exact during evaluation.

Now remove **one failed request** at 19:09 UTC on January 2. A failure
counts as an attempt; a missed slot does not. Neither supplies a reading.

| January 2 attempts | Complete evaluation days | Evaluation window | Result against repeat-last |
| --- | ---: | --- | --- |
| 384 / 480 (80%) | 12 | 14 days | Both horizons pass |
| 383 / 480 | 11 | 21 days requested | No intervals yet |

Both runs produce identical answer logs: 26 warm-up and 728 scored answers
across all periods. In the first run the largest upper bounds across the
three block lengths are −0.18277 and −0.16281 °C, both below −0.02 °C.
In the second, January 14 moves from follow-up into the extended evaluation
window. Its own 383 attempts fall short. Even a favorable mean cannot
replace the missing coverage. These are synthetic checks of the decision
rule, not evidence of a forecasting gain on real weather.
