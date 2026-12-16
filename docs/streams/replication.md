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
* Flag a transition when the absolute last observed change meets the frozen
  threshold, using zero on resets. This subgroup is descriptive.

Primary contrast: current residual SGD minus persistence MAE, in each feed's
own units, by horizon. Report daily differences and their equally weighted
mean. Resample consecutive blocks of days with replacement, truncated to
the original length; retain paired errors. Report percentile intervals at
all three block sizes. A win requires **all** upper endpoints below the
negative practical threshold, adequate complete days and the entire frozen
window. Other contrasts are exploratory. Never pool feeds or infer that a
short recording establishes improvement. Report missingness, time and
memory separately from point error.
