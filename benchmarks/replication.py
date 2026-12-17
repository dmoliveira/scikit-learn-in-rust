"""Replay the frozen delayed forecast study. No network access or model selection."""
import argparse
from bisect import bisect_right
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal
from fractions import Fraction
from hashlib import sha256
import importlib.metadata
import json
import math
from pathlib import Path
import resource
import struct
import subprocess
import sys
import tempfile
from time import perf_counter_ns

import numpy as np
from sklearn_rust import SGDRegressor
from sklearn_rust import _native

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "docs/streams/replication.json"
FROZEN_SHA256 = "08c6dc557bcb6b88765bdb6194df86815bf97ed757971b410bf07cdd71cab44f"
PROTOCOL_BYTES = PROTOCOL.read_bytes()
PLAN = json.loads(PROTOCOL_BYTES)
DAY = 86_400_000
START = int(datetime.fromisoformat(PLAN["start_utc"]).timestamp() * 1000)
METHODS = ("last", "ewma", "level", "residual")


def day(ms):
    return datetime.fromtimestamp(ms / 1000, timezone.utc).date().isoformat()


def questions(pairs):
    """River's progressive validator schedules each answer from its delay."""
    from river.stream import simulate_qa

    ordered = sorted(pairs, key=lambda p: p["issued_ms"])
    data = [({"issue": p["issued_ms"], "delay": p["available_ms"] - p["issued_ms"]},
             p["value"]) for p in ordered]
    for index, _, y in simulate_qa(data, moment="issue", delay="delay"):
        yield ordered[index], y


def check_sgd(pairs):
    """Check both Rust fits at issue time, on River's clock, including warm-up."""
    from sklearn.linear_model import SGDRegressor as Reference

    models = {k: Reference(loss="squared_error", learning_rate="constant", eta0=PLAN["step"],
                           penalty=None, shuffle=False, random_state=42) for k in ("level", "residual")}
    gaps = dict.fromkeys(models, 0.)
    updates = 0
    for pair, y in questions(pairs):
        x = [pair["features"]]
        last = pair["prediction"]["last"]
        if y is not None:
            models["level"].partial_fit(x, [y])
            models["residual"].partial_fit(x, [y - last])
            updates += 1
            continue
        if pair["ready"] != (updates >= PLAN["warmup_answers"]):
            raise ValueError("wrong number of available answers at issue")
        for name, model in models.items():
            estimate = float(model.predict(x)[0]) if updates else 0.
            if name == "residual":
                estimate += last
            gap = abs(estimate - pair["prediction"][name])
            if not gap <= 1e-9:
                raise ValueError(f"{name} prediction differs from scikit-learn at {pair['issued_ms']}")
            gaps[name] = max(gaps[name], gap)
    return dict(answered=updates, max_absolute_gap=gaps if updates else None)


@dataclass(frozen=True)
class Reading:
    measured: int
    received: int
    issued: int
    value: float
    # Each daily recorder starts a separate model; only its first file
    # shares an initial state with the continuous replay.
    recorded_online: float | None = None


class Delayed:
    """Save predictions at issue and train in availability order, not issue order."""

    def __init__(self):
        settings = dict(learning_rate="constant", eta0=PLAN["step"], penalty=None,
                        shuffle=False, random_state=42)
        self.level, self.residual = SGDRegressor(**settings), SGDRegressor(**settings)
        self.pending = {}
        self.updates = 0
        self.events = []

    def issue(self, row, features, mean, seasonal, transition):
        if row.issued in self.pending:
            raise ValueError("duplicate issue")
        level, residual = 0., row.value
        if self.updates:
            level = float(self.level.predict([features])[0])
            residual += float(self.residual.predict([features])[0])
        self.pending[row.issued] = dict(
            measured_ms=row.measured, issued_ms=row.issued, features=features,
            transition=transition, ready=self.updates >= PLAN["warmup_answers"],
            prediction=dict(last=row.value, ewma=mean, level=level,
                            residual=residual, seasonal=seasonal))
        self.events.append(("question", row.issued))
        return residual

    def answer(self, issued, target):
        if not issued < target.measured <= target.received:
            raise ValueError("nonpositive lead or premature label")
        pair = self.pending.pop(issued)
        pair["absolute_error"] = {name: abs(value - target.value) for name, value in
                                  pair["prediction"].items() if value is not None}
        pair.update(target_ms=target.measured, available_ms=target.received, value=target.value)
        self.events.append(("answer", issued))
        self.level.partial_fit([pair["features"]], [target.value])
        self.residual.partial_fit([pair["features"]], [target.value - pair["prediction"]["last"]])
        self.updates += 1
        return pair

    def check_order(self, pairs):
        expected = [("question" if y is None else "answer", p["issued_ms"])
                    for p, y in questions(pairs)]
        answered = {p["issued_ms"] for p in pairs}
        if expected != [event for event in self.events if event[1] in answered]:
            raise ValueError("label schedule disagrees with River")


def replay(feed, horizon, readings):
    config = PLAN["feeds"][feed]
    threshold = Decimal(str(config["transition"]))
    learner, queue, counts = Delayed(), deque(), Counter()
    times, pairs, elapsed = [], [], []
    previous, mean = None, 0.
    for row in readings:
        start = perf_counter_ns()
        gap = row.measured - previous.measured if previous else None
        if gap is not None and (gap > 1000 * config["gap_s"] or (feed == "weather" and gap != 360000)):
            counts["discarded"] += len(queue)
            counts["gaps"] += 1
            learner.pending.clear()
            queue.clear()
            previous = None
        if len(queue) == horizon:
            issue = queue.popleft()
            if row.measured > issue:
                pairs.append(learner.answer(issue, row))
            else:
                del learner.pending[issue]
                counts["nonpositive_lead"] += 1
        change = row.value - previous.value if previous else 0.
        alpha = PLAN["ewma_weight"]
        mean = (1 - alpha) * mean + alpha * row.value if previous else row.value
        features = [max(-1., min(1., v / s)) for v, s in zip((row.value, change), config["scales"])]
        wanted = row.measured - 1000 * (PLAN["season_seconds"] - horizon * (360 if feed == "weather" else 60))
        i = bisect_right(times, wanted) - 1
        seasonal = readings[i].value if i >= 0 and wanted - times[i] <= 1000 * config["gap_s"] else None
        # Compare the recorded decimal levels, not their rounded binary
        # difference: 15.6 - 15.3 is just below 0.3 in binary64. Keep the
        # model's inputs identical to the original recorder.
        transition = previous is not None and abs(
            Decimal(str(row.value)) - Decimal(str(previous.value))) >= threshold
        predicted = learner.issue(row, features, mean, seasonal, transition)
        queue.append(row.issued)
        times.append(row.measured)
        previous = row
        elapsed.append(perf_counter_ns() - start)
        if row.recorded_online is not None and horizon == config["horizons"][0]:
            if not math.isclose(predicted, row.recorded_online, rel_tol=0., abs_tol=1e-9):
                raise ValueError(f"online forecast differs from recorder for {feed} at {row.issued}")
            counts["checked_online"] += 1
    learner.check_order(pairs)
    counts["pending"] = len(queue)
    counts["warmup"] = sum(not p["ready"] for p in pairs)
    counts["scored"] = len(pairs) - counts["warmup"]
    if sum(counts[k] for k in ("pending", "warmup", "scored", "discarded", "nonpositive_lead")) != len(readings):
        raise ValueError("lost issue")
    latency = np.percentile(elapsed, [50, 99]).tolist() if elapsed else []
    return pairs, counts, latency


def captures(paths):
    """Require distinct, ordered, digest-verified captures. Retain every poll in the denominator."""
    readings = defaultdict(list)
    polls, reports, manifests = Counter(), defaultdict(Counter), []
    last_end = last_minute = last_weather = -1
    for path in paths:
        meta = json.loads((path / "manifest.json").read_bytes())
        raw = (path / "events.jsonl").read_bytes()
        if meta["version"] != 1 or meta["sha256"] != sha256(raw).hexdigest() or meta["polls"] != len(raw.splitlines()):
            raise ValueError(f"invalid capture digest or poll count: {path}")
        start, end, minutes = meta["start_ms"], meta["end_ms"], meta["minutes"]
        if not (1 <= minutes <= 1440 and 1_500_000_000_000 <= start <= end < 4_102_444_800_000
                and end - start >= (minutes - 1) * 59_900 and meta["polls"] > 0):
            raise ValueError("invalid capture duration or empty recording")
        if start <= last_end or start // 60_000 <= last_minute or start // 180_000 <= last_weather:
            raise ValueError("overlapping or unordered captures")
        last_end = end
        last_minute = start // 60_000 + minutes - 1
        last_weather = start // 180_000 + (minutes - 1) // 3
        manifests.append({k: meta[k] for k in ("start_ms", "end_ms", "minutes", "sha256", "polls")})
        attempted = Counter()
        prior_slot, prior_clock = (-1, -1), start
        own_ticks = {}
        for line in raw.splitlines():
            event = json.loads(line)
            feed, minute = event["feed"], event["minute"]
            cfg = PLAN["feeds"][feed]
            slot = minute, ("weather", "traffic", "bikes").index(feed)
            if not 0 <= minute < minutes or minute % cfg["poll_minutes"] or slot <= prior_slot:
                raise ValueError("invalid poll slot")
            prior_slot = slot
            attempted[feed] += 1
            scheduled = start + 60000 * minute
            if (not prior_clock <= event["received_ms"] <= end
                    or event["received_ms"] // 60_000 < scheduled // 60_000):
                raise ValueError("receipt outside scheduled capture")
            prior_clock = event["received_ms"]
            polls[feed, day(scheduled)] += 1
            result = event["reading"]
            if not event["forecast"]:
                reports[feed][result.get("Err", "rejected")] += 1
                continue
            value = result["Ok"]
            row = Reading(value["event_s"] * 1000, event["received_ms"],
                          event["forecast"]["issued_ms"], value["value"],
                          event["forecast"]["online"] if len(manifests) == 1 else None)
            if not row.measured <= row.received <= row.issued <= end or not math.isfinite(row.value):
                raise ValueError("inconsistent observation")
            prior_clock = row.issued
            if feed in own_ticks and row.measured <= own_ticks[feed]:
                raise ValueError("non-increasing accepted time inside a capture")
            own_ticks[feed] = row.measured
            if readings[feed]:
                prev = readings[feed][-1]
                # A new daily recorder can accept the previous day's final source tick.
                if row.measured <= prev.measured:
                    reports[feed]["repeat_across_captures"] += 1
                    continue
                if row.received <= prev.issued:
                    raise ValueError("overlapping issue and next receipt")
            readings[feed].append(row)
        for feed, cfg in PLAN["feeds"].items():
            due = (meta["minutes"] - 1) // cfg["poll_minutes"] + 1
            reports[feed]["missed"] += due - attempted[feed]
    return readings, polls, reports, manifests


def errors(pairs, methods=METHODS):
    if not pairs:
        return {"n": 0}
    losses = np.asarray([[p["absolute_error"][m] for m in methods] for p in pairs])
    return dict(n=len(pairs), mae=dict(zip(methods, losses.mean(axis=0).tolist())),
                paired_minus_last=dict(zip(methods[1:], (losses[:, 1:] - losses[:, :1]).mean(axis=0).tolist())))


def primary_delta(pairs):
    """Keep the mean difference exact for the recorded binary64 losses."""
    # Group by power-of-two denominator to avoid a Fraction per observation.
    totals = Counter()
    for p in pairs:
        loss = p["absolute_error"]
        residual, rd = loss["residual"].as_integer_ratio()
        last, ld = loss["last"].as_integer_ratio()
        totals[rd] += residual
        totals[ld] -= last
    return sum(Fraction(num, den) for den, num in totals.items()) / len(pairs)


def intervals(differences):
    """Moving blocks on the calendar; keep excluded dates in their original slots."""
    cfg = PLAN["bootstrap"]
    rng = np.random.default_rng(cfg["seed"])
    days = [None if x is None or math.isnan(x) else Fraction(x) for x in differences]
    valid = [x for x in days if x is not None]
    if len(valid) < PLAN["minimum_days"]:
        return {}
    # Reduce each draw in integer units. Even np.nanmean([-0.05] * 14)
    # can slip below -0.05, turning an exact tie into a declared win.
    scale = math.lcm(*(x.denominator for x in valid))
    values = [None if x is None else x.numerator * (scale // x.denominator) for x in days]
    n = len(values)
    tail = (1 - Fraction(str(cfg["confidence"]))) / 2

    def percentile(sorted_means, q):
        pos = (len(sorted_means) - 1) * q
        lower = sorted_means[math.floor(pos)]
        upper = sorted_means[math.ceil(pos)]
        return float(lower + (pos % 1) * (upper - lower))

    bounds = {}
    for block in cfg["block_days"]:
        starts = rng.integers(n - block + 1, size=(cfg["replicates"], math.ceil(n / block)))
        idx = (starts[:, :, None] + np.arange(block)).reshape(cfg["replicates"], -1)[:, :n]
        samples = []
        for draw in idx.tolist():
            included = [values[j] for j in draw if values[j] is not None]
            if included:
                samples.append(Fraction(sum(included), len(included) * scale))
        if not samples:
            return {}
        samples.sort()
        bounds[str(block)] = [percentile(samples, tail), percentile(samples, 1 - tail)]
    return bounds


def cohort(rows):
    """Bind the exact questions to the Rust calendar, independently of their scores."""
    clocks = sha256()
    cross = 0
    for p in sorted(rows, key=lambda row: row["issued_ms"]):
        clocks.update(struct.pack("<qqq", p["issued_ms"], p["target_ms"], p["available_ms"]))
        cross += p["issued_ms"] // DAY != p["available_ms"] // DAY
    return dict(scored_clocks_sha256=clocks.hexdigest() if rows else None,
                scored_received_later_day=cross)


def check_calendar(report, audit):
    manifests = report["captures"]
    if (audit["warmup_answers"] != PLAN["warmup_answers"]
            or audit["minimum_scored_per_horizon"] != PLAN["warmup_answers"]
            or audit["minimum_poll_fraction"] != PLAN["minimum_day_fraction"]):
        raise ValueError("Rust calendar eligibility rules differ from the frozen protocol")
    if len(manifests) != len(audit["captures"]) or any(
            any(meta[k] != saved[k] for k in meta)
            for meta, saved in zip(manifests, audit["captures"])):
        raise ValueError("Rust calendar covers different captures")
    observed_dates = set(recorded_dates(manifests))
    checked = 0
    for feed, run in report["feeds"].items():
        days = audit["feeds"][feed]["days"]
        if (set(days) != observed_dates
                or audit["feeds"][feed]["unit"] != run["unit"]
                or sum(d["accepted"] for d in days.values()) != run["accepted"]
                or sum(d["skipped"] for d in days.values()) != run["missing"]["missed"]
                or sum(d["rejected"] for d in days.values())
                != sum(run["missing"].get(k, 0) for k in ("network", "invalid", "rejected"))
                or sum(d["repeated_at_join"] for d in days.values())
                != run["missing"].get("repeat_across_captures", 0)):
            raise ValueError(f"Rust calendar disagrees with {feed} totals")
        for horizon, scores in run["horizons"].items():
            totals = Counter()
            for date, daily in (scores["daily"] | scores["outside_evaluation"]).items():
                if date not in days and not daily["planned"] and not daily["n"]:
                    # An evaluation summary may include as-yet unrecorded dates.
                    continue
                observed = days[date]
                reference = observed["by_issue_horizon"][str(horizon)]
                for key in ("issued", "discarded_at_gap", "nonpositive_lead", "pending", "warmup", "scored"):
                    totals[key] += reference[key]
                if (observed["attempted"] != daily["polls"]
                        or observed["planned"] != daily["planned"]
                        or observed["meets_daily_minima"] != daily["complete"]
                        or reference["scored"] != daily["n"]
                        or any(reference[k] != daily[k] for k in (
                            "scored_clocks_sha256", "scored_received_later_day"))
                        or daily["n"] and not math.isclose(
                            daily["mae"]["last"], reference["persistence_mae"], abs_tol=1e-12, rel_tol=1e-12)):
                    raise ValueError(f"Rust calendar disagrees with {feed} horizon {horizon} on {date}")
                checked += 1
            counts = scores["issues_all_periods"]
            for key, total in totals.items():
                expected = run["accepted"] if key == "issued" else counts.get(
                    "discarded" if key == "discarded_at_gap" else key, 0)
                if total != expected:
                    raise ValueError(f"Rust calendar disagrees with {feed} horizon {horizon}: {key}")
    return checked


def scheduled_end(meta):
    # A recorder can wake up late. Wall-clock end does not create a poll.
    return (meta["start_ms"] // 60_000 + meta["minutes"]) * 60_000


def recorded_dates(manifests):
    first = manifests[0]["start_ms"] // DAY
    final = manifests[-1]
    last = max(final["end_ms"], scheduled_end(final) - 1) // DAY
    return [day(i * DAY) for i in range(first, last+1)]


def summarize(feed, by_horizon, polls, manifests, pilot):
    cfg = PLAN["feeds"][feed]
    start = START + PLAN["development_days"] * DAY
    duration = PLAN["evaluation_days"]
    planned = Counter()
    for meta in manifests:
        for minute in range(0, meta["minutes"], cfg["poll_minutes"]):
            planned[day(meta["start_ms"] + minute * 60_000)] += 1
    per_day = 1440 // cfg["poll_minutes"]
    until = scheduled_end(manifests[-1])
    days = defaultdict(lambda: defaultdict(list))
    for horizon, (pairs, _, _) in by_horizon.items():
        for p in pairs:
            if p["ready"]:
                days[day(p["issued_ms"])][horizon].append(p)

    def complete(d):
        return (polls[feed, d] >= PLAN["minimum_day_fraction"] * per_day
                and all(len(days[d][h]) >= PLAN["warmup_answers"] for h in by_horizon))

    def coverage(d):
        return dict(planned=planned[d], polls=polls[feed, d],
                    missed=planned[d] - polls[feed, d], outside_recordings=per_day - planned[d],
                    complete=complete(d))

    def calendar():
        return [day(start + i * DAY) for i in range(duration)]

    recorded = recorded_dates(manifests)
    development = {}
    if pilot:
        period = recorded
        full = False
    else:
        for i in range(PLAN["development_days"]):
            d = day(START + i * DAY)
            development[d] = dict(**coverage(d), scored={h: len(days[d][h]) for h in by_horizon})
        while until >= start + (duration + 1) * DAY and sum(map(complete, calendar())) < PLAN["minimum_days"]:
            duration += 7
        period = calendar()
        full = (START <= manifests[0]["start_ms"] < START + 60_000
                and all(row["polls"] for row in development.values())
                and until >= start + (duration + 1) * DAY
                and polls[feed, day(start + duration * DAY)] > 0)
    valid = {d for d in period if complete(d)}
    outside = sorted(set(recorded).difference(period))
    results = {}
    for h, (_, counts, latency) in by_horizon.items():
        rows = [item for d in period for item in days[d][h]]
        daily, deltas = {}, []
        for d in period:
            group = days[d][h]
            daily[d] = dict(**coverage(d), **cohort(group), **errors(group))
            delta = primary_delta(group) if group else None
            if delta is not None:
                daily[d]["paired_minus_last"]["residual"] = float(delta)
            deltas.append(delta if d in valid else None)
        mean = sum(x for x in deltas if x is not None) / len(valid) if valid else None
        # Also audit the training history and any follow-up. These clocks
        # affect the fit, but their losses never enter the held-out estimate.
        other = {d: dict(**coverage(d), **cohort(days[d][h]), **errors(days[d][h], ("last",)))
                 for d in outside}
        bounds = intervals(deltas) if full else {}
        results[h] = dict(
            issues_all_periods=counts, replay_ns_p50_p99=latency, daily=daily, outside_evaluation=other,
            descriptive=errors(rows),
            transitions=errors([p for p in rows if p["transition"]]),
            steady=errors([p for p in rows if not p["transition"]]),
            seasonal_intersection=errors([p for p in rows if p["prediction"]["seasonal"] is not None],
                                         (*METHODS, "seasonal")),
            complete_day_mean_delta=float(mean) if mean is not None else None,
            block_intervals=bounds, improvement=bool(bounds) and all(
                upper < -cfg["practical_mae"] for _, upper in bounds.values()))
    return dict(unit=cfg["unit"], development=development, complete_days=len(valid),
                full_window=full, horizons=results)


def evaluate(args, output):
    if args.evaluation and sha256(PROTOCOL_BYTES).hexdigest() != FROZEN_SHA256:
        raise ValueError("evaluation requires the unchanged protocol frozen at 49941c1")
    readings, polls, missing, manifests = captures(args.captures)
    if args.evaluation and not START <= manifests[0]["start_ms"] < START + 60_000:
        raise ValueError("evaluation must start at the frozen UTC boundary")
    summary = dict(mode="evaluation" if args.evaluation else "pilot",
                   revision=subprocess.check_output(["git", "--no-pager", "rev-parse", "HEAD"],
                                                    cwd=ROOT, text=True).strip(),
                   replay_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                   extension_sha256=sha256(Path(_native.__file__).read_bytes()).hexdigest(),
                   python=sys.version.split()[0], numpy=np.__version__,
                   river=importlib.metadata.version("river"),
                   protocol_sha256=sha256(PROTOCOL_BYTES).hexdigest(),
                   transition_rule="absolute difference of recorded decimal levels >= threshold; false on reset",
                   captures=manifests, feeds={})
    log_hash, answered = sha256(), 0
    for feed, cfg in PLAN["feeds"].items():
        runs = {h: replay(feed, h, readings[feed]) for h in cfg["horizons"]}
        result = summarize(feed, runs, polls, manifests, not args.evaluation)
        result.update(accepted=len(readings[feed]), missing=missing[feed])
        if args.check_sgd:
            summary["reference_version"] = importlib.metadata.version("scikit-learn")
            for horizon, (pairs, _, _) in runs.items():
                result["horizons"][horizon]["sgd_reference"] = check_sgd(pairs)
        summary["feeds"][feed] = result
        if output is not None:
            for horizon, (pairs, _, _) in runs.items():
                for pair in pairs:
                    record = dict(feed=feed, horizon=horizon, **pair)
                    line = (json.dumps(record, allow_nan=False) + "\n").encode()
                    output.write(line)
                    log_hash.update(line)
                answered += len(pairs)
    if output is not None:
        summary["pair_log"] = {"answered": answered, "sha256": log_hash.hexdigest()}
    if args.calendar:
        audit = args.calendar.read_bytes()
        summary["calendar"] = dict(sha256=sha256(audit).hexdigest(),
                                   checked_days_by_feed_horizon=check_calendar(summary, json.loads(audit)))
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    summary["process_peak_mib"] = rss / (2**20 if sys.platform == "darwin" else 1024)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("captures", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pairs", type=Path, help="optional issue-level JSONL")
    parser.add_argument("--calendar", type=Path, help="verify cohorts against a Rust streams calendar")
    parser.add_argument("--check-sgd", action="store_true",
                        help="retrain two scikit-learn controls in River event order (slower)")
    parser.add_argument("--evaluation", action="store_true", help="apply the frozen calendar")
    args = parser.parse_args()
    if args.evaluation and not args.calendar:
        parser.error("--evaluation requires the independent Rust --calendar for these captures")
    if args.output.exists() or (args.pairs and (
            args.pairs.exists() or args.pairs.resolve() == args.output.resolve())):
        parser.error("choose distinct new output paths")
    if args.pairs:
        # Stream to a private sibling; expose the pair log only after River
        # and the Rust audit have both succeeded. Never replace a prior run.
        with tempfile.TemporaryDirectory(dir=args.pairs.parent) as tmp:
            staged = Path(tmp) / "pairs.jsonl"
            with staged.open("xb") as out:
                summary = evaluate(args, out)
            args.pairs.hardlink_to(staged)
    else:
        summary = evaluate(args, None)
    with args.output.open("x") as out:
        print(json.dumps(summary, indent=2, allow_nan=False), file=out)


if __name__ == "__main__":
    main()
