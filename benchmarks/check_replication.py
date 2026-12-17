"""Check a forecast pair log and its summary against the captures and a fresh Rust calendar.

No replay imports, estimator bindings or River. NumPy supplies only the frozen PCG64 draws.
"""
import argparse
import json
import math
import struct
from collections import Counter, defaultdict, namedtuple
from datetime import date, timedelta
from decimal import Decimal
from fractions import Fraction
from hashlib import sha256
from itertools import pairwise
from pathlib import Path
from statistics import quantiles

import numpy as np

PROTOCOL = Path(__file__).resolve().parents[1] / "docs/streams/replication.json"
PIN = "08c6dc557bcb6b88765bdb6194df86815bf97ed757971b410bf07cdd71cab44f"
DAY = 86_400_000
METHODS = ("last", "ewma", "level", "residual")
Observation = namedtuple("Observation", "source received issued value online")


def unique_fields(pairs):
    """Do not let a second timestamp or decision silently override the first."""
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("duplicate JSON field")
    return fields


def load(data):
    return json.loads(data, object_pairs_hook=unique_fields)


def match(actual, expected, what):
    # JSON booleans compare equal to 0 and 1 in Python. They are not clocks,
    # counts or predictions, including inside a nested score or answer.
    if type(actual) is not type(expected):
        raise ValueError(f"{what}: got {actual!r}, expected {expected!r}")
    if isinstance(expected, dict):
        match(set(actual), set(expected), f"{what} fields")
        for key, value in expected.items():
            match(actual[key], value, f"{what} {key}")
    elif isinstance(expected, list):
        match(len(actual), len(expected), f"{what} length")
        for a, b in zip(actual, expected, strict=True):
            match(a, b, what)
    elif actual != expected:
        raise ValueError(f"{what}: got {actual!r}, expected {expected!r}")


def close(actual, expected, what):
    if type(actual) not in (int, float) or not abs(actual - expected) <= 1e-9:
        raise ValueError(f"{what}: {actual!r} differs from {expected!r}")


def utc(ms):
    return (date(1970, 1, 1) + timedelta(days=ms // DAY)).isoformat()


def observations(paths, calendar, report, configs):
    """The Rust calendar checked each local recorder; discard repeats across joins."""
    feeds = defaultdict(list)
    missing = defaultdict(Counter)
    polls = defaultdict(Counter)
    files = zip(paths, calendar["captures"], report["captures"], strict=True)
    for index, (path, meta, saved) in enumerate(files):
        match(load((path / "manifest.json").read_bytes()), meta, "calendar manifest")
        match(saved, {k: meta[k] for k in ("start_ms", "end_ms", "minutes", "sha256", "polls")},
              "summary manifest")
        data = (path / "events.jsonl").read_bytes()
        match(sha256(data).hexdigest(), meta["sha256"], "capture digest")
        lines = data.splitlines()
        match(len(lines), meta["polls"], "poll count")
        start = meta["start_ms"]
        for feed, cfg in configs.items():
            for minute in range(0, meta["minutes"], cfg["poll_minutes"]):
                polls[feed, utc(start + minute * 60_000)]["planned"] += 1
        for line in lines:
            poll = load(line)
            feed = poll["feed"]
            counts = polls[feed, utc(start + poll["minute"] * 60_000)]
            counts["attempted"] += 1
            if poll["forecast"] is None:
                counts["rejected"] += 1
                missing[feed][poll["reading"].get("Err", "rejected")] += 1
                continue
            history = feeds[feed]
            reading = poll["reading"]["Ok"]
            row = Observation(reading["event_s"] * 1000, poll["received_ms"],
                              poll["forecast"]["issued_ms"], reading["value"],
                              poll["forecast"]["online"] if index == 0 else None)
            if not history or row.source > history[-1].source:
                counts["accepted"] += 1
                history.append(row)
            else:
                counts["repeated_at_join"] += 1
                missing[feed]["repeat_across_captures"] += 1
    first, last = report["captures"][0], report["captures"][-1]
    last_slot = last["start_ms"] + (last["minutes"] - 1) * 60_000
    dates = {utc(i * DAY) for i in range(first["start_ms"] // DAY, max(last_slot, last["end_ms"]) // DAY + 1)}
    for feed, run in report["feeds"].items():
        days = calendar["feeds"][feed]["days"]
        match(set(days), dates, f"{feed} recording dates")
        match(calendar["feeds"][feed]["unit"], configs[feed]["unit"], f"{feed} calendar unit")
        for d, observed in days.items():
            counts = polls[feed, d]
            counts["skipped"] = counts["planned"] - counts["attempted"]
            for key in ("planned", "attempted", "skipped", "accepted", "rejected", "repeated_at_join"):
                match(observed[key], counts[key], f"{feed} {d} {key}")
            missing[feed]["missed"] += counts["skipped"]
        match(run["missing"], dict(missing[feed]), f"{feed} missing polls")
    return feeds


def predict(weights, x):
    a, b, intercept = weights
    return a*x[0] + b*x[1] + intercept


def forecasts(rows, feed, cfg, h, counts):
    """Index both ends within contiguous runs. Two scalar SGD fits persist across gaps."""
    tick = 360_000 if feed == "weather" else 60_000
    gap = 1000 * cfg["gap_s"]
    cuts = [0]
    for i in range(1, len(rows)):
        step = rows[i].source - rows[i-1].source
        if step > gap or (feed == "weather" and step != tick):
            cuts.append(i)
    cuts.append(len(rows))
    if len(cuts) > 2:
        counts["gaps"] = len(cuts) - 2
    updates = seasonal = 0
    threshold = Decimal(str(cfg["transition"]))
    level, change = [0.] * 3, [0.] * 3
    for start, end in pairwise(cuts):
        inputs = []
        mean = None
        for i in range(start, end):
            row = rows[i]
            previous = rows[max(start, i-1)].value
            x = [min(1., max(-1., v / scale)) for v, scale in
                 zip((row.value, row.value - previous), cfg["scales"], strict=True)]
            inputs.append(x)
            mean = row.value if mean is None else 0.75 * mean + 0.25 * row.value
            # An update uses the features at the old issue, but the current
            # weights at receipt. The current forecast sees that update.
            if i - h >= start and rows[i-h].issued < row.source:
                old = inputs[i-h-start]
                for model, y in ((level, row.value), (change, row.value - rows[i-h].value)):
                    step = 0.05 * (y - predict(model, old))
                    for j, value in enumerate((*old, 1.)):
                        model[j] += step * value
                updates += 1
            residual = row.value + predict(change, x) if updates else row.value
            if row.online is not None and h == cfg["horizons"][0]:
                close(row.online, residual, f"{feed} online at {row.issued}")
                counts["checked_online"] += 1
            if i + h >= end:
                counts["pending" if end == len(rows) else "discarded"] += 1
                continue
            if rows[i+h].source <= row.issued:
                counts["nonpositive_lead"] += 1
                continue
            target = rows[i+h]
            wanted = row.source - DAY + h * tick
            while seasonal < i and rows[seasonal].source <= wanted:
                seasonal += 1
            lag = rows[seasonal-1] if seasonal else None
            seasonal_value = lag.value if lag and wanted - lag.source <= gap else None
            jump = abs(Decimal(str(row.value)) - Decimal(str(previous)))
            predictions = {
                "last": row.value, "ewma": mean, "level": predict(level, x),
                "residual": residual, "seasonal": seasonal_value,
            }
            yield {
                "feed": feed, "horizon": h, "issued_ms": row.issued, "measured_ms": row.source,
                "target_ms": target.source, "available_ms": target.received, "value": target.value,
                "features": x, "ready": updates >= 12, "transition": jump >= threshold,
                "prediction": predictions,
                "absolute_error": {k: abs(v - target.value) for k, v in predictions.items() if v is not None},
            }


def block_intervals(daily):
    """Sample actual date slices, including holes. Interpolate rational order statistics."""
    if sum(v is not None for v in daily) < 12:
        return {}
    rng = np.random.Generator(np.random.PCG64(42))
    result = {}
    for width in (1, 2, 4):
        windows = [daily[i:i+width] for i in range(len(daily) - width + 1)]
        means = []
        for draw in rng.choice(len(windows), (2000, math.ceil(len(daily) / width))):
            sample = [d for i in draw for d in windows[i]]
            included = [d for d in sample[:len(daily)] if d is not None]
            if included:
                means.append(sum(included) / len(included))
        if not means:
            return {}
        cuts = quantiles(means, n=40, method="inclusive") if len(means) > 1 else means
        result[str(width)] = [float(cuts[0]), float(cuts[-1])]
    return result


def scores(saved, errors, methods, label):
    match(saved["n"], len(errors), f"{label} denominator")
    if not errors:
        if "mae" in saved or "paired_minus_last" in saved:
            raise ValueError(f"{label}: score without answers")
        return
    match(set(saved["mae"]), set(methods), f"{label} methods")
    match(set(saved["paired_minus_last"]), set(methods[1:]), f"{label} contrasts")
    for method in methods:
        mae = math.fsum(row[method] for row in errors) / len(errors)
        close(saved["mae"][method], mae, f"{label} {method} MAE")
        if method != "last":
            delta = math.fsum(row[method] - row["last"] for row in errors) / len(errors)
            close(saved["paired_minus_last"][method], delta, f"{label} {method} difference")


def coverage(days, d, per_day):
    entry = days.get(d, {})
    planned, polls = entry.get("planned", 0), entry.get("attempted", 0)
    complete = (5 * polls >= 4 * per_day and
                all(h["scored"] >= 12 for h in entry["by_issue_horizon"].values()))
    if entry:
        match(entry["meets_daily_minima"], complete, f"{d} calendar eligibility")
    return {"planned": planned, "polls": polls, "missed": planned-polls,
            "outside_recordings": per_day-planned, "complete": complete}


def window(report, run, days, per_day):
    """Reconstruct each feed's stopping week from the calendar, not its reported scores."""
    if report["mode"] == "pilot":
        match(run["development"], {}, "pilot development")
        return sorted(days), False
    match(report["mode"], "evaluation", "study mode")
    first, last = report["captures"][0], report["captures"][-1]
    start = date(2026, 12, 17)
    if utc(first["start_ms"]) != start.isoformat() or first["start_ms"] % DAY >= 60_000:
        raise ValueError("not the frozen start")
    development = {}
    for i in range(14):
        d = (start + timedelta(days=i)).isoformat()
        results = days.get(d, {}).get("by_issue_horizon", {})
        development[d] = dict(**coverage(days, d, per_day), scored={
            h: results.get(h, {}).get("scored", 0) for h in run["horizons"]})
    match(run["development"], development, "development history")
    end_minute = last["start_ms"] // 60_000 + last["minutes"]
    period = []
    while True:
        first_day = start + timedelta(days=14 + len(period))
        period.extend((first_day + timedelta(days=i)).isoformat() for i in range(7))
        if len(period) < 14:
            continue
        follow = first_day + timedelta(days=7)
        through_followup = utc(end_minute * 60_000) > follow.isoformat()
        if not through_followup or sum(coverage(days, d, per_day)["complete"] for d in period) >= 12:
            full = (through_followup and all(day["polls"] > 0 for day in development.values())
                    and days.get(follow.isoformat(), {}).get("attempted", 0) > 0)
            return period, full


def check_horizon(feed, h, cfg, rows, days, period, full, saved, log):
    by_day = defaultdict(list)
    clocks, later, warmup = defaultdict(sha256), Counter(), Counter()
    groups = {key: [] for key in ("descriptive", "transitions", "steady", "seasonal_intersection")}
    label = f"{feed}/{h}"
    counts = Counter(pending=0, scored=0, warmup=0)
    for pair in forecasts(rows, feed, cfg, h, counts):
        match(next(log, None), pair, f"{label} answer at {pair['issued_ms']}")
        errors = pair["absolute_error"]
        d = utc(pair["issued_ms"])
        if not pair["ready"]:
            counts["warmup"] += 1
            warmup[d] += 1
            continue
        counts["scored"] += 1
        clocks[d].update(struct.pack("<qqq", pair["issued_ms"], pair["target_ms"], pair["available_ms"]))
        later[d] += utc(pair["available_ms"]) != d
        by_day[d].append(errors)
        if d in period:
            groups["descriptive"].append(errors)
            groups["transitions" if pair["transition"] else "steady"].append(errors)
            if "seasonal" in errors:
                groups["seasonal_intersection"].append(errors)
    for key, subset in groups.items():
        methods = (*METHODS, "seasonal") if key == "seasonal_intersection" else METHODS
        scores(saved[key], subset, methods, f"{label} {key}")

    match(saved["issues_all_periods"], dict(counts), f"{label} issues")
    for key in ("warmup", "scored", "discarded_at_gap", "nonpositive_lead", "pending"):
        total = sum(d["by_issue_horizon"][str(h)][key] for d in days.values())
        match(total, counts["discarded" if key == "discarded_at_gap" else key], f"{label} Rust {key}")
    match(sorted(saved["daily"]), period, f"{label} issue dates")
    match(set(saved["outside_evaluation"]), set(days) - set(period), f"{label} other dates")
    deltas = []
    for d in sorted(set(days).union(period)):
        name = f"{label} {d}"
        scored = by_day[d]
        expected_hash = clocks[d].hexdigest() if scored else None
        if d in days:
            rust = days[d]["by_issue_horizon"][str(h)]
            match(rust["warmup"], warmup[d], f"{name} warmup")
            match(rust["scored"], len(scored), f"{name} scored")
            match(rust["scored_clocks_sha256"], expected_hash, f"{name} Rust clocks")
            match(rust["scored_received_later_day"], later[d], f"{name} Rust late receipts")
            if scored:
                close(rust["persistence_mae"], math.fsum(e["last"] for e in scored) / len(scored),
                      f"{name} Rust persistence")
            else:
                match(rust["persistence_mae"], None, f"{name} empty persistence")
        inside = d in period
        daily = saved["daily" if inside else "outside_evaluation"][d]
        for k, v in coverage(days, d, 1440 // cfg["poll_minutes"]).items():
            match(daily[k], v, f"{name} {k}")
        match(daily["scored_clocks_sha256"], expected_hash, f"{name} clocks")
        match(daily["scored_received_later_day"], later[d], f"{name} late receipts")
        scores(daily, scored, METHODS if inside else ("last",), name)
        if inside:
            delta = None
            if scored:
                delta = sum(Fraction(e["residual"]) - Fraction(e["last"]) for e in scored) / len(scored)
                match(daily["paired_minus_last"]["residual"], float(delta), f"{name} primary")
            deltas.append(delta if daily["complete"] else None)
    eligible = [d for d in deltas if d is not None]
    mean = float(sum(eligible) / len(eligible)) if eligible else None
    match(saved["complete_day_mean_delta"], mean, f"{label} daily mean")
    bounds = block_intervals(deltas) if full else {}
    match(saved["block_intervals"], bounds, f"{label} intervals")
    win = bool(bounds) and max(high for _, high in bounds.values()) < -cfg["practical_mae"]
    match(saved["improvement"], win, f"{label} decision")
    return sum(warmup.values()), sum(map(len, by_day.values()))


def check(paths, calendar_path, summary_path, pairs_path):
    protocol = PROTOCOL.read_bytes()
    match(sha256(protocol).hexdigest(), PIN, "frozen protocol")
    plan = load(protocol)
    report = load(summary_path.read_bytes())
    match(report["protocol_sha256"], PIN, "reported protocol")
    match(report["transition_rule"], "absolute difference of recorded decimal levels >= threshold; false on reset",
          "transition rule")
    if "pair_log" not in report or "calendar" not in report:
        raise ValueError("regenerate the summary with --calendar and --pairs")
    raw_calendar = calendar_path.read_bytes()
    calendar = load(raw_calendar)
    match(sha256(raw_calendar).hexdigest(), report["calendar"]["sha256"], "calendar digest")
    match(calendar["warmup_answers"], 12, "warm-up")
    match(calendar["minimum_scored_per_horizon"], 12, "minimum answers")
    match(calendar["minimum_poll_fraction"], 0.8, "minimum poll fraction")
    match(set(calendar["feeds"]), set(plan["feeds"]), "calendar feeds")
    match(set(report["feeds"]), set(plan["feeds"]), "reported feeds")
    rows = observations(paths, calendar, report, plan["feeds"])
    digest = sha256()

    def answers(source):
        for line in source:
            digest.update(line)
            yield load(line)

    warm = scored = cells = 0
    with pairs_path.open("rb") as source:
        log = answers(source)
        for feed, cfg in plan["feeds"].items():
            run = report["feeds"][feed]
            days = calendar["feeds"][feed]["days"]
            match(run["accepted"], len(rows[feed]), f"{feed} accepted")
            match(run["unit"], cfg["unit"], f"{feed} unit")
            match(set(run["horizons"]), set(map(str, cfg["horizons"])), f"{feed} horizons")
            per_day = 1440 // cfg["poll_minutes"]
            match(calendar["feeds"][feed]["polls_per_full_day"], per_day, f"{feed} poll schedule")
            period, full = window(report, run, days, per_day)
            match(run["full_window"], full, f"{feed} full window")
            complete = sum(coverage(days, d, per_day)["complete"] for d in period)
            match(run["complete_days"], complete, f"{feed} complete days")
            for h in cfg["horizons"]:
                a, b = check_horizon(feed, h, cfg, rows[feed], days, period, full,
                                     run["horizons"][str(h)], log)
                warm += a
                scored += b
                cells += len(days)
        if source.read(1):
            raise ValueError("unexpected extra answer")
    match(report["pair_log"], {"answered": warm + scored, "sha256": digest.hexdigest()}, "answer log")
    match(report["calendar"]["checked_days_by_feed_horizon"], cells, "calendar cells")
    return (f"{report['mode']}: {warm} warm-up + {scored} scored answers · "
            f"{cells} calendar cells · 6 decisions")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("captures", type=Path, nargs="+")
    parser.add_argument("--calendar", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--pairs", type=Path, required=True)
    args = parser.parse_args()
    print(check(args.captures, args.calendar, args.summary, args.pairs))
