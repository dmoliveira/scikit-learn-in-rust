"""Replay the coverage study with native Ridge, receipt queues and two pinball losses."""
import argparse
from collections import deque
from hashlib import sha256
import json
import math
from pathlib import Path
import re

from common import fingerprint, np, threadpool_limits
import mapie
from mapie.regression import SplitConformalRegressor
from sklearn.linear_model import Ridge
from sklearn_rust.linear_model import Ridge as NativeRidge
from sklearn_rust.metrics import mean_pinball_loss

HISTORY = Path("docs/research/intervals-4323571.json")
TIMELINE = Path("docs/streams/timeline.json")
FORECASTS = Path("docs/streams/intervals.json")


def match(actual, expected):
    if type(actual) is not type(expected) or actual != expected:
        raise ValueError(f"{actual!r} != {expected!r}")


def close(actual, expected):
    if type(actual) is not float or not abs(actual - expected) <= 1e-10:
        raise ValueError(f"{actual!r} != {expected!r} within 1e-10")


def summary(residual, radii):
    # Translation invariance lets us put the predicted center at zero.
    lower = mean_pinball_loss(residual, -radii, alpha=.05)
    upper = mean_pinball_loss(residual, radii, alpha=.95)
    inside = (residual >= -radii) & (residual <= radii)
    n = len(residual)
    return [n, int(inside.sum())/n, 2*math.fsum(radii)/n, 20*(lower + upper)]


def compare(row, expected):
    match(row[0], expected[0])
    for x, y in zip(row[1:], expected[1:], strict=True):
        close(x, y)


def windows(past, future, sequence, lag):
    """Advance by receipt events rather than slicing windows by issue index."""
    history = deque(past, maxlen=19)
    pending = deque()
    radii = np.empty(len(future))
    for i, row in enumerate(sequence):
        while pending and pending[0][0] <= i:
            history.append(pending.popleft()[1])
        radii[row] = sorted(history)[-2]
        pending.append((i+lag, future[row]))
    return radii


def rounded(v):
    return math.floor(1_000_000*abs(v) + .5)/1_000_000


def trial(record, old, seed):
    rng = np.random.Generator(np.random.PCG64(seed))
    x = rng.standard_normal((1099, 4))
    loud = x[:, 0] > .84
    noise = np.where(loud, 2.5, .5)*rng.standard_normal(1099)
    y = x[:, 0] - 2*x[:, 1] + noise
    drift = np.zeros(400)
    for i, value in enumerate(rng.normal(0, .45, 200), 200):
        drift[i] = 3 + .85*(drift[i-1]-3) + value
    digest = fingerprint(x, y, drift)
    for data in (record, old):
        match(data["seed"], seed)
        match(data["sha256"], digest)

    # Fit MAPIE's estimator internally, then compare every endpoint with
    # the Rust normal-equation fit and a full sort of the calibration errors.
    reference = SplitConformalRegressor(Ridge(), confidence_level=.9, prefit=False)
    reference.fit(x[:500], y[:500]).conformalize(x[500:699], y[500:699])
    point, limits = reference.predict_interval(x[699:])
    match(record["mapie_sha256"], fingerprint(point, limits))
    fit = NativeRidge().fit(x[:500], y[:500])
    cal = abs(y[500:699] - fit.predict(x[500:699]))
    center = fit.predict(x[699:])
    split = sorted(cal)[179]
    bounds = np.column_stack((center-split, center+split))
    point_gap = float(np.max(abs(center-point)))
    end_gap = float(np.max(abs(bounds-limits[:, :, 0])))
    close(point_gap, 0.)
    close(end_gap, 0.)
    close(record["point_max_diff"], 0.)
    for data in (record, old):
        close(data["radius"], split)
        close(data["mapie_max_diff"], 0.)

    order = np.arange(400)
    np.random.default_rng(np.random.SeedSequence(seed).spawn(2)[1]).shuffle(order[200:])
    match(record["order_sha256"], fingerprint(order))
    early = np.arange(400) < 200
    high = loud[699:]
    masks = dict(all=early | ~early, early=early, late=~early, low_noise=~high, high_noise=high,
                 early_low=early & ~high, early_high=early & high,
                 late_low=~early & ~high, late_high=~early & high)
    calibration = list(map(rounded, cal))
    late = {}
    for arm, offset in (("iid", 0.), ("shift", drift)):
        residual = y[699:] + offset - center
        future = list(map(rounded, residual))
        bands = {
            "split199": np.repeat(split, 400),
            "fixed19": np.repeat(sorted(calibration[:19])[-2], 400),
            "rolling19": windows(calibration, future, range(400), 1),
            "recent19": np.repeat(sorted(calibration[-19:])[-2], 400),
            "delayed19": windows(calibration, future, range(400), 6),
            "shuffled19": windows(calibration, future, order, 1),
        }
        match(record["windows_sha256"][arm], fingerprint(*list(bands.values())[1:]))
        match(set(record[arm]), set(bands))
        for method, radii in bands.items():
            match(set(record[arm][method]), set(masks))
            for group, mask in masks.items():
                result = summary(residual[mask], radii[mask])
                compare(record[arm][method][group], result)
                if method in old[arm] and group in old[arm][method]:
                    compare(old[arm][method][group], result)
                if group == "late":
                    late[arm, method] = result[1:]
    return late, point_gap, end_gap


def paired(results, trials):
    # Resampling multiplicities and explicit order statistics instead of
    # indexing simulations and calling percentile on the resulting tensor.
    rng = np.random.default_rng(np.random.SeedSequence(42).spawn(3)[2])
    counts = np.array([np.bincount(row, minlength=40) for row in rng.choice(40, (2000, 40))])
    comparisons = [("iid", "rolling19", "split199"), ("shift", "rolling19", "split199"),
                   ("shift", "recent19", "rolling19"), ("shift", "delayed19", "rolling19"),
                   ("shift", "shuffled19", "rolling19")]
    match(set(results), {f"{arm}_{a}_minus_{b}" for arm, a, b in comparisons})
    for arm, a, b in comparisons:
        report = results[f"{arm}_{a}_minus_{b}"]
        delta = np.array([t[arm, a] for t in trials]) - np.array([t[arm, b] for t in trials])
        for col, value, interval in zip(delta.T, report["difference"], report["interval"], strict=True):
            close(value, math.fsum(col)/40)
            ordered = sorted(counts @ col / 40)
            lower, upper = interval
            close(lower, .025*ordered[49] + .975*ordered[50])
            close(upper, .975*ordered[1949] + .025*ordered[1950])


def historical(results, old):
    raw = TIMELINE.read_bytes()
    match(sha256(raw).hexdigest(), "6008c65a52823168ad05b064e2e33c6e26cc3c0483870c33c2e3b34f3b014915")
    timelines = json.loads(raw)
    forecasts = json.loads(FORECASTS.read_bytes())
    match(set(results), set(timelines))
    for feed, rows in timelines.items():
        issues = [row for row in rows if row["issue_minute"] >= 300]
        saved = forecasts["feeds"][feed]["forecasts"]
        early = np.array([q["issue_minute"] < 450 for q in issues])
        groups = {"all": early | ~early, "300_449": early, "450_599": ~early}
        same = 0
        estimates = {k: [] for k in ("online", "persistence")}
        for q, row in zip(issues, saved, strict=True):
            for key in ("issue_minute", "issued_ms", "received_ms", "observed"):
                match(row[key], q[key])
            past = sorted((r for r in rows if r["received_ms"] <= q["issued_ms"]),
                          key=lambda r: r["received_ms"])
            match(row["available"], len(past))
            match(row["last_answer_ms"], past[-1]["received_ms"])
            same += past[-1]["received_ms"] == q["issued_ms"]
            for model in estimates:
                match(row[model]["center"], q[model])
                raw_error = q["observed"] - q[model]
                error = math.copysign(rounded(raw_error), raw_error)
                match(row[model]["error"], abs(error))
                history = [rounded(r["observed"] - r[model]) for r in past]
                fixed, rolling = sorted(history[:19])[-2], sorted(history[-19:])[-2]
                match(row[model]["fixed"], fixed)
                match(row[model]["rolling"], rolling)
                estimates[model].append((raw_error, error, fixed, rolling))
        match(results[feed]["same_ms"], same)
        for model, data in estimates.items():
            raw_error, signed, fixed, rolling = np.array(data).T
            for name, radius in (("fixed", fixed), ("rolling", rolling)):
                rec = results[feed][model][name]
                match(rec["ties"], int(sum(abs(signed) == radius)))
                match(rec["raw_coverage_changes"], int(sum((abs(signed) <= radius) !=
                                                          (abs(raw_error) <= radius))))
                for group, keep in groups.items():
                    value = summary(signed[keep], radius[keep])
                    compare(rec[group], value)
                    if model == "online":
                        compare(old[feed][name][group], value)


def check(report):
    original = HISTORY.read_bytes()
    match(sha256(original).hexdigest(), "ce4dc3524bf4f7cf979401b6ee3c08a640b29f0bf7433d6118860559c031e77d")
    old = json.loads(original)["results"]
    if not re.fullmatch("[0-9a-f]{40}", report["revision"]):
        raise ValueError("invalid revision")
    for key, expected in (("numpy", "2.3.5"), ("scipy", "1.18.1"), ("sklearn", "1.10.0"), ("threads", 1)):
        match(report[key], expected)
    for pool in report["pools"]:
        match(pool["num_threads"], 1)
    files = ("benchmarks/requirements.txt", "benchmarks/studies/intervals.py",
             "benchmarks/studies/common.py", str(FORECASTS))
    match(report["files"], {f: sha256(Path(f).read_bytes()).hexdigest() for f in files})
    results = report["results"]
    match(mapie.__version__, "1.6.0")
    match(results["mapie"], mapie.__version__)
    match(results["fields"], old["fields"])
    historical(results["historical"], old["historical"])
    records = [trial(t, u, seed) for t, u, seed in
               zip(results["trials"], old["trials"], range(42, 82), strict=True)]
    late, points, endpoints = zip(*records)
    paired(results["late_pairs"], late)
    coverage = math.fsum(t["iid"]["split199"]["all"][1] for t in results["trials"])/40
    close(results["coverage"], coverage)
    match(results["proceed"], .88 <= coverage <= .92)
    print(f"40 splits, 4,320 group summaries, 30 interval endpoints and 2,064 stream radii matched. "
          f"Native vs MAPIE max gap: center {max(points):.3g}, bounds {max(endpoints):.3g}. "
          f"Coverage {coverage:.5%}; proceed: {results['proceed']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        check(json.loads(args.report.read_bytes()))
