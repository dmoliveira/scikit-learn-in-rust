"""Compare MAPIE with split conformal, then change label delay and order under drift."""
from common import fingerprint, np, publish
import json
from pathlib import Path

import mapie
from mapie.regression import SplitConformalRegressor
from sklearn.linear_model import Ridge

ARCHIVE = Path("docs/streams/intervals.json")
METHODS = ("split199", "fixed19", "rolling19", "recent19", "delayed19", "shuffled19")


def radius(errors):
    if errors.ndim != 1 or not np.isfinite(errors).all() or (errors < 0).any():
        raise ValueError("expected finite absolute errors")
    # ceil(.9 * (n+1)), one-based, with no linear interpolation.
    k = (9 * (len(errors) + 1) + 9) // 10
    if k > len(errors):
        raise ValueError("too few calibration residuals for a finite 90% interval")
    return np.partition(errors, k-1)[k-1]


def rolling(initial, errors, delay):
    """At issue i, only answers j with j + delay <= i may enter."""
    if len(initial) < 19 or type(delay) is not int or delay < 1:
        raise ValueError("need 19 calibration answers and a positive integer delay")
    history = np.r_[initial[-19:], errors]
    windows = np.lib.stride_tricks.sliding_window_view(history, 19)
    available = np.maximum(0, np.arange(len(errors)) + 1 - delay)
    return np.partition(windows[available], 17, axis=1)[:, 17]


def bands(split, calibration, errors, order):
    # The small windows use the stream rule; simulated outcomes are scored
    # at full precision. Align shuffled radii back to the original row IDs.
    history = np.floor(1e6 * np.r_[calibration, errors] + .5)/1e6
    past, future = history[:len(calibration)], history[len(calibration):]
    immediate = rolling(past, future, 1)
    shuffled = np.empty_like(future)
    shuffled[order] = rolling(past, future[order], 1)

    def constant(r):
        return np.full(len(errors), r, dtype=float)

    return (constant(split), constant(radius(past[:19])), immediate, constant(radius(past[-19:])),
            rolling(past, future, 6), shuffled)


def scores(error, radii):
    return np.column_stack((error <= radii, 2*radii, 2*radii + 20*np.maximum(0, error-radii)))


def summarize(metrics, masks):
    return {name: [int(keep.sum()), *metrics[keep].mean(axis=0).tolist()]
            for name, keep in masks.items() if keep.any()}


def simulation(seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(1099, 4))
    high = x[:, 0] > .84
    y = x[:, 0] - 2*x[:, 1] + rng.normal(size=len(x))*np.where(high, 2.5, .5)
    fit = Ridge(alpha=1.).fit(x[:500], y[:500])
    cal, test = slice(500, 699), slice(699, None)
    calibration = np.abs(y[cal] - fit.predict(x[cal]))
    center = fit.predict(x[test])
    split = radius(calibration)
    reference = SplitConformalRegressor(fit, prefit=True, confidence_level=.9,
                                        conformity_score="absolute").conformalize(x[cal], y[cal])
    point, interval = reference.predict_interval(x[test])
    expected = np.column_stack((center - split, center + split))
    if point.shape != center.shape or interval.shape != (len(center), 2, 1):
        raise ValueError("unexpected MAPIE response layout")
    point_delta = float(np.max(np.abs(point - center)))
    delta = float(np.max(np.abs(interval[:, :, 0] - expected)))
    # Move the center of the last 200 outcomes and add serial dependence.
    # The split, original residuals and predictions are identical across arms.
    drift = np.zeros(len(center))
    for i in range(200, len(center)):
        drift[i] = 3. + .85*(drift[i-1] - 3.) + rng.normal(scale=.45)
    shuffle = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(1,)))
    order = np.r_[np.arange(200), shuffle.permutation(np.arange(200, 400))]
    result = dict(seed=seed, mapie_max_diff=delta, point_max_diff=point_delta, radius=float(split),
                  sha256=fingerprint(x, y, drift), order_sha256=fingerprint(order),
                  mapie_sha256=fingerprint(point, interval), windows_sha256={})
    first = np.arange(len(center)) < 200
    masks = {"all": np.ones(len(center), bool), "early": first, "late": ~first,
              "low_noise": ~high[test], "high_noise": high[test],
             "early_low": first & ~high[test], "early_high": first & high[test],
             "late_low": ~first & ~high[test], "late_high": ~first & high[test]}
    for name, offset in [("iid", 0.), ("shift", drift)]:
        errors = np.abs(y[test] + offset - center)
        radii = bands(split, calibration, errors, order)
        result["windows_sha256"][name] = fingerprint(*radii[1:])
        result[name] = {key: summarize(scores(errors, r), masks)
                         for key, r in zip(METHODS, radii, strict=True)}
    return result


def paired(trials):
    rng = np.random.default_rng(np.random.SeedSequence(42, spawn_key=(2,)))
    ids = rng.integers(len(trials), size=(2000, len(trials)))
    pairs = [("iid", "rolling19", "split199"), ("shift", "rolling19", "split199")]
    pairs += [("shift", method, "rolling19") for method in METHODS[3:]]
    summary = {}
    for arm, a, b in pairs:
        def late(method):
            return np.array([t[arm][method]["late"][1:] for t in trials])

        delta = late(a) - late(b)
        samples = delta[ids].mean(axis=1)
        summary[f"{arm}_{a}_minus_{b}"] = dict(
            difference=delta.mean(axis=0).tolist(),
            interval=np.percentile(samples, [2.5, 97.5], axis=0).T.tolist())
    return summary


def historical():
    archive = json.loads(ARCHIVE.read_text())
    results = {}
    for name, feed in archive["feeds"].items():
        rows = feed["forecasts"]
        if any(not row["last_answer_ms"] <= row["issued_ms"] < row["received_ms"] for row in rows):
            raise ValueError("invalid receipt time")
        early = np.array([row["issue_minute"] < 450 for row in rows])
        masks = {"all": np.ones(len(rows), bool), "300_449": early, "450_599": ~early}
        results[name] = dict(same_ms=sum(r["last_answer_ms"] == r["issued_ms"] for r in rows))
        for model in ("online", "persistence"):
            results[name][model] = {}
            for method in ("fixed", "rolling"):
                error, band = np.array([[r[model]["error"], r[model][method]] for r in rows]).T
                values = summarize(scores(error, band), masks)
                original = feed[model][method]
                np.testing.assert_allclose(values["all"], [
                    feed["shared"], original["covered"]/feed["shared"],
                    original["mean_width"], original["mean_score"]], rtol=0, atol=1e-9)
                values["ties"] = int(np.count_nonzero(error == band))
                raw = np.array([abs(r[model]["center"] - r["observed"]) for r in rows])
                values["raw_coverage_changes"] = int(np.count_nonzero((raw <= band) != (error <= band)))
                results[name][model][method] = values
    return results


def main():
    """Replay 40 matched splits and the three historical forecast feeds."""
    if mapie.__version__ != "1.6.0":
        raise ValueError("install mapie==1.6.0 with benchmarks/requirements.txt")
    trials = [simulation(seed) for seed in range(42, 82)]
    coverage = float(np.mean([trial["iid"]["split199"]["all"][1] for trial in trials]))
    matched = all(max(t["mapie_max_diff"], t["point_max_diff"]) <= 1e-10 for t in trials)
    return dict(mapie=mapie.__version__, fields=["n", "coverage", "width", "interval_score"],
                coverage=coverage, proceed=matched and .88 <= coverage <= .92,
                late_pairs=paired(trials), historical=historical(), trials=trials)


if __name__ == "__main__":
    publish(main, ARCHIVE)
