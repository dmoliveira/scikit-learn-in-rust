"""Split-conformal regression, then a deliberately non-exchangeable continuation."""
from common import fingerprint, np, publish
import json
from pathlib import Path

import mapie
from mapie.regression import SplitConformalRegressor
from sklearn.linear_model import Ridge

ARCHIVE = Path("docs/streams/intervals.json")
METHODS = ("split199", "fixed19", "rolling19")


def radius(errors):
    # ceil(.9 * (n+1)), one-based, with no linear interpolation.
    k = (9 * (len(errors) + 1) + 9) // 10
    if k > len(errors):
        raise ValueError("too few calibration residuals for a finite 90% interval")
    return np.partition(errors, k-1)[k-1]


def scores(error, width):
    return np.column_stack((error <= width, 2*width, 2*width + 20*np.maximum(0, error-width)))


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
    np.testing.assert_allclose(point, center, rtol=0, atol=1e-10)
    np.testing.assert_allclose(interval[:, :, 0], expected, rtol=0, atol=1e-10)
    delta = float(np.max(np.abs(interval[:, :, 0] - expected)))
    # Move the center of the last 200 outcomes and add serial dependence.
    # The split, original residuals and predictions are identical across arms.
    drift = np.zeros(len(center))
    for i in range(200, len(center)):
        drift[i] = 3. + .85*(drift[i-1] - 3.) + rng.normal(scale=.45)
    result = dict(seed=seed, mapie_max_diff=delta, radius=float(split),
                  sha256=fingerprint(x, y, drift))
    first = np.arange(len(center)) < 200
    masks = {"all": np.ones(len(center), bool), "early": first, "late": ~first,
             "low_noise": ~high[test], "high_noise": high[test],
             "late_low": ~first & ~high[test], "late_high": ~first & high[test]}
    for name, offset in [("iid", 0.), ("shift", drift)]:
        errors = np.abs(y[test] + offset - center)
        # Existing stream rule: integer millionths, 19 already received labels.
        # Feedback in this simulation arrives before the next prediction.
        history = np.floor(1e6 * np.r_[calibration, errors] + .5)/1e6
        rolling = np.array([radius(history[i-19:i]) for i in range(199, len(history))])
        widths = (np.full(len(errors), split),
                  np.full(len(errors), radius(history[:19])), rolling)
        result[name] = {key: summarize(scores(errors, r), masks)
                        for key, r in zip(METHODS, widths, strict=True)}
    return result


def historical():
    archive = json.loads(ARCHIVE.read_text())
    results = {}
    for name, feed in archive["feeds"].items():
        rows = feed["forecasts"]
        if any(row["last_answer_ms"] > row["issued_ms"] for row in rows):
            raise ValueError("a band used an answer not available at issue")
        early = np.array([row["issue_minute"] < 450 for row in rows])
        masks = {"all": np.ones(len(rows), bool), "300_449": early, "450_599": ~early}
        results[name] = {}
        for method in ("fixed", "rolling"):
            error, band = np.array([[r["online"]["error"], r["online"][method]] for r in rows]).T
            values = summarize(scores(error, band), masks)
            original = feed["online"][method]
            np.testing.assert_allclose(values["all"], [feed["shared"], original["covered"]/feed["shared"],
                original["mean_width"], original["mean_score"]], rtol=0, atol=1e-9)
            results[name][method] = values
    return results


def main():
    trials = [simulation(seed) for seed in range(42, 82)]
    coverage = np.mean([trial["iid"]["split199"]["all"][1] for trial in trials])
    if abs(coverage - .9) > .02:
        raise ValueError("exchangeable control missed the declared coverage range")
    return dict(mapie=mapie.__version__, fields=["n", "coverage", "width", "interval_score"],
                historical=historical(), trials=trials)


if __name__ == "__main__":
    publish(main, ARCHIVE)
