"""Check every displayed frame against pinned Python, independently of Rust SVG generation."""
import argparse
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import subprocess
from xml.etree import ElementTree

import numpy as np
import sklearn
from sklearn.feature_selection import VarianceThreshold
from sklearn.linear_model import Ridge, RidgeCV
from threadpoolctl import threadpool_limits

ARCHIVE = Path("docs/research/notebook-anchors.json")


def kde():
    from sklearn.neighbors import KernelDensity
    times = np.array([8, 8.2, 8.4, 8.5, 8.7, 9, 11.8, 12, 12.2, 12.5, 12.8, 13])
    grid = np.linspace(6., 16., 201)[:, None]
    for tick in range(35, 236, 5):
        h = tick / 100
        density = KernelDensity(bandwidth=h).fit(times[:, None]).score_samples(grid)
        peaks = np.count_nonzero((density[:-2] < density[1:-1]) & (density[1:-1] >= density[2:]))
        yield [f"{h:.2f}", str(peaks)], (f"Arrival density per hour. Bandwidth {h:.2f} hours, "
            f"{peaks} peak{'s' if peaks != 1 else ''}. Mint ticks mark arrivals.")


def kmeans():
    from sklearn.cluster import KMeans
    sites = np.array([
        [.24, .67], [.29, .56], [.13, .58], [.13, .71], [.24, .81],
        [.61, .29], [.49, .24], [.64, .17], [.70, .32], [.57, .40],
        [.71, .68], [.81, .59], [.84, .75], [.72, .80], [.65, .62]])

    def inertia(seeds):
        return KMeans(len(seeds), init=sites[seeds], n_init=1, tol=0.).fit(sites).inertia_

    for k in range(1, 6):
        cost = inertia([0, 5, 10, 1, 6][:k])
        if k == 3:
            np.testing.assert_allclose(inertia([0, 1, 2]), .60055, atol=5e-6)
        yield [str(k), f"{cost:.3f}"], (f"15 sites linked to {k} pickup center{'s' if k != 1 else ''}. "
            f"Total squared distance {cost:.3f} km².")


def target_encoding():
    from sklearn.preprocessing import TargetEncoder
    x = np.repeat(["A", "B", "C"], [1, 60, 122])[:, None]
    y = np.where(x[:, 0] == "C", 2., 5.)
    for prior in range(21):
        encoder = TargetEncoder(target_type="continuous", smooth=float(prior))
        a, b = encoder.fit(x, y).transform([["A"], ["B"]]).ravel()
        # Leaving out A removes its only rating; a new key uses the remaining city mean.
        held = encoder.fit(x[1:], y[1:]).transform([["A"]])[0, 0]
        np.testing.assert_allclose(held, y[1:].mean())
        yield [str(prior), f"{a:.2f}", f"{b:.2f}"], (
            f"{prior} prior reviews. One review: {a:.2f} stars. Sixty reviews: {b:.2f} stars. "
            f"City mean {y.mean():.2f}.")


def ridge():
    x = np.arange(6.)[:, None]
    keep = np.arange(6) != 4
    for step in range(15):
        y = x[:, 0] + 1
        y[4] += step / 2
        fitted = Ridge(alpha=1.).fit(x, y).predict(x)[4]
        held = Ridge(alpha=1.).fit(x[keep], y[keep]).predict(x)[4]
        # For x = 4, the centered six-row fit has leverage 1/6 + (3/2)²/(37/2).
        # The five-row fit has mean x = 11/5 and slope (74/5)/(79/5).
        exact = Fraction(182, 37) + Fraction(32, 111) * Fraction(step, 2)
        np.testing.assert_allclose([fitted, held], [float(exact), float(Fraction(386, 79))],
                                   atol=1e-13, rtol=0)
        cv = RidgeCV(alphas=[1.], store_cv_results=True).fit(x, y)
        np.testing.assert_allclose(np.ravel(cv.cv_results_[4])[0], (y[4] - held)**2, atol=1e-10, rtol=0)
        yield [f"{y[4]:.1f}", f"{fitted:.2f}", f"{held:.2f}"], (
            f"Sensor 5 read {y[4]:.1f}. Ridge predicts {fitted:.2f} with this reading and {held:.2f} without it.")


def select_fdr():
    from sklearn.feature_selection import SelectFdr
    p = np.array([.018, .090, .018, .042, .031])
    for step in range(11):
        alpha = step / 100
        model = SelectFdr(lambda x, y: (np.ones(5), p), alpha=alpha)
        ids = model.fit(np.eye(5), np.arange(5)).get_support(indices=True)
        selected = ", ".join(f"S{i+1}" for i in ids) or "none"
        yield [f"{alpha:.2f}", str(len(ids))], (
            f"At α = {alpha:.2f}, {len(ids)} of 5 sensors pass. Sensors kept: {selected}.")


def sigmoid():
    from sklearn.metrics.pairwise import sigmoid_kernel
    for step in range(21):
        d = step / 10
        gram = sigmoid_kernel([[2., 0.], [1., d]], gamma=.5, coef0=0.)
        # Search both endpoints, plus the stationary point when it is feasible.
        candidates = [0., 1.]
        curvature = np.trace(gram) - 2 * gram[0, 1]
        slope = gram[0, 1] - gram[0, 0]
        if curvature and 0 < -slope / curvature < 1:
            candidates.append(-slope / curvature)
        cost, t = min((float(np.array([1-t, t]) @ gram @ [1-t, t]), t) for t in candidates)
        yield [f"{d:.1f}", f"{100*t:.1f}", f"{cost:.3f}"], (
            f"At d = {d:.1f}, the fitted share on B is {100*t:.1f}%. "
            f"Twice the cost falls from {gram[0, 0]:.3f} to {cost:.3f}.")


def variance():
    for n in range(5000, 100001, 5000):
        bit = np.arange(n) % 2
        x = np.column_stack((1e12 + bit, 2 * bit))
        a, b = [VarianceThreshold(.4).fit(z) for z in (x, np.asfortranarray(x))]
        # Removing the exactly representable offset first gives the exact
        # answer in both layouts; the centered deviations are ±1/2.
        centered = x - [1e12, 0]
        for layout in (centered, np.asfortranarray(centered)):
            model = VarianceThreshold(.4).fit(layout)
            np.testing.assert_array_equal(model.variances_, [.25, 1.])
            np.testing.assert_array_equal(model.get_support(), [False, True])

        def describe(fit):
            return f"{fit.variances_[0]:.6f} ({'keep' if fit.get_support()[0] else 'drop'} A)"

        yield [str(n), f"{a.variances_[0]:.6f}", f"{b.variances_[0]:.6f}"], (
            f"At {n} rows and cutoff 0.4, row-major variance is {describe(a)} "
            f"and column-major variance is {describe(b)}.")


def batch_loss():
    targets = np.array([1., 3., 5.])
    for step in range(1, 21):
        rate = step / 20
        # A single zero input. The first MT19937 draw initializes its weight,
        # the second its bias. Only the bias can change on these rows.
        bias = np.random.RandomState(0).uniform(-math.sqrt(3), math.sqrt(3), 2)[1]
        for _ in range(2):
            loss = 0.
            for batch in (targets[:2], targets[2:]):
                errors = bias - batch
                loss += errors @ errors / 6
                bias -= rate * errors.mean()
        after = np.mean((targets - bias)**2) / 2
        yield [f"{rate:.2f}", f"{loss:.3f}", f"{after:.3f}"], (
            f"Learning rate {rate:.2f}. Epoch two recorded {loss:.3f} during fitting. "
            f"Rescoring the same rows after the last update gives {after:.3f}.")


def rfecv():
    from sklearn.feature_selection import RFECV
    from sklearn.model_selection import KFold
    x = np.where(np.arange(32)[:, None] & [4, 2, 1], 1., -1.)
    for step in range(31):
        d = step / 10
        y = x[:, :2] @ [3., 2.] + d * x[:, 2] * np.repeat([-1, 1, -1, 1], 8)
        fine, coarse = [RFECV(Ridge(), step=k, cv=KFold(4)).fit(x, y) for k in (1, 2)]
        a, b, c = fine.cv_results_["mean_test_score"]
        np.testing.assert_allclose([a, c], coarse.cv_results_["mean_test_score"])
        yield [f"{d:.1f}", f"{a:.3f}", f"{b:.3f}", f"{c:.3f}"], (
            f"At d = {d:.1f}, validation R² for one, two and three sensors is "
            f"{a:.3f}, {b:.3f} and {c:.3f}. Step one keeps {fine.n_features_}. "
            f"Step two skips the middle width and keeps {coarse.n_features_}.")


def blank():
    from sklearn.decomposition import PCA
    for n in range(19):
        fit = PCA(1, svd_solver="full").fit(np.vstack((np.diag([4., 3.]), np.zeros((n, 2)))))
        z = fit.transform([[0., 0.]])
        a, b = fit.inverse_transform(z)[0]
        error = math.hypot(a, b)
        yield [str(n), f"{z.item():.3f}", f"{error:.3f}"], (
            f"With {n} blank notes in training, the mean is ({fit.mean_[0]:.2f}, {fit.mean_[1]:.2f}). "
            f"A new blank note scores {z.item():.3f} and projects to ({a:.2f}, {b:.2f}), "
            f"a distance of {error:.3f}.")


def repeat_sensor():
    from sklearn.gaussian_process import GaussianProcessRegressor
    for n in range(1, 16):
        model = GaussianProcessRegressor(optimizer=None, alpha=1.).fit(np.zeros((n, 1)), np.ones(n))
        mean, std = model.predict([[0.], [2.]], return_std=True)
        np.testing.assert_allclose([mean[0], std[0]**2], [n / (n+1), 1 / (n+1)], rtol=1e-13)
        yield [str(n), f"{mean[0]:.3f}", f"{std[0]:.3f}", f"{std[1]:.3f}"], (
            f"{n} readings at position zero. Estimated signal {mean[0]:.3f}, "
            f"standard deviation {std[0]:.3f}. Two units away the standard deviation is {std[1]:.3f}.")


def signed_votes():
    from sklearn.dummy import DummyClassifier
    from sklearn.ensemble import VotingClassifier
    from sklearn.tree import DecisionTreeClassifier
    for tick in range(-8, 9):
        weight = tick / 4
        voters = [("prior", DummyClassifier()), ("tree", DecisionTreeClassifier(random_state=0))]
        model = VotingClassifier(voters, weights=[-1., weight]).fit(
            np.arange(5)[:, None], [7, 7, 7, 12, 41])
        a, b = model.predict([[3.1], [4.1]])
        yield [f"{weight:+.2f}", str(a), str(b)], (
            f"Weight on 7 is −1. With tree weight {weight:+.2f}, votes for 7 and 12 select {a}. "
            f"Votes for 7 and 41 select {b}. Only the second tally includes 12 at zero without a vote.")


def fourth_row():
    from sklearn.ensemble import HistGradientBoostingRegressor
    for tick in range(21):
        pos = tick / 20
        x = np.array([0., 0., 1., pos])[:, None]
        model = HistGradientBoostingRegressor(max_iter=1, learning_rate=1., min_samples_leaf=2,
                                              random_state=42).fit(x, [0., 0., 9., -100.],
                                                                   sample_weight=[1., 1., 1., 0.])
        a, b = model.predict([[0.], [1.]])
        left = np.count_nonzero(x <= .5)
        split = "Split" if a != b else "No split"
        yield [f"{pos:.2f}", f"{a:.0f}", f"{b:.0f}"], (
            f"Zero-weight row at {pos:.2f}. The cut at 0.5 puts {left} rows on the left and "
            f"{4-left} on the right. {split}. Predictions at 0 and 1: {a:.0f} and {b:.0f}.")


def rain():
    from sklearn.naive_bayes import BernoulliNB
    for tick in range(26):
        cut = tick / 10
        keep = BernoulliNB().fit([[1], [0]], [1, 0])
        keep.set_params(alpha=.5, binarize=cut).partial_fit([[1], [2]], [1, 0])
        replay = BernoulliNB(alpha=.5, binarize=cut).fit([[1], [0], [1], [2]], [1, 0, 1, 0])
        a, b = [100 * m.predict_proba([[3]])[0, 1] for m in (keep, replay)]
        yield [f"{cut:.1f}", f"{a:.1f}", f"{b:.1f}"], (
            f"Rain probability for signal 3 at cutoff {cut:.1f}. Keep counts: {a:.1f}%. Replay: {b:.1f}%.")


def calibration():
    from sklearn.calibration import calibration_curve
    from sklearn.metrics import brier_score_loss
    y, p = [1, 0], [.1, .9]
    for bins in range(1, 6):
        actual, predicted = calibration_curve(y, p, n_bins=bins, strategy="uniform")
        # For these two points each occupied bin has equal mass.
        ece = np.abs(actual - predicted).mean()
        loss = brier_score_loss(y, p)
        yield [str(bins), f"{ece:.2f}", f"{loss:.2f}"], (
            f"Observed rain frequency versus predicted probability. {bins} bin{'s' if bins != 1 else ''}, "
            f"ECE {ece:.2f}, Brier loss {loss:.2f}.")


CHECKS = {"ridge-cv": ridge, "variance-layout": variance, "kde": kde, "kmeans": kmeans,
          "target-encoding": target_encoding, "select-fdr": select_fdr, "sigmoid-step": sigmoid,
          "batch-loss": batch_loss, "rfecv-step": rfecv, "blank-note": blank,
          "repeat-sensor": repeat_sensor, "signed-votes": signed_votes, "fourth-row": fourth_row,
          "rain-rule": rain, "calibration-gap": calibration}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--record", action="store_true", help="write a new complete archive")
    group.add_argument("--book", choices=CHECKS, help="print and check just this table")
    args = parser.parse_args()
    import scipy
    if (sklearn.__version__, np.__version__, scipy.__version__) != ("1.10.0", "2.3.5", "1.18.1"):
        raise SystemExit("Install benchmarks/requirements.txt")
    script = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if not args.record:
        archive = json.loads(ARCHIVE.read_bytes())
        if archive["checker_sha256"] != script or archive["books"].keys() != CHECKS.keys():
            raise ValueError("the archived reference program or notebook set differs")
    books = {}
    for name, reference in CHECKS.items():
        if args.book and args.book != name:
            continue
        source = (Path("notebooks") / f"{name}.ipynb").read_bytes()
        staged = Path("target/notebooks")
        if (staged / f"{name}.ipynb").read_bytes() != source:
            raise ValueError(f"stale {name} fixture: rerun cargo xtask notebooks")
        frames = json.loads((staged / f"{name}.json").read_text())["frames"]
        rows = []
        for i, ((row, expected), (summary, svg)) in enumerate(zip(reference(), frames, strict=True)):
            if summary != expected:
                raise ValueError(f"{name} frame {i}: {summary!r} != {expected!r}")
            if ElementTree.fromstring(svg).findtext("{http://www.w3.org/2000/svg}title") != expected:
                raise ValueError(f"{name} frame {i}: SVG description differs")
            rows.append(dict(values=row, summary=summary))
            if args.book:
                print(f"#{i}: {summary}")
        books[name] = dict(sha256=hashlib.sha256(source).hexdigest(), rows=rows)
        if not args.record and books[name] != archive["books"][name]:
            raise ValueError(f"{name} archive differs from independently computed values")
        print(f"{name}: {len(rows)} checked frames")
    if args.record:
        git = ["git", "--no-pager"]
        paths = ["notebooks", "src", "Cargo.lock", "benchmarks/requirements.txt",
                 "benchmarks/notebook_anchors.py"]
        if subprocess.check_output([*git, "status", "--porcelain", "--", *paths], timeout=15):
            raise ValueError("commit the fixtures and checker before recording")
        revision = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True, timeout=10).strip()
        record = dict(revision=revision, checker_sha256=script, books=books)
        ARCHIVE.write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
