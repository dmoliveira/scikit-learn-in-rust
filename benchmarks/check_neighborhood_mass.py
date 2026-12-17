"""Check NCA's fitted objective and gradient, independently of optimizer progress."""
from itertools import product
import math
import pickle

import numpy as np
from sklearn.neighbors import NeighborhoodComponentsAnalysis as Reference

from sklearn_rust import NeighborhoodComponentsAnalysis as NCA


def small_rows():
    # Materialize all distances on a small, bounded grid. Differentiate the
    # direct, unshifted sum numerically, without using any pair coefficients.
    rng = np.random.default_rng(17)
    fits = cells = 0
    worst_loss = worst_derivative = 0.
    for n in range(2, 9):
        x = rng.uniform(-1, 1, (n, 3))
        if n % 2 == 0:
            x[-1] = x[0]  # a duplicate is still eligible
        for rank in (1, 2, 3):
            a = rng.uniform(-.75, .75, (rank, x.shape[1]))

            def votes(matrix):
                z = x @ matrix.T
                w = np.exp(-np.sum((z[:, None] - z[None, :])**2, axis=2))
                np.fill_diagonal(w, 0.)
                return w / w.sum(axis=1, keepdims=True)

            base = votes(a)
            step = 2.**-17
            derivatives = np.array([(votes(a + delta) - votes(a - delta)) / (2 * step)
                                    for delta in (np.eye(a.size) * step).reshape(-1, *a.shape)])
            for tail in product((0, 1), repeat=n-1):
                # A simultaneous label flip doesn't change equality.
                y = np.array((0, *tail))
                same = y[:, None] == y
                expected = base[same].sum()
                norm = np.abs(derivatives[:, same].sum(axis=1)).max()
                model = NCA(init=a, tol=1e9).fit(x, y)
                assert model.n_iter_ == 0
                worst_loss = max(worst_loss, abs(model.objective_ - expected))
                worst_derivative = max(worst_derivative, abs(model.gradient_norm_ - norm))
                fits += 1
                cells += a.size
    print(f"{fits} ordinary objectives; {cells} central differences for gradient norms; "
          f"worst errors {worst_loss:.3g}, {worst_derivative:.3g}")
    return int(worst_loss > 1e-12 or worst_derivative > 1e-8)


def mirror_control(heights):
    # The center sees both groups equally; a point in either group sees
    # only that group at binary64 precision. The horizontal terms cancel,
    # so only the vertical scale can have a nonzero derivative.
    score = slope = 0.
    for i, h in enumerate((0, *heights)):
        copies = 1 if i == 0 else 2
        neighbors = [(float((h-k)**2), (i == 0 or h == 1) == (k == 1))
                     for j, k in enumerate(heights, start=1) if i != j]
        weights = [math.exp(-d) for d, _ in neighbors]
        total = math.fsum(weights)
        p = math.fsum(w for w, (_, same) in zip(weights, neighbors) if same) / total
        score += copies * p
        slope += 2 * copies * math.fsum(w * (same-p) * d for w, (d, same)
                                        in zip(weights, neighbors)) / total
    return score, abs(slope)


def mirrors():
    fits = invalid = losses = gradients = 0
    worst_loss = worst_gradient = 0.
    scales = [math.ldexp(1., k) for k in range(13, 1024)] + [np.finfo(float).max]
    for heights in [(1, 2), (1, 1, 2), (1, 2, 3), (0, 1, 2, 3)]:
        score, norm = mirror_control(heights)
        labels = np.array([1] + [int(h == 1) for h in heights] * 2)
        for a in scales:
            x = np.array([[0., 0.]] + [[side, h] for side in (a, -a) for h in heights])
            for offset in (0, 1, len(heights)):
                fits += 1
                try:
                    model = NCA(init="identity", tol=np.finfo(float).max)
                    model.fit(np.roll(x, offset, axis=0), np.roll(labels, offset))
                except ValueError:
                    invalid += 1
                    continue
                assert model.n_iter_ == 0
                aerr = abs(score - model.objective_)
                gerr = abs(norm - model.gradient_norm_)
                losses += not aerr < 1e-12
                gradients += not gerr < 1e-12
                worst_loss = max(worst_loss, aerr)
                worst_gradient = max(worst_gradient, gerr)
    print(f"{fits} mirrored fits; {invalid} rejected; {losses} wrong objectives; "
          f"{gradients} wrong gradient norms; worst errors {worst_loss:.3g}, {worst_gradient:.3g}")
    return invalid + losses + gradients


def restarts():
    rng = np.random.default_rng(210)
    rereads = different = warm = fits = cells = 0
    for n, p in product((8, 17, 32), (2, 3, 6)):
        x = rng.normal(size=(n, p))
        y = np.arange(n) % 3

        class Changes:
            reads = 0

            def __array__(self, dtype=None, copy=None):
                self.reads += 1
                return np.asarray(x if self.reads == 1 else x[::-1], dtype=dtype)

        for k, seed in product(range(1, p+1), range(6)):
            args = dict(n_components=k, init="random", warm_start=True, random_state=seed, tol=1e9)
            ref = Reference(**args).fit(x, y)
            model = NCA(**args)
            batch = Changes()
            z = model.fit_transform(batch, y)
            np.testing.assert_array_equal(model.components_, ref.components_)
            expected = model.transform(x)
            rereads += batch.reads != 1
            different += np.count_nonzero(z != expected)
            model.components_.fill(0.)
            saved = pickle.loads(pickle.dumps(model))
            warm += np.count_nonzero(saved.fit_transform(x, y) != expected)
            cells += z.size
            fits += 1
    print(f"{fits} seeded reference starts and restarts; {rereads} rereads; "
          f"of {cells} cells, {different} wrong on fit, {warm} wrong on warm start")
    return rereads + different + warm


if __name__ == "__main__":
    if small_rows() + mirrors() + restarts():
        raise AssertionError("neighborhood projections disagree with independent controls")
