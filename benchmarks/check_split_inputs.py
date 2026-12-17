"""Compare native CV fits against a materialized plan with disjoint input storage."""
from itertools import product

import numpy as np
from scipy import sparse

from sklearn_rust import (
    ElasticNetCV, GraphicalLassoCV, LarsCV, LassoCV, LassoLarsCV,
    LogisticRegressionCV, MultiTaskElasticNetCV, MultiTaskLassoCV,
    OrthogonalMatchingPursuitCV, RidgeCV, RidgeClassifierCV,
)


WEIGHTED = (RidgeCV, RidgeClassifierCV, LogisticRegressionCV, LassoCV,
            ElasticNetCV, MultiTaskLassoCV, MultiTaskElasticNetCV)
ACTIVE = (LarsCV, LassoLarsCV, OrthogonalMatchingPursuitCV)
MODELS = WEIGHTED + ACTIVE + (GraphicalLassoCV,)


def results(model):
    if isinstance(model, GraphicalLassoCV):
        scores = tuple(model.cv_results_.values())
        refit = model.location_, model.covariance_, model.precision_
    else:
        scores = tuple(getattr(model, k) for k in
                       ("scores_", "coefs_paths_", "mse_path_", "alphas_", "cv_alphas_")
                       if hasattr(model, k))
        refit = model.coef_, model.intercept_
    choice = tuple(getattr(model, k) for k in ("alpha_", "l1_ratio_", "n_nonzero_coefs_")
                   if hasattr(model, k))
    return scores, choice, refit


def changed(left, right):
    return any(not np.array_equal(a, b, equal_nan=True) for a, b in zip(left, right, strict=True))


def pair(train, test):
    # Both sides share one scratch array which is cleared at close.
    scratch = np.empty(max(len(train), len(test)), dtype=np.intp)
    for side in (train, test):
        scratch[:len(side)] = side
        yield scratch[:len(side)]
    scratch.fill(-1)


def check(cls, csr):
    rng = np.random.default_rng(237)
    design = rng.normal(size=(24, 8))[:, ::2]
    signal = 2 * design[:, 0] + .2 * design[:, 2] + rng.normal(size=len(design))
    target = signal
    if cls in (MultiTaskLassoCV, MultiTaskElasticNetCV, RidgeCV):
        target = np.column_stack((signal, signal + design[:, 1]))
    elif cls in (RidgeClassifierCV, LogisticRegressionCV):
        target = (signal > 0).astype(int)
    # Gaps and reverse strides: the last row never appears in a fold.
    ids = np.arange(len(design) - 1)[::-1]
    plan = [(ids[ids % 3 != j][1:], ids[ids % 3 == j]) for j in range(3)]
    fields = ["design", "setting"]
    if cls != GraphicalLassoCV:
        fields.append("target")
    if cls not in ACTIVE:
        fields.append("grid")
    if cls in WEIGHTED:
        fields.append("weight")

    def run(writes=None, early=False):
        x = sparse.csr_array(design) if csr else np.repeat(design, 2, axis=1)[:, ::2]
        y = np.repeat(target, 2, axis=0)[::2]
        weights = np.linspace(.3, 1.7, 2 * len(y))[::-2]
        params = {} if cls in ACTIVE else {"alphas": np.array([.8, .12, .03])}
        if cls == LogisticRegressionCV:
            params["scoring"] = "neg_log_loss"
        if cls in (ElasticNetCV, MultiTaskElasticNetCV):
            params["l1_ratio"] = np.array([.3, .8])

        def reuse():
            if "design" in writes:
                if csr:
                    x.data *= -2.
                else:
                    x[:] *= -2.
            if "target" in writes:
                y[:] = 0
            if "weight" in writes:
                weights[::2] = 10.
            if "grid" in writes:
                model.alphas[:] *= 4.
                if "l1_ratio" in params:
                    model.l1_ratio[:] = [.2, .5]
            if "setting" in writes:
                if cls == GraphicalLassoCV:
                    model.set_params(assume_centered=True)
                else:
                    model.set_params(fit_intercept=False)

        def folds():
            if early:
                reuse()
            for train, test in plan:
                yield pair(train, test)
            if not early:
                reuse()

        model = cls(cv=plan if writes is None else folds(), **params)
        kwargs = {"sample_weight": weights} if cls in WEIGHTED else {}
        return results(model.fit(x, y, **kwargs))

    control = run()
    assert not any(changed(a, b) for a, b in zip(control, run(set()), strict=True))
    counts = np.zeros(4, dtype=int)
    for early, mask in product((False, True), range(1, 1 << len(fields))):
        writes = {field for i, field in enumerate(fields) if mask & (1 << i)}
        observed = run(writes, early)
        counts += [1, *(changed(a, b) for a, b in zip(control, observed, strict=True))]
    return counts


if __name__ == "__main__":
    total = sum(check(cls, csr) for cls in MODELS
                for csr in ((False,) if cls == GraphicalLassoCV else (False, True)))
    fits, paths, choices, refits = total
    print(f"{fits} fits; {paths} changed validation reports; {choices} changed selections; "
          f"{refits} changed refits")
    assert paths == choices == refits == 0
