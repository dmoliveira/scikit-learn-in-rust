"""Check MLP restarts against explicit chunks, scalar SGD, clean coordinates and seed draws."""
from copy import deepcopy
from itertools import product
from math import isclose
import pickle

import numpy as np
from scipy import sparse

from sklearn_rust import MLPClassifier, MLPRegressor


def clocks():
    runs = wrong = edits = labels = impossible = accepted = 0
    x = np.arange(8.)[:, None]
    y = np.arange(8) % 2
    for cls, solver, earlier in product((MLPRegressor, MLPClassifier), ("adam", "sgd"), range(2, 8)):
        # Singleton updates reach the upper end of the interval. A fresh
        # optimizer on exactly the same fitted weights reaches the lower.
        first = cls(hidden_layer_sizes=(), solver=solver, batch_size=1, max_iter=1,
                    warm_start=True, random_state=12).fit(x[:earlier], y[:earlier])
        for rows, width, partial in product(range(2, 9), range(1, 10), (False, True)):
            fit = deepcopy(first).set_params(batch_size=width)
            fit.loss_curve_[:] = [42.] * 5
            fit.t_ = -1
            (fit.partial_fit if partial else fit.fit)(x[:rows], y[:rows])
            runs += 1
            wrong += fit.n_iter_ != 1 or fit.t_ != earlier + rows or len(fit.loss_curve_) != 2
            if cls is MLPClassifier:
                before = fit.predict(x)
                fit.classes_[:] = 99
                edits += np.count_nonzero(fit.predict(x) != before)
                labels += len(x)

            chunks = [x[:rows][i:i + width] for i in range(0, rows, width)]
            low, high = len(chunks), earlier + len(chunks)
            # v1 CBOR encodes "steps" as a five-byte key. All counts
            # here are below 24, so changing one byte preserves the layout.
            read, (version, native, data) = fit._model.__reduce__()
            key = b"esteps"
            assert version == 1 and data.count(key) == 1
            pos = data.index(key) + len(key)
            assert data[pos] == (high if partial else low)
            read(version, native, data)
            for step in range(1, earlier + rows + 1):
                if low <= step <= high:
                    continue
                impossible += 1
                try:
                    read(version, native, data[:pos] + bytes([step]) + data[pos + 1:])
                except ValueError:
                    continue
                accepted += 1
    print(f"{wrong}/{runs} wrong call clocks, {edits}/{labels} reassigned labels, "
          f"{accepted}/{impossible} impossible optimizer clocks accepted")
    return wrong + edits + accepted


def validation_records():
    # All-zero inputs, one batch and no hidden layer or momentum: only the
    # bias changes. On a warm fit seed 42 holds out indices 1 and 3.
    common = dict(hidden_layer_sizes=(), solver="sgd", alpha=0., momentum=0.,
                  shuffle=False, warm_start=True, early_stopping=True, validation_fraction=.5,
                  n_iter_no_change=100, random_state=42)
    x = np.zeros((4, 1))
    cases = records = changes = wrong = 0
    for rate, epochs, tol, interlude in product((.25, .5, .75), range(2, 7), (0., .2), (False, True)):
        settings = dict(common, learning_rate_init=rate, max_iter=epochs, tol=tol)
        fit = MLPRegressor(**settings).fit(x, [0., -1., 0., 1.])
        if interlude:
            # A training-only call changes the starting bias, not the list
            # of validation records with which the next fit must compete.
            fit.set_params(early_stopping=False).partial_fit(x, np.ones(4))
            fit.set_params(early_stopping=True)
        for target, center in product((-4., -1., 1., 4.), range(-4, 5)):
            live = deepcopy(fit)
            for goal in (center, -center):
                past = live.validation_scores_.copy()
                b = live.intercepts_[0].item()
                trajectory = target + (b - target) * (1. - rate) ** np.arange(1, epochs + 1)
                # The held-out targets goal ± 1 have mean goal and variance one.
                scores = -(trajectory - goal) ** 2
                peak = int(np.argmax(scores))
                record = scores[peak] > max(past)
                records += record
                changes += not record and peak != epochs - 1
                expected = trajectory[peak] if record else trajectory[-1]
                live.best_validation_score_ = -np.inf
                live.validation_scores_[:] = [np.inf]
                live = pickle.loads(pickle.dumps(live))
                live.fit(x, [target, goal - 1., target, goal + 1.])
                assert live.validation_scores_[:-epochs] == past
                assert live.best_validation_score_ == max(live.validation_scores_)
                np.testing.assert_allclose(live.validation_scores_[-epochs:], scores, rtol=0., atol=2e-13)
                wrong += not isclose(live.predict(x)[0], expected, rel_tol=0., abs_tol=1e-13)
                cases += 1
    print(f"{wrong}/{cases} wrong regression epochs; {records} new records; "
          f"{changes} choices differ from fresh-split selection")
    ties = changed = 0
    for seed, epochs, rate in product(range(32), range(2, 8), (.125, .5)):
        y = np.full(len(x), 13)
        model = MLPClassifier(**dict(common, random_state=seed), learning_rate_init=rate, max_iter=epochs)
        model.fit(x, y)
        bias = model.intercepts_[0].item()
        # A sole label always scores one. The old record blocks every tie,
        # so all of the new logistic updates must reach the returned layer.
        for _ in range(epochs):
            bias -= rate / (1. + np.exp(-bias))
        saved = pickle.loads(pickle.dumps(model)).fit(sparse.csr_array(x), y)
        assert saved.validation_scores_ == [1.] * (2 * epochs)
        changed += not isclose(saved.intercepts_[0].item(), bias, rel_tol=0., abs_tol=1e-13)
        ties += 1
    print(f"{changed}/{ties} wrong last updates on perfect classification ties")
    return wrong + changed


def coordinates():
    histories = fits = wrong = cells = 0
    for seed, cls, solver in product(range(16), (MLPRegressor, MLPClassifier), ("adam", "sgd")):
        rng = np.random.default_rng(seed)
        x = rng.integers(-4, 5, size=(16, 3))
        y = rng.integers(0, 3, size=len(x))
        kw = dict(hidden_layer_sizes=4, random_state=seed, solver=solver, max_iter=3, batch_size=5)
        clean = sparse.csr_matrix(x, dtype=float)
        control = cls(**kw).fit(clean, y).partial_fit(clean, y)
        response = "predict_proba" if cls is MLPClassifier else "predict"
        expected = getattr(control, response)(clean)
        i, j = x.nonzero()
        # Each logical cell is high + reading - high. A reference built
        # from the readings never sums the cancelling terms in float64.
        high = np.full(len(i), 2**60)
        values = np.column_stack((high, x[i, j], -high)).ravel()
        columns = np.repeat(j, 3)
        offsets = np.r_[0, 3 * np.bincount(i, minlength=len(x)).cumsum()]
        for dtype, fmt in product((np.int64, float), ("csr", "csc", "coo")):
            repeated = sparse.csr_array((values.astype(dtype), columns, offsets), shape=x.shape).asformat(fmt)
            assert repeated.nnz == len(values)
            trained = cls(**kw).fit(repeated, y)
            trained = pickle.loads(pickle.dumps(trained)).partial_fit(repeated, y)
            histories += trained.loss_curve_ != control.loss_curve_
            fits += 1
            wrong += np.count_nonzero(getattr(control, response)(repeated) != expected)
            cells += expected.size
    print(f"{histories}/{fits} wrong training histories, {wrong}/{cells} wrong query cells")
    return histories + wrong


def next_seed():
    wrong = runs = 0
    x, y = np.arange(8.)[:, None], np.arange(8) % 2
    for seed, cls, partial in product(range(32), (MLPRegressor, MLPClassifier), (False, True)):
        stream, draws = np.random.RandomState(seed), np.random.RandomState(seed)
        kw = dict(hidden_layer_sizes=3, batch_size=3, max_iter=2, warm_start=True)
        fit = cls(random_state=stream, **kw).fit(x, y)
        ref = cls(random_state=draws.randint(2**32, dtype=np.int64), **kw).fit(x, y)
        update = "partial_fit" if partial else "fit"
        for features, target in [(np.tile(x, 2), y), (x, y[:-1]), (x + np.nan, y)]:
            try:
                getattr(fit, update)(features, target)
            except ValueError:
                continue
            raise AssertionError("invalid update succeeded")
        ref.set_params(random_state=draws.randint(2**32, dtype=np.int64))
        for model in (fit, ref):
            getattr(model, update)(x, y)
        wrong += stream.randint(2**32) != draws.randint(2**32) or fit.loss_curve_ != ref.loss_curve_
        runs += 1
    print(f"{wrong}/{runs} changed draws or training histories after rejected inputs")
    return wrong


if __name__ == "__main__":
    failures = clocks() + validation_records() + coordinates() + next_seed()
    assert not failures
