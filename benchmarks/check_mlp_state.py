"""Check MLP restarts against explicit chunks, clean coordinates and independent seed draws."""
from copy import deepcopy
from itertools import product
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
    failures = clocks() + coordinates() + next_seed()
    assert not failures
