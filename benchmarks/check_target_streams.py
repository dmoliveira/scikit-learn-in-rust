"""Compare successive automatic encodings with literal scikit-learn fold plans."""
from collections import Counter
from itertools import product
import warnings

import numpy as np
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.preprocessing import TargetEncoder as Reference

from sklearn_rust import TargetEncoder


def same_state(a, b):
    # Include the twist cursor and the cached normal as well as the state words.
    left, right = a.get_state(), b.get_state()
    return left[0] == right[0] and left[2:] == right[2:] and np.array_equal(left[1], right[1])


def samples(n):
    i = np.arange(n)
    yield "continuous", i ** 2, KFold
    yield "auto", i + .25, KFold
    yield "binary", (i % 3 != 0) + .125, KFold
    yield "binary", i % 3 != 0, StratifiedKFold
    yield "auto", np.array(["z", "a", "m"])[i % 3], StratifiedKFold
    yield "multiclass", np.where(i == 0, 9, i % 2), StratifiedKFold


def check(seed, mode, opts, x, y, k, splitter, counts):
    shared = mode in ("object", "global")
    stream = np.random.RandomState(seed) if mode == "object" else np.random
    stream.seed(seed)
    control = np.random.RandomState(seed)
    if shared:
        stream.randn()
        control.randn()
    shuffle = mode != "ordered"
    state = stream if mode == "object" else seed if mode == "integer" else None
    model = TargetEncoder(**opts, cv=k, shuffle=shuffle, random_state=state)
    plan = splitter(k, shuffle=shuffle, random_state=control if shared else state)
    for _ in range(2):
        folds = list(plan.split(x, y))
        explicit = TargetEncoder(**opts, cv=folds, random_state=0)
        expected = explicit.fit_transform(x, y)
        ref = Reference(**opts, cv=folds)
        reference = ref.fit_transform(x, y)
        np.testing.assert_allclose(expected, reference, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(explicit.transform(x), ref.transform(x), rtol=1e-12, atol=1e-12)

        counts["attempts"] += 1
        counts["cells"] += expected.size
        try:
            got = model.fit_transform(x, y)
        except ValueError:
            counts["rejected"] += 1
        else:
            counts["held"] += int(not np.array_equal(got.view(np.uint64), expected.view(np.uint64)))
            counts["map"] += int(not np.array_equal(model.transform(x).view(np.uint64),
                                                    explicit.transform(x).view(np.uint64)))
        counts["stream"] += int(not same_state(stream, control))


def audit():
    counts = {name: Counter() for name in ("integer", "ordered", "object", "global")}
    for n in (7, 11, 22, 31):
        i = np.arange(n)
        x = np.column_stack((i % 4, i, np.zeros(n)))
        for kind, y, splitter in samples(n):
            for k in (2, 3, 5, n):
                if splitter is StratifiedKFold and max(Counter(y).values()) < k:
                    continue
                for smooth, seed, mode in product((0., 2., "auto"), (0, 73, 2**32 - 1), counts):
                    opts = dict(target_type=kind, smooth=smooth)
                    check(seed, mode, opts, x, y, k, splitter, counts[mode])
    for mode, result in counts.items():
        print(mode, dict(result))
    total = sum(counts.values(), Counter())
    print("total", dict(total))
    assert not (total["rejected"] or total["held"] or total["map"] or total["stream"])


if __name__ == "__main__":
    saved = np.random.get_state()
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="The least populated class")
            audit()
    finally:
        np.random.set_state(saved)
