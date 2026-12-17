"""Compare mixed branches with source-cell lookup, fold refits and integer bit budgets."""
from itertools import product
import pickle
import warnings

import numpy as np
from scipy import sparse

from sklearn_rust import (ColumnTransformer, FeatureUnion, FunctionTransformer, OneHotEncoder,
                          OrdinalEncoder, TargetEncoder)


AXES = (
    [False, True, 2, 3], [1, 2, 3, 4],
    ["x", "x\0", "x\0\0", "y"], [b"x", b"x\0", b"x\0\0", b"y"],
    [b"\xfe", b"\xfe\0", b"\xff", b"\xff\0"],
    *[list(range(k, k+4)) for k in (-(2**63), -(2**53)-3, 2**53, 2**63, 2**64-4)],
)
NEIGHBORS = ((.25, .75), (-1, 2), ("w", "e"), (b"\xff", b"\xfe"), (None, None))


def mixed(keys, neighbor, index):
    return [[x, neighbor[i % 2]][::1 if index == 0 else -1] for i, x in enumerate(keys)]


def branch(encoder, index):
    if index == 0:
        return ColumnTransformer([("id", encoder, [0])], sparse_threshold=1.)
    return ColumnTransformer([("off", "drop", [0])], remainder=encoder, sparse_threshold=1.)


def same(a, b):
    return type(a) is type(b) and a == b


def check_gathers():
    cases = rejected = rows = wrong = names = lost = flags = warnings_off = 0
    for axis, neighbor, j, declared, mode in product(
            AXES, NEIGHBORS, range(2), (False, True), ("ordinal", None, "first", "if_binary")):
        levels = axis[:3] if declared else axis[:2]
        opts = dict(categories=[levels] if declared else "auto")
        if mode == "ordinal":
            step = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1, **opts)
        else:
            step = OneHotEncoder(drop=mode, handle_unknown="warn", **opts)
        model = branch(step, j)
        train = axis[:2] * 2
        query = axis[::-1]
        cases += 1
        try:
            with warnings.catch_warnings(record=True) as messages:
                warnings.simplefilter("always")
                first = model.fit_transform(mixed(train, neighbor, j))
                model = pickle.loads(pickle.dumps(model))
                second = model.transform(mixed(query, neighbor[::-1], j))
        except (TypeError, ValueError, OverflowError):
            rejected += 1
            continue
        reports = [str(w.message) for w in messages if issubclass(w.category, UserWarning)]
        warnings_off += (bool(reports) if mode == "ordinal" else
                         len(reports) != 1 or "columns [0]" not in reports[0])
        if mode != "ordinal":
            skip = int(mode == "first" or (mode == "if_binary" and len(levels) == 2))
            visible = levels[skip:]
            prefix = "id" if not j else "remainder"
            names += model.get_feature_names_out().tolist() != [f"{prefix}__x{j}_{k}" for k in visible]
        for keys, z in ((train, first), (query, second)):
            rows += len(keys)
            if mode == "ordinal":
                expected = [[levels.index(x) if x in levels else -1] for x in keys]
            else:
                expected = [[int(x == k) for k in visible] for x in keys]
                partial = model.inverse_transform(z, partial=True)
                for i, x in enumerate(keys):
                    flags += partial.missing[i, j] != (x not in visible)
                    lost += not same(partial.values[i, j], x if x in visible else None)
            actual = z.toarray() if sparse.issparse(z) else z
            wrong += sum(a != b for a, b in zip(actual.tolist(), expected, strict=True))
    print(f"{cases} categorical fits, {rejected} rejected; {rows} returned rows, {wrong} wrong; "
          f"{names} wrong name vectors, {warnings_off} wrong warnings, {flags} wrong masks, "
          f"{lost} wrong partial readings")
    return rejected + wrong + names + warnings_off + flags + lost


def check_targets():
    # Every position is held out with its neighbor. Choose responses whose
    # means on all nonempty subsets are exact integers, including triples.
    y = [0, 6, 12, 18]
    fits = rejected = train_wrong = full_wrong = hidden = 0
    configs = [(axis, None, neighbor) for axis in AXES for neighbor in NEIGHBORS[:2]]
    for dtype in (np.float32, np.float64):
        for k in (-(2**63), -(2**53), 2**53, 2**63):
            configs.append(([0, 1, k, k+1], dtype, None))
    for (axis, dtype, neighbor), fields, policy in product(
            configs, product(range(3), repeat=4), ("auto", "subset", "extended")):
        keys = [axis[i] for i in fields]
        if policy == "auto":
            levels = sorted(set(keys))
        else:
            levels = sorted([axis[0], axis[3]] if policy == "subset" else axis)

        def refit(x, ids):
            peers = [i for i in ids if x in levels and keys[i] == x]
            used = peers or ids
            return sum(y[i] for i in used) / len(used)

        expected = [refit(x, [j for j in range(4) if j // 2 != i // 2]) for i, x in enumerate(keys)]
        full = [refit(x, range(4)) for x in axis]
        enc = TargetEncoder(target_type="continuous", smooth=0., cv=2, shuffle=False,
                            categories="auto" if policy == "auto" else [levels])
        if neighbor is None:
            model, train, query = enc, np.asarray(keys, dtype=dtype)[:, None], [[x] for x in axis]
        else:
            model, train, query = branch(enc, 1), mixed(keys, neighbor, 1), mixed(axis, neighbor, 1)
        fits += 1
        try:
            held = model.fit_transform(train, y)[:, 0].tolist()
            actual = model.transform(query)[:, 0].tolist()
        except (TypeError, ValueError, OverflowError):
            rejected += 1
            continue
        train_wrong += sum(a != b for a, b in zip(held, expected, strict=True))
        full_wrong += sum(a != b for a, b in zip(actual, full, strict=True))
        hidden += held == expected and actual != full
    print(f"{fits} target fits, {rejected} rejected; {train_wrong} wrong held rows, "
          f"{full_wrong} wrong queries; {hidden} fits correct only on the held rows")
    return rejected + train_wrong + full_wrong


def check_query_keys():
    """Compare single-cell lookups to direct matches, even when one value cannot be cast."""
    from decimal import Decimal
    from fractions import Fraction

    queries = [0, 1, 2, True, np.bool_(False), None, np.nan, np.float32("nan"), "0", "1",
               "2", "nan", "new", b"0", b"1", b"nan", 1 << 16384, -(1 << 16384),
               Decimal("1.0"), Decimal("1.00000000000000001"), Fraction(2**54 + 1, 2**54)]
    cases = wrong = rejected = 0
    for dtype, source, declared in product((np.float16, np.float32, np.float64, object),
                                           product((0., 1., np.nan), repeat=3), (False, True)):
        levels = [[0., 1., 2., np.nan]] if declared else "auto"
        x = np.array(source, dtype=dtype)[:, None]
        y = [0., 6., 24.]
        enc = TargetEncoder(target_type="continuous", smooth=0., categories=levels).fit(x, y)
        for key in queries:
            peers = [v for a, v in zip(source, y) if a == key or (a != a and key != key)]
            expected = sum(peers) / len(peers) if peers else 10.
            cases += 1
            try:
                wrong += int(enc.transform([[key]])[0, 0] != expected)
            except (TypeError, ValueError, OverflowError):
                rejected += 1
    print(f"{cases} individual target queries, {rejected} rejected, {wrong} wrong answers")
    return rejected + wrong


def check_joins():
    # Both extremes can fit even when the middle reading cannot. Include
    # isolated exact multiples above 2**53 and both signs of the weight.
    cases = accepted = wrong = 0
    for power, offset, weight, csr in product(range(52, 64), range(-5, 6), (-1, 1, 2, 3), (False, True)):
        source = 2**power + offset
        value = weight * source
        if not -(2**63) <= value < 2**64:
            continue
        fits = value % (1 << max(0, abs(value).bit_length() - 53)) == 0
        extra = np.zeros((1, 1), np.float32)
        zero = sparse.csr_matrix(extra) if csr else extra
        model = FeatureUnion([("keys", "passthrough"), ("extra", FunctionTransformer(lambda _: zero))],
                             transformer_weights={"keys": weight})
        cases += 1
        try:
            z = model.fit_transform(np.array([[source]], dtype=np.uint64))
        except ValueError:
            wrong += fits
            continue
        accepted += 1
        wrong += not fits or z[0, 0].item() != value or sparse.issparse(z) != csr
    print(f"{cases} weighted promotions, {accepted} accepted, {wrong} wrong decisions or products")
    return wrong


if __name__ == "__main__":
    errors = check_gathers() + check_targets() + check_query_keys() + check_joins()
    assert not errors
