"""Check declared encoders against source keys and exhaustive warning preimages."""
from collections import defaultdict
from itertools import chain, combinations, permutations, product
import pickle
import warnings

import numpy as np

from sklearn_rust import ColumnTransformer, MultiLabelBinarizer, OneHotEncoder, OrdinalEncoder


def subsets(values):
    return chain.from_iterable(combinations(values, n) for n in range(len(values) + 1))


def vocabularies():
    # Include at least one key outside the training grid. Probe *both*
    # neighbors of every missing grid point, including undeclared ones.
    for dtype, exponent in [(np.float16, 11), (np.float32, 24), (np.float64, 53), (np.float64, 63)]:
        for sign in (1, -1):
            if sign == -1 and exponent == 63:
                continue
            probe = sorted(sign * (2**exponent + i) for i in range(7))
            for keys in subsets(probe[:6]):
                if any(k % 2 for k in keys):
                    yield np.array([[sign * 2**exponent]], dtype=dtype), keys, probe
    for dtype in (np.int8, np.uint16, np.int32, np.int64):
        probe = [False, True, 1.5, 2, 2**63 + 1, 2**64 - 1]
        for keys in subsets(probe):
            if keys and keys != (2,):
                yield np.array([[1]], dtype=dtype), keys, probe
    for dtype in ("S1", "S2", object):
        probe = [b"a", b"a\0", b"abc", b"b", b"ab"]
        for n in range(1, 5):
            for keys in permutations(probe[:4], n):
                yield np.array([[b"a"]], dtype=dtype), keys, probe


def same_keys(actual, expected):
    return len(actual) == len(expected) and all(
        type(a) is type(b) and a == b for a, b in zip(actual, expected))


def check_declarations():
    fits = rejected = rows = wrong = axes = inverses = masks = renamed = 0
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "Found unknown categories", UserWarning)
        for train, keys, probe in vocabularies():
            query = np.array(probe, dtype=object)[:, None]
            codes = [keys.index(x) if x in keys else -1 for x in probe]
            for drop in ("ordinal", None, "first", "if_binary"):
                fits += 1
                if drop == "ordinal":
                    source = OrdinalEncoder(categories=[keys], handle_unknown="use_encoded_value",
                                            unknown_value=-1)
                else:
                    hot = OneHotEncoder(categories=[keys], handle_unknown="ignore", drop=drop)
                    source = ColumnTransformer([("key", hot, [0])], sparse_threshold=1.)
                try:
                    model = pickle.loads(pickle.dumps(source.fit(train)))
                except (ValueError, TypeError, OverflowError):
                    rejected += 1
                    continue
                rows += len(probe)
                z = model.transform(query)
                if drop == "ordinal":
                    encoder = model
                    wrong += sum(z[:, 0] != codes)
                    decoded = [None if j < 0 else keys[j] for j in codes]
                else:
                    encoder = model.transformers_[0][1]
                    skip = int(drop == "first" or (drop == "if_binary" and len(keys) == 2))
                    visible = keys[skip:]
                    expected = [[x == v for v in visible] for x in probe]
                    actual = z.toarray() if hasattr(z, "toarray") else z
                    wrong += sum(a != b for a, b in zip(actual.tolist(), expected, strict=True))
                    decoded = [keys[j] if j >= 0 else keys[0] if skip else None for j in codes]
                    part = model.inverse_transform(z, partial=True)
                    masks += sum(part.missing[:, 0] != [x not in visible for x in probe])
                    before = model.get_feature_names_out()
                    encoder.categories_[0] = np.full(len(keys), "edited", dtype=object)
                    renamed += sum(before != model.get_feature_names_out())
                    axes += before.tolist() != [f"key__x0_{v}" for v in visible]
                inverses += not same_keys(encoder.inverse_transform(z)[:, 0].tolist(), decoded)
                if drop == "ordinal":
                    axes += not same_keys(encoder.categories_[0].tolist(), keys)
    print(f"{fits} fits, {rejected} rejections; {rows} returned rows, {wrong} wrong encodings, "
          f"{masks} wrong masks; {axes} wrong axes, {inverses} wrong inverse batches; "
          f"{renamed} columns renamed by report edits")
    return rejected + wrong + masks + axes + inverses + renamed


def check_field_warnings():
    # Group whole batches by the observable indicators AND the warning.
    # Within each group, collect the possible membership bits at each row.
    batches = cells = ambiguous = 0
    for width, drop, size in product(range(1, 4), (None, "first", "if_binary"), range(1, 5)):
        keys = list(reversed(range(width)))
        model = OneHotEncoder(categories=[keys], drop=drop, handle_unknown="warn",
                              sparse_output=False).fit(np.array([[0]], dtype=object))
        groups = defaultdict(lambda: [set() for _ in range(size)])
        for batch in product(range(-2, width), repeat=size):
            with warnings.catch_warnings(record=True) as messages:
                warnings.simplefilter("always")
                bits = model.transform([[x] for x in batch])
            warned = any(x not in keys for x in batch)
            assert len(messages) == int(warned)
            group = groups[tuple(map(tuple, bits)), warned]
            for x, choices in zip(batch, group):
                choices.add(x in keys)
            batches += 1
        dropped = drop == "first" or (drop == "if_binary" and width == 2)
        for (bits, warned), group in groups.items():
            blank = [not any(row) for row in bits]
            for empty, choices in zip(blank, group):
                assert (len(choices) == 2) == (dropped and warned and empty and sum(blank) > 1)
                cells += 1
                ambiguous += len(choices) == 2
    print(f"{batches} one-hot batches; {cells} observable row decisions, {ambiguous} ambiguous")


def check_transfer():
    axes = list(subsets([2, 1, 0]))
    batches = list(product(axes, repeat=3))
    rows = list(chain.from_iterable(batches))
    models = {axis: MultiLabelBinarizer(classes=axis, sparse_output=True).fit(None) for axis in axes}
    placements = defaultdict(set)
    plans = different = gained = 0
    for old, encoder in models.items():
        decoded = []
        misses = []
        for batch in batches:
            with warnings.catch_warnings(record=True) as messages:
                warnings.simplefilter("always")
                z = encoder.transform(batch)
            decoded.extend(encoder.inverse_transform(z))
            lost = sorted(set(chain.from_iterable(batch)).difference(old))
            assert [str(m.message) for m in messages] == (
                [f"unknown class(es) {lost} will be ignored"] if lost else [])
            misses.append(lost)
            for x in lost:
                signature = old, tuple(z.indptr), tuple(z.indices), tuple(lost), x
                placements[signature].add(tuple(x in row for row in batch))
        for new, target in models.items():
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", "unknown class", UserWarning)
                direct = target.transform(rows)
                replay = target.transform(decoded)
            changed = (direct != replay).getnnz(axis=1).reshape(-1, 3).any(axis=1)
            assert changed.tolist() == [bool(set(new).intersection(xs)) for xs in misses]
            gain = (direct.getnnz(axis=1) > 0) & (np.array(list(map(len, decoded))) == 0)
            assert gain.tolist() == [not set(old).intersection(r) and bool(set(new).intersection(r))
                                     for r in rows]
            plans += len(batches)
            different += changed.sum()
            gained += gain.sum()
    possible = {p for p in product([False, True], repeat=3) if any(p)}
    assert all(observed == possible for observed in placements.values())
    print(f"{plans} multilabel transfers; {different} changed, {gained} blank rows gained entries; "
          f"{len(placements)} missed-label cases each allow all {len(possible)} nonempty placements")


if __name__ == "__main__":
    errors = check_declarations()
    check_field_warnings()
    check_transfer()
    assert not errors
