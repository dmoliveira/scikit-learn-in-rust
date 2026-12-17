"""Check grouped codes against pairwise counts and independent inverse preimages."""
from itertools import product
import pickle
import warnings

import numpy as np
from scipy.sparse import coo_matrix, csc_matrix, csr_matrix

from sklearn_rust import ColumnTransformer, OneHotEncoder, OrdinalEncoder, TargetEncoder


POOL = "infrequent_sklearn"
IDS = [2**64 - i for i in (2, 4, 1, 3)]


def column(values):
    return np.array(values, dtype=object)[:, None]


def reload(model):
    return pickle.loads(pickle.dumps(model))


def same_keys(actual, expected):
    # Float-promoted comparisons can equate two neighboring integers.
    return all(type(a) is type(b) and a == b for a, b in zip(actual, expected, strict=True))


def check_learned():
    fits = cells = 0
    for counts, cap in product(product(range(4), repeat=4), range(1, 6)):
        # Interleave runs. A dropped ID is absent from this vocabulary,
        # whereas a zero-count declared ID can still compete for a slot.
        rows = [x for r in range(3) for x, n in zip(IDS, counts) if n > r]
        if not rows:
            continue
        levels = sorted(set(rows))
        winners = sorted((x for x in levels if rows.count(x) >= 2),
                         key=lambda x: (rows.count(x), x), reverse=True)[:cap-1]
        kept = sorted(winners)
        rare = [x for x in levels if x not in kept]
        train = np.array(rows, dtype=np.uint64)[:, None]
        opts = dict(min_frequency=2, max_categories=cap)
        ordinal = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1, **opts).fit(train)
        hot = OneHotEncoder(handle_unknown="infrequent_if_exist", **opts).fit(train)
        for model in (ordinal, hot):
            assert same_keys(model.categories_[0].tolist(), levels)
            group = model.infrequent_categories_[0]
            assert (group is None) == (not rare)
            if rare:
                assert same_keys(group.tolist(), rare)
        codes = [kept.index(x) if x in kept else len(kept) if x in rare else -1 for x in IDS]
        assert ordinal.transform(column(IDS))[:, 0].tolist() == codes
        indicators = [[int(x == k) for k in kept] + ([int(x not in kept)] if rare else []) for x in IDS]
        assert hot.transform(column(IDS)).toarray().tolist() == indicators
        fits += 2
        cells += len(IDS) * (1 + len(indicators[0]))
    print(f"{fits} learned fits; {cells} ordinal and indicator cells")


def check_ordinal():
    fits = probes = split_ties = separate = 0
    query = column([*IDS, np.nan, -9])
    for counts, minimum, cap in product(product(range(3), repeat=4),
                                        (None, 1, 2, .25, np.nextafter(.25, 1.)), range(1, 6)):
        # An undeclared row and the missing marker affect the denominator
        # but neither competes for a position in the ordinary vocabulary.
        train = column([x for x, n in zip(IDS, counts) for _ in range(n)] + [-8, np.nan])
        threshold = (minimum or 0) if minimum in (None, 1, 2) else minimum * len(train)
        keys = list(zip(counts, range(4)))
        kept = [i for n, i in keys if n >= threshold and sum(k > (n, i) for k in keys) < cap-1]
        rare = [i for i in range(4) if i not in kept]
        split_ties += any(counts[i] == counts[j] for i in kept for j in rare)
        codes = [kept.index(i) if i in kept else len(kept) for i in range(4)]
        for unknown, missing in product((-1, 4), (-1, -2, 4)):
            opts = dict(categories=[[*IDS, np.nan]], min_frequency=minimum, max_categories=cap,
                        handle_unknown="use_encoded_value", unknown_value=unknown,
                        encoded_missing_value=missing, dtype=np.int8)
            model = reload(OrdinalEncoder(**opts).fit(train))
            z = model.transform(query)
            assert z[:, 0].tolist() == [*codes, missing, unknown]
            members = model.infrequent_categories_[0]
            assert (members is None) == (not rare)
            if rare:
                assert same_keys(members.tolist(), [IDS[i] for i in rare])
            decoded = model.inverse_transform(z)[:, 0].tolist()
            assert same_keys(decoded[:4], [x if i in kept else POOL for i, x in enumerate(IDS)])
            markers = decoded[4] is not None and np.isnan(decoded[4]) and decoded[5] is None
            assert markers == (unknown != missing and (bool(rare) or unknown != len(IDS)))
            fits += 1
            separate += int(markers)
            probes += len(z)
    print(f"{fits} ordinal reloads, {probes} codes, {separate} distinguish both markers; "
          f"{split_ties} selection cases split a tie before varying markers")


def check_blocks():
    fits = rejected = probes = ambiguous = singleton = forced = 0
    # Each subset occurs as the rare set. Include a real null, the pool
    # caption as a literal, a trailing zero and equal-looking IDs.
    axes = [IDS, [POOL, "a\0", None, "a"], [True, 2, False, 2**53+1]]
    for axis, mask, policy in product(axes, product((False, True), repeat=4),
                                      ("error", "ignore", "infrequent_if_exist", "warn")):
        train = column(axis + [x for x, low in zip(axis, mask) if not low])
        rare = [i for i in range(4) if mask[i]]
        blocks = [[i] for i in range(4) if not mask[i]] + ([rare] if rare else [])
        tokens = [POOL if b == rare else axis[b[0]] for b in blocks]
        # Two distinct admissible misses prevent a blank from identifying
        # an unknown key merely because the probe set is too small.
        query = column(axis + ([] if policy == "error" else [-1, -2]))
        for drop in (None, "first", "if_binary", *[[x] for x in axis]):
            step = OneHotEncoder(categories=[axis], min_frequency=2, drop=drop, handle_unknown=policy)
            if isinstance(drop, list):
                i = axis.index(drop[0])
                if mask[i]:
                    with np.testing.assert_raises_regex(ValueError, "infrequent"):
                        step.fit(train)
                    rejected += 1
                    continue
                omit = blocks.index([i])
            else:
                omit = 0 if drop == "first" or drop == "if_binary" and len(blocks) == 2 else None
            model = reload(ColumnTransformer([("field", step, [0])], sparse_threshold=1.).fit(train))
            fitted = model.transformers_[0][1]
            expected = None if omit is None else blocks[omit][0]
            if drop is None:
                assert fitted.drop_idx_ is None
            else:
                assert fitted.drop_idx_.tolist() == [expected]
            visible = [k for k in range(len(blocks)) if k != omit]
            assert fitted.get_feature_names_out().tolist() == [f"x0_{tokens[k]}" for k in visible]
            routes = policy in ("warn", "infrequent_if_exist") and bool(rare)
            # Probe each indicator as a set of raw keys, not via the
            # fitted codes, the decoder or the reported group positions.
            bits = [tuple(i in blocks[k] or (i >= 4 and routes and blocks[k] == rare)
                          for k in visible) for i in range(len(query))]
            with warnings.catch_warnings(record=True) as messages:
                warnings.simplefilter("always")
                result = model.transform(query)
            alerts = [str(w.message) for w in messages if issubclass(w.category, UserWarning)]
            assert len(alerts) == int(policy != "error" and (policy == "warn" or drop is not None))
            if alerts:
                assert ("infrequent category" in alerts[0]) == routes
            raw = np.asarray(bits, dtype=float)
            np.testing.assert_array_equal(result.toarray() if hasattr(result, "toarray") else result, raw)
            decoded = [tokens[visible[row.index(True)]] if any(row) else
                       None if omit is None else tokens[omit] for row in bits]
            assert same_keys(fitted.inverse_transform(raw)[:, 0].tolist(), decoded)
            # Enumerate all explanations of each block. A singleton pool
            # can be uniquely identified but still has no saved literal.
            alternatives = [bits.count(row) > 1 for row in bits]
            lost = [other or i in rare for i, other in enumerate(alternatives)]
            values = [None if miss else axis[i] for i, miss in enumerate(lost)]
            for layout in (raw, csr_matrix(raw), csc_matrix(raw), coo_matrix(raw)):
                part = model.inverse_transform(layout, partial=True)
                assert part.missing[:, 0].tolist() == lost
                assert same_keys(part.values[:, 0].tolist(), values)
                probes += len(bits)
                ambiguous += sum(alternatives)
                singleton += sum(lost) - sum(alternatives)
                forced += len(bits) - sum(lost)
            fits += 1
    print(f"{fits} reloaded blocks, {rejected} pooled baselines rejected; {probes} partial cells: "
          f"{forced} literals, {ambiguous} ambiguous, {singleton} unambiguous singleton losses")


def check_precision():
    fits = rejected = wrong = held = later = 0
    for dtype, low, high, extra in product((np.float16, np.float32, np.float64),
                                          (.1, .125, .19), (.2, .25, .33),
                                          ([], [True], [None], [2**53+1], [True, 2**53+1, None])):
        x = np.array([low, high] * 2, dtype=dtype)[:, None]
        levels = [[low, high, *extra]]
        for drop in (None, [low], [high]):
            model = OneHotEncoder(categories=levels, min_frequency=2, handle_unknown="infrequent_if_exist",
                                  drop=drop, sparse_output=False)
            fits += 1
            try:
                z = model.fit_transform(x)
            except ValueError:
                rejected += 1
                continue
            visible = [v for v in (low, high) if [v] != drop] + ([POOL] if extra else [])
            expected = [[int(v == k) for k in visible] for v in (low, high) * 2]
            wrong += sum(a != b for a, b in zip(z.tolist(), expected, strict=True))
        enc = TargetEncoder(categories=levels, target_type="continuous", smooth=0., cv=2, shuffle=False)
        train = enc.fit_transform(x, [0., 10., 2., 8.])
        held += int(np.count_nonzero(train[:, 0] != [2., 8., 0., 10.]))
        query = [[v] for v in [*x[:2, 0].tolist(), *extra]]
        expected = [1., 9.] + [5.] * len(extra)
        later += int(np.count_nonzero(enc.transform(query)[:, 0] != expected))
    print(f"{fits} precision fits, {rejected} rejected, {wrong} wrong indicator rows; "
          f"{fits//3} target fits, {held} wrong held rows, {later} wrong queries")
    assert not (rejected or wrong or held or later)


if __name__ == "__main__":
    check_learned()
    check_ordinal()
    check_blocks()
    check_precision()
