"""Compare streamed CSR coordinates with literal rows, including stored zeros."""
import argparse
from itertools import product
import json
from pathlib import Path
import subprocess

import numpy as np
from sklearn.utils import murmurhash3_32

from sklearn_rust import DictVectorizer, FeatureHasher, HashingVectorizer


WORDS = ("cat", "dog", "apple", "bee", "kiwi", "café")
WEIGHTS = (1., 1., 0., .25, -1., -0.)
AXIS = (0, 1, 3, 4, 5)
DOCS = [xs for n in range(6) for xs in product(range(len(WORDS)), repeat=n)]


def queries():
    # Small batches also force the first and last offset to be checked
    # repeatedly. Some start with the same column the prior batch ended on.
    for width, signed in [(len(AXIS), None), *product((1, 3, 5), (False, True))]:
        table = () if signed is None else tuple(
            2 * (abs(h) % width) + int(not signed or h >= 0)
            for h in map(murmurhash3_32, WORDS)
        )
        for i in range(0, len(DOCS), 64):
            yield width, signed, table, DOCS[i:i + 64]


def lean_rows():
    def line(table, docs):
        header = ",".join(map(str, table)) or "-"
        return " ".join([header, *("".join(map(str, xs)) or "-" for xs in docs)])

    payload = "".join(line(table, docs) + "\n" for _, _, table, docs in queries())
    worker = Path(__file__).with_suffix(".lean")
    run = subprocess.run(["lake", "env", "lean", "--run", str(worker)], input=payload,
                         stdout=subprocess.PIPE, text=True, check=True, timeout=90)
    return map(json.loads, run.stdout.splitlines())


def entries(table, xs, policy):
    if not table:
        return {j: xs.count(t) if t else -0. for j, t in enumerate(AXIS) if t in xs}
    row = {}
    for t in xs:
        col, positive = divmod(table[t], 2)
        sign = 1 if positive else -1
        if policy == "binary":
            row[col] = 1
        elif policy == "trace":
            row[col] = row.get(col, 0) * 7 + t + 1
        elif policy == "counts":
            row[col] = row.get(col, 0) + sign
        elif WEIGHTS[t]:
            row[col] = row.get(col, 0) + int(sign * WEIGHTS[t])
    return row


def parts(table, docs, policy):
    ptr, cols, values = [0], [], []
    for xs in docs:
        for col, value in sorted(entries(table, xs, policy).items()):
            cols.append(col)
            values.append(value)
        ptr.append(len(cols))
    return [ptr, cols, values]


def matrix(docs, policy, width, signed):
    if policy == "dictionary":
        model = DictVectorizer().fit([{str(t): 1. for t in AXIS}])
        return model.transform({str(t): xs.count(t) if t else -0. for t in set(xs)} for xs in docs)
    opts = dict(n_features=width, alternate_sign=signed)
    if policy == "pairs":
        model = FeatureHasher(**opts, input_type="pair", dtype=np.int32)
        return model.transform(((WORDS[t], WEIGHTS[t]) for t in xs) for xs in docs)
    model = HashingVectorizer(**opts, binary=policy == "binary", norm=None)
    return model.transform(" ".join(WORDS[t] for t in xs) for xs in docs)


def check_rows(lean):
    answers = lean_rows() if lean else None
    rows = offsets = slots = zeros = traces = 0
    for width, signed, table, docs in queries():
        policies = ("counts", "binary", "pairs", "trace") if table else ("dictionary",)
        for policy in policies:
            expected = parts(table, docs, policy)
            if answers is not None:
                assert next(answers) == expected, (policy, table, docs[0])
            if policy == "trace":
                traces += len(expected[1])
                continue
            actual = matrix(docs, policy, width, signed)
            assert actual.shape == (len(docs), width) and actual.has_canonical_format
            assert actual.indptr.tolist() == expected[0] and actual.indices.tolist() == expected[1]
            dtype = np.int32 if policy == "pairs" else np.float64
            assert actual.dtype == dtype
            assert actual.data.tobytes() == np.asarray(expected[2], dtype=dtype).tobytes()
            rows += len(docs)
            offsets += len(expected[0])
            slots += actual.nnz
            zeros += expected[2].count(0)
    print(f"{rows} rows, {offsets} offsets, {slots} stored cells ({zeros} zero)")
    if answers is not None:
        assert next(answers, None) is None
        print(f"Lean matches all batches and {traces} ordered bucket traces")


def same(a, b):
    if type(a) is not type(b) or a.dtype != b.dtype or a.shape != b.shape:
        return False
    if isinstance(a, np.ndarray):
        return a.tobytes() == b.tobytes()
    return all(getattr(a, key).tobytes() == getattr(b, key).tobytes()
               for key in ("indptr", "indices", "data"))


def changed(model, rows, when, edit):
    control = model.transform(rows)

    def source():
        for i, row in enumerate(rows):
            if when == i:
                model.set_params(**edit)
            yield row
        if when == len(rows):
            model.set_params(**edit)

    try:
        result = model.transform(source())
    except (AttributeError, UnicodeDecodeError):
        return True
    return not same(result, control)


def hash_settings():
    docs = [s.encode() for s in ("cat dog", "", "cat dog dog", "café")]
    pairs = [{"cat": 1., "dog": 1.}, {}, {"cat": -0.}, {"cat": 1., "dog": 2.}]
    total = wrong = 0
    for sparse, when, dtype in product((True, False), range(5), (np.float32, np.float64)):
        opts = dict(sparse_output=sparse, dtype=dtype)
        for width, signed in product((1, 3), (True, False)):
            m = FeatureHasher(width, alternate_sign=signed, **opts)
            wrong += changed(m, pairs, when, dict(sparse_output=not sparse))
            total += 1
        for analyzer, norm, binary in product(("word", str.split), (None, "l1", "l2"), (True, False)):
            for edit in (dict(norm=None if norm else "l2"), dict(encoding="ascii"),
                         dict(sparse_output=not sparse)):
                m = HashingVectorizer(n_features=3, analyzer=analyzer, norm=norm, binary=binary, **opts)
                wrong += changed(m, docs, when, edit)
                total += 1
    print(f"{total} hash setting edits; {wrong} changed results or errors")
    return wrong


def nested_rows():
    def reused(rows):
        tags = []
        for row in rows:
            tags[:] = row["tag"]
            yield {"tag": tags, "tag=red": -1., "count": row["count"]}
        tags.clear()

    cases = ([], ["red"], ["blue"], ["red", "red"], ["blue", "red"])
    total = wrong = 0
    for tags in product(cases, repeat=3):
        rows = [{"tag": t, "tag=red": -1., "count": v} for t, v in zip(tags, (-0., .5, 1.))]
        for sort, sparse in product((False, True), repeat=2):
            opts = dict(sort=sort, sparse=sparse)
            ref = DictVectorizer(**opts)
            expected = ref.fit_transform(rows)
            for combined in (True, False):
                m = DictVectorizer(**opts)
                if combined:
                    result = m.fit_transform(reused(rows))
                else:
                    result = m.fit(reused(rows)).transform(reused(rows))
                wrong += not same(result, expected) or m.vocabulary_ != ref.vocabulary_
                total += 1
    print(f"{total} dictionary fits with reused tags; {wrong} changed values or vocabularies")
    return wrong


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lean", action="store_true", help="also run the built HashRows model")
    check_rows(parser.parse_args().lean)
    errors = hash_settings() + nested_rows()
    assert errors == 0
