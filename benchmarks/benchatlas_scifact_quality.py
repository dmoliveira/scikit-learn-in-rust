"""Replay the two frozen rankings; report relevant hits and paired query uncertainty."""
import argparse
import json
from pathlib import Path

from benchatlas_bm25 import K, TfidfTransformer, bm25, cases, digest, full_sort, quality, threadpool_limits
import numpy as np


def summarize(counts, truth, refs):
    discount = 1 / np.log2(np.arange(2, K + 2))
    ideal = np.sort(truth, axis=1)[:, :-K-1:-1] @ discount
    grades = [np.take_along_axis(truth, refs[name][1], axis=1) for name in ("tfidf", "bm25")]
    old, new = [(g @ discount) / ideal for g in grades]
    delta = new - old
    hits = {}
    for k in (1, 3, 10):
        a, b = [(g[:, :k] > 0).any(axis=1) for g in grades]
        hits[k] = dict(both=int((a & b).sum()), gained=int((~a & b).sum()),
                       lost=int((a & ~b).sum()), neither=int((~a & ~b).sum()))

    # Two pairs of queries share count vectors. Keep identical inputs
    # together while preserving query weighting in the mean difference.
    q = counts.tocsr(copy=True)
    q.sort_indices()
    groups = {}
    for i, (start, stop) in enumerate(zip(q.indptr, q.indptr[1:])):
        key = (q.indices[start:stop].tobytes(), q.data[start:stop].tobytes())
        groups.setdefault(key, []).append(delta[i])
    sizes = np.array(list(map(len, groups.values())))
    sums = np.array(list(map(sum, groups.values())))
    rng = np.random.default_rng(733)
    draw = rng.integers(len(groups), size=(10_000, len(groups)))
    differences = sums[draw].sum(axis=1) / sizes[draw].sum(axis=1)
    return dict(hits=hits, distinct_inputs=len(groups), mean_difference=float(delta.mean()),
                interval=np.percentile(differences, [2.5, 97.5]).tolist(), delta_sha256=digest(delta))


def replay(atlas, recording):
    with recording.open() as source:
        header = json.loads(next(source))
    case, = cases(atlas, "beir", ["retrieve"])
    model = TfidfTransformer(sublinear_tf=True)
    docs = model.fit_transform(case.x)
    refs = dict(tfidf=full_sort(model.transform(case.q), docs.T),
                bm25=full_sort(case.q, bm25(case.x)))
    if (digest(case.truth) != header["truth_sha256"] or quality(case, refs) != header["quality"]
            or {k: digest(v[1]) for k, v in refs.items()} != header["expected"]):
        raise ValueError("different judgments or rankings")
    result = summarize(case.q, case.truth, refs)
    if result["delta_sha256"] != header["quality"]["delta_sha256"]:
        raise ValueError("different query score changes")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("atlas", type=Path)
    parser.add_argument("recording", type=Path)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        print(json.dumps(replay(args.atlas, args.recording), allow_nan=False, indent=2))
