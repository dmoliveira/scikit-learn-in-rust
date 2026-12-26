"""Fixed SciFact BM25 and TF-IDF: full sorts vs indexed queries on the v9 counts."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import pickle
import platform
import random
import subprocess
import sys
import warnings

from workload_curve import cpu_name, engine_orders, measure
from benchatlas import cases, worker
from benchatlas_press import load, runner_hash as press_hash
from benchatlas_retrieval import runner_hash as retrieval_hash
from benchatlas_search import digest
import numpy as np
import scipy
import sklearn
from sklearn.feature_extraction.text import TfidfTransformer
from threadpoolctl import threadpool_limits


SCREEN = Path(__file__).resolve().parents[1] / "docs/research/benchatlas-v9/screen.jsonl"
K = 10
ENGINES = ("full", "sklearn", "prior", "index", "bm25_full", "bm25")


def runner_hash():
    return sha256(Path(__file__).read_bytes() + bytes.fromhex(press_hash() + retrieval_hash())).hexdigest()


def bm25(x):
    # Independent v9 control. Fit corpus statistics without queries or judgments.
    df = np.asarray((x > 0).sum(axis=0)).ravel()
    lengths = np.asarray(x.sum(axis=1)).ravel()
    docs = x.copy()
    offset = 1.2 * (.25 + .75 * lengths / lengths.mean())
    docs.data *= 2.2 / (docs.data + np.repeat(offset, np.diff(docs.indptr)))
    docs.data *= np.log((x.shape[0] + 1) / (df[docs.indices] + .5))
    return docs.T


def full_sort(q, docs):
    scores = (q @ docs).toarray()
    ids = np.argsort(-scores, axis=1, kind="stable")[:, :K]
    return np.take_along_axis(scores, ids, axis=1), ids


def run(cfg):
    engine = cfg["engine"]
    api, identity = load(cfg["install"])
    if cfg["install"]:
        from sklearn_rust.feature_extraction import _counts
    if engine == "bm25":
        from sklearn_rust.feature_extraction import BM25Index
    x, _, q = worker.unpack(sys.stdin.buffer, cfg)
    indexed = engine in ("prior", "index", "bm25")

    def build():
        if engine == "bm25":
            return BM25Index(x)
        if engine == "bm25_full":
            return None, bm25(x)
        model = (TfidfTransformer(sublinear_tf=True) if engine == "sklearn" else
                 api.TfidfTransformer(sublinear_tf=True, sparse_output=True))
        if indexed:
            return model.fit_index(x)
        return model, model.fit_transform(x).T

    def query(index):
        if indexed:
            return index.top_k(q, K)
        model, docs = index
        return full_sort(q if model is None else model.transform(q), docs)

    def time(fn):
        return measure(fn, cfg["repeats"], record_cpu=True)

    fit, index = time(build)
    predict, (scores, ids) = time(lambda: query(index))
    del index
    total, (check, ranked) = time(lambda: query(build()))
    np.testing.assert_array_equal(ids, ranked)
    np.testing.assert_array_equal(scores, check)
    phases = {}
    if cfg["install"]:
        phases["prepare"], counts = time(lambda: _counts(x))
        if engine == "bm25":
            phases["weight_index"], _ = time(lambda: api._native.TfidfPostings.bm25(counts))
        else:
            model = api.TfidfTransformer(sublinear_tf=True, sparse_output=True)
            phases["idf"], native = time(lambda: api._native.Tfidf(counts, model._weighting()))
            phases["transform"], _ = time(lambda: native.transform(counts, True))
            phases["weight_index"], _ = time(lambda: native.index(counts))
    # Measure a freshly built snapshot outside all clocks and RSS samples.
    size = len(pickle.dumps(build(), protocol=5))
    record = dict(identity=identity, fit=fit, predict=predict, total=total, phases=phases,
                  serialized_bytes=size)
    sys.stdout.buffer.write(json.dumps(record, allow_nan=False).encode() + b"\n")
    sys.stdout.buffer.write(np.asarray([scores, ids], dtype="<f8").tobytes())


def quality(case, refs):
    discount = 1 / np.log2(np.arange(2, K + 2))
    ideal = np.sort(case.truth, axis=1)[:, :-K-1:-1] @ discount
    def ndcg(ids):
        return (np.take_along_axis(case.truth, ids, axis=1) @ discount) / ideal
    a, b = (refs[recipe][1] for recipe in ("tfidf", "bm25"))
    delta = ndcg(b) - ndcg(a)
    return dict(tfidf=case.evaluate(a)["score"], bm25=case.evaluate(b)["score"],
                better=int((delta > 0).sum()), tied=int((delta == 0).sum()),
                worse=int((delta < 0).sum()), changed_first=int((a[:, 0] != b[:, 0]).sum()),
                changed_lists=int((a != b).any(axis=1).sum()),
                changed_sets=int((np.sort(a) != np.sort(b)).any(axis=1).sum()),
                mean_gain=float(delta[delta > 0].mean()), mean_loss=float(-delta[delta < 0].mean()),
                delta_sha256=digest(delta))


def compare(args, out):
    case, = cases(args.atlas, "beir", ["retrieve"])
    payload, sizes = worker.pack(case)
    screen = SCREEN.read_bytes()
    frozen, = (r for r in map(json.loads, screen.splitlines()[1:]) if r["name"] == "beir")
    inputs = dict(sha256=sha256(payload).hexdigest(), truth_sha256=digest(case.truth),
                  nnz=sizes, shape=[*case.x.shape, case.q.shape[0]], source=case.source,
                  options=dict(sublinear_tf=True))
    if any(frozen[k] != v for k, v in inputs.items()):
        raise ValueError("SciFact differs from v9")
    model = TfidfTransformer(**inputs["options"])
    docs = model.fit_transform(case.x)
    refs = dict(tfidf=full_sort(model.transform(case.q), docs.T),
                bm25=full_sort(case.q, bm25(case.x)))
    scores = quality(case, refs)
    if (scores["bm25"] != frozen["naive"] or scores["tfidf"] != frozen["quality"]["rust"]["score"]
            or digest(refs["tfidf"][1]) != frozen["quality"]["rust"]["sha256"]):
        raise ValueError("reference rankings differ from v9")
    runner = runner_hash()
    header = dict(**inputs, threads=1, rounds=6, repeats=3, k=K, k1=1.2, b=.75,
                  python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                  sklearn=sklearn.__version__, cpu=cpu_name(), host=platform.platform(),
                  runner_sha256=runner, screen_sha256=sha256(screen).hexdigest(), quality=scores,
                  expected={k: digest(v[1]) for k, v in refs.items()},
                  baseline_revision=args.old_revision, candidate_revision=args.new_revision)
    print(json.dumps(header, allow_nan=False), file=out, flush=True)
    identities = {}
    for i, order in enumerate(engine_orders(ENGINES, 6, random.Random(733), True), 1):
        results = {}
        for engine in order:
            install = ("baseline" if engine in ("prior", "full") else
                       "rust" if engine in ("index", "bm25") else None)
            cfg = dict(engine=engine, install=str(getattr(args, install).resolve()) if install else None,
                       shape=inputs["shape"], targets=None, nnz=sizes, repeats=header["repeats"])
            raw = subprocess.check_output([sys.executable, "-B", __file__, "--worker", json.dumps(cfg)],
                                          input=payload, timeout=180)
            rec, values = raw.split(b"\n", 1)
            r = results[engine] = json.loads(rec)
            if identities.setdefault(install, r["identity"]) != r["identity"]:
                raise ValueError("changed installation")
            expected, ids = refs["bm25" if engine.startswith("bm25") else "tfidf"]
            actual, ranked = np.frombuffer(values, dtype="<f8").reshape(2, *ids.shape)
            np.testing.assert_array_equal(ranked, ids)
            np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-14)
            r.update(ids_sha256=digest(ranked), scores_sha256=digest(actual),
                     max_score_gap=float(np.max(abs(actual - expected))))
        if identities["baseline"][0] == identities["rust"][0] or runner_hash() != runner:
            raise ValueError("identical wheels or modified runner")
        print(json.dumps(dict(round=i, results=results), allow_nan=False), file=out, flush=True)
        print(i, {k: round(v["total"]["cpu_median_ms"], 3) for k, v in results.items()},
              file=sys.stderr, flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.simplefilter("error")
        if sys.argv[1:2] == ["--worker"]:
            run(json.loads(sys.argv[2]))
            sys.exit()
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("atlas", type=Path)
        for option in ("--baseline", "--rust", "--output"):
            parser.add_argument(option, type=Path, required=True)
        parser.add_argument("--old-revision", required=True)
        parser.add_argument("--new-revision", required=True)
        args = parser.parse_args()
        with args.output.open("x") as out:
            compare(args, out)
