"""Small vision, audio, graph and retrieval tracks with common features."""
import csv
import gzip
from io import BytesIO, TextIOWrapper
import json
import tarfile
from time import perf_counter
from zipfile import ZipFile

import numpy as np
from scipy.io import wavfile
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import CountVectorizer

from .case import Case, standardize


def digits(path, info):
    data = np.loadtxt(path, delimiter=",")
    x, _ = standardize(data[:, :-1], data[:1, :-1])
    for seed in (42, 43, 44):
        yield Case("digits", "cluster", "ari", x, None, x, data[:, -1],
                   dict(info, split="full-set clustering; labels only for ARI"),
                   tag=f"seed{seed}", seed=seed)


def mnist(path, info):
    with path.open("rb") as f:
        for line in f:
            if line.strip().lower() == b"@data":
                break
        data = np.loadtxt(f, delimiter=",", dtype=np.uint8)
    if data.shape != (70000, 785):
        raise ValueError("unexpected MNIST dimensions")
    x, q = data[:60000, :-1] / 255., data[60000:, :-1] / 255.
    truth = data[60000:, -1]
    info.update(split="official 60k/10k, labels only for ARI")
    yield Case("mnist", "cluster", "ari", x, None, q, truth, info, tag="pixels")
    start = perf_counter()
    pca = PCA(n_components=32, svd_solver="randomized", random_state=42).fit(x)
    train = pca.transform(x)
    projected = pca.transform(q)
    elapsed = 1000 * (perf_counter() - start)
    error = np.mean((pca.inverse_transform(projected) - q) ** 2)
    yield Case("mnist", "cluster", "ari", train, None, projected, truth,
               dict(info, reconstruction_mse=error, shared_pca_ms=elapsed), tag="PCA32")


def cifar(path, info):
    batches = {}
    with tarfile.open(path, "r|gz") as archive:
        for member in archive:
            if member.name.endswith(".bin"):
                batch = np.frombuffer(archive.extractfile(member).read(), dtype=np.uint8)
                values = batch.reshape(10000, 3073)
                # Pool non-overlapping 4x4 blocks separately in each colour plane.
                rgb = values[:, 1:].reshape(-1, 3, 8, 4, 8, 4)
                x = rgb.mean(axis=(3, 5)).reshape(len(rgb), -1) / 255.
                batches[member.name.split("/")[-1]] = x, values[:, 0].copy()
    q, truth = batches.pop("test_batch.bin")
    x, y = zip(*(batches[f"data_batch_{n}.bin"] for n in range(1, 6)))
    yield Case("cifar", "ridge_class", "accuracy", np.vstack(x), np.concatenate(y), q, truth,
               dict(info, split="five official training batches / test batch; 8x8 RGB averages"))


def esc(path, info):
    features, labels, folds, sources = [], [], [], []
    with ZipFile(path) as z:
        meta, = [m for m in z.namelist() if m.endswith("/meta/esc50.csv")]
        prefix = meta.split("/meta/")[0]
        for row in csv.DictReader(TextIOWrapper(z.open(meta), encoding="utf-8")):
            rate, sound = wavfile.read(BytesIO(z.read(f"{prefix}/audio/{row['filename']}")))
            if rate != 44100 or sound.ndim != 1:
                raise ValueError("expected mono 44.1 kHz ESC-50 clips")
            windows = sound[:len(sound) // 1024 * 1024].reshape(-1, 1024) * np.hanning(1024)
            power = np.abs(np.fft.rfft(windows)[:, 1:]) ** 2
            bands = np.log1p(power.reshape(len(windows), 64, 8).mean(axis=2))
            features.append(np.r_[bands.mean(0), bands.std(0)])
            labels.append(int(row["target"]))
            folds.append(int(row["fold"]))
            sources.append(row["src_file"])
    x, y, folds, sources = map(np.asarray, (features, labels, folds, sources))
    for fold in range(1, 6):
        test = folds == fold
        # The pinned release has four source IDs crossing fold boundaries.
        # Keep all official queries; purge recordings only from training.
        keep = ~np.isin(sources, sources[test])
        if test.sum() != 400:
            raise ValueError("invalid ESC-50 fold")
        train, q = standardize(x[keep], x[test])
        yield Case("esc", "ridge_class", "accuracy", train, y[keep], q, y[test],
                   dict(info, split="five supplied folds; source-disjoint training; log band power",
                        excluded_train=int((~test & ~keep).sum())),
                   tag=f"fold{fold}")


def graph(path, prefix, split, features, target):
    with ZipFile(path) as z:
        def read(member, dtype=float):
            with gzip.open(z.open(f"{prefix}/{member}.csv.gz")) as f:
                return np.loadtxt(f, delimiter=",", dtype=dtype)

        x = read("raw/node-feat")
        y = read("raw/" + target)
        if features == "atom_counts":
            counts = read("raw/num-node-list", int)
            if counts.sum() != len(x) or counts.min() < 1:
                raise ValueError("invalid node counts")
            offsets = counts.cumsum() - counts
            atoms = x[:, 0].astype(int)
            # Fixed OGB atom vocabulary; no dictionary learned on the holdout.
            hist = np.column_stack([np.add.reduceat((atoms == i).astype(int), offsets)
                                    for i in range(119)])
            x = np.column_stack((counts, hist))
        train, valid, test = [read(f"split/{split}/{part}", int) for part in ("train", "valid", "test")]
    ids = np.r_[train, valid, test]
    if len(y) != len(x) or not np.array_equal(np.sort(ids), np.arange(len(x))):
        raise ValueError("invalid official graph indices")
    return x[train], y[train], x[test], y[test], len(valid)


def mol(path, info):
    x, y, q, truth, valid = graph(path, "hiv", "scaffold", "atom_counts", "graph-label")
    yield Case("mol", "extra", "roc_auc", x, y, q, truth,
               dict(info, split="official scaffold split, atom counts only; no bonds", unused_valid=valid))


def arxiv(path, info):
    x, y, q, truth, valid = graph(path, "arxiv", "time", "nodes", "node-label")
    yield Case("arxiv", "ridge_class", "accuracy", x, y, q, truth,
               dict(info, split="official time split, node features only; no citation edges",
                    unused_valid=valid))


def ndcg(top, relevance):
    discount = 1 / np.log2(np.arange(2, 12))
    ideal = np.sort(relevance, axis=1)[:, :-11:-1] @ discount
    actual = np.take_along_axis(relevance, top.astype(int), axis=1) @ discount
    return float(np.mean(actual / ideal))


def beir(path, info):
    with ZipFile(path) as z:
        docs = {str(d["_id"]): d["title"] + " " + d["text"]
                for d in map(json.loads, z.open("scifact/corpus.jsonl"))}
        queries = {str(d["_id"]): d["text"] for d in map(json.loads, z.open("scifact/queries.jsonl"))}
        judgments = list(csv.DictReader(TextIOWrapper(z.open("scifact/qrels/test.tsv")), delimiter="\t"))
    query_ids = sorted({row["query-id"] for row in judgments})
    qid = {k: i for i, k in enumerate(query_ids)}
    docid = {k: i for i, k in enumerate(docs)}
    truth = np.zeros((len(qid), len(docid)))
    for row in judgments:
        truth[qid[row["query-id"]], docid[row["corpus-id"]]] = int(row["score"])
    vectorizer = CountVectorizer(dtype=float)
    x = vectorizer.fit_transform(docs.values())
    q = vectorizer.transform([queries[k] for k in query_ids])
    # Shared BM25 control (k1=1.2, b=.75); use stable corpus order for ties.
    df = np.asarray((x > 0).sum(axis=0)).ravel()
    lengths = np.asarray(x.sum(axis=1)).ravel()
    bm = x.copy()
    denominator = 1.2 * (.25 + .75 * lengths / lengths.mean())
    bm.data *= 2.2 / (bm.data + np.repeat(denominator, np.diff(bm.indptr)))
    bm.data *= np.log((len(docs) + 1) / (df[bm.indices] + .5))
    top = np.argsort(-(q @ bm.T).toarray(), axis=1, kind="stable")[:, :10]
    yield Case("beir", "retrieve", "ndcg10", x, None, q, truth,
               dict(info, split="SciFact test queries vs full corpus; zero shot"),
               evaluate=lambda out: dict(score=ndcg(out, truth)), naive=ndcg(top, truth))
