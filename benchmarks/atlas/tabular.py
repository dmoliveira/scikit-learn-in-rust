"""Small raw archives, including grouped, censored and prequential tasks."""
from io import BytesIO
from xml.etree import ElementTree
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.io import arff
from sklearn.model_selection import GroupKFold, StratifiedKFold, train_test_split
from sklearn.preprocessing import OneHotEncoder

from .case import Case, standardize


def encode(train, test):
    """Fit numeric medians and categorical levels on one training fold."""
    categories = train.select_dtypes(exclude="number").columns
    numeric = train.columns.difference(categories, sort=False)
    medians = train[numeric].median().fillna(0)
    x, q = [frame[numeric].fillna(medians).to_numpy(float) for frame in (train, test)]
    if len(categories):
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        a, b = [frame[categories].fillna("(missing)") for frame in (train, test)]
        x = np.column_stack((x, encoder.fit_transform(a)))
        q = np.column_stack((q, encoder.transform(b)))
    return x, q


def adult(path, info):
    with ZipFile(path) as z:
        train, test = [pd.read_csv(z.open(name), header=None, skipinitialspace=True,
                                   na_values="?", comment="|") for name in ("adult.data", "adult.test")]
    y, truth = [(f.pop(14).str.rstrip(".") == ">50K").to_numpy(int) for f in (train, test)]
    x, q = standardize(*encode(train, test))

    def diagnostics(p):
        groups = {}
        for group in test[9].unique():
            mask = test[9].to_numpy() == group
            groups[group] = dict(count=int(mask.sum()), error=float(((p[mask, 1] > .5) != truth[mask]).mean()))
        return dict(brier=float(np.mean((p[:, 1] - truth) ** 2)), by_sex=groups)

    yield Case("adult", "linear", "roc_auc", x, y, q, truth, dict(info, split="official"),
               evaluate=diagnostics)


def ames(path, info):
    with ZipFile(path) as z:
        frame = pd.read_csv(z.open("train.csv"), index_col="Id")
    if not frame.index.is_unique:
        raise ValueError("duplicate property IDs")
    y = np.log(frame.pop("SalePrice").to_numpy())
    train, test = train_test_split(np.arange(len(y)), test_size=.2, random_state=42)
    x, q = standardize(*encode(frame.iloc[train], frame.iloc[test]))
    yield Case("ames", "ridge", "log_rmse", x, y[train], q, y[test],
               dict(info, split="labelled train.csv only, shuffled 80/20"))


def ecg(path, info):
    with ZipFile(path) as z:
        train, test = [np.loadtxt(z.open(f"ECG5000_{part}.txt")) for part in ("TRAIN", "TEST")]
    yield Case("ecg", "extra", "macro_f1", train[:, 1:], train[:, 0], test[:, 1:], test[:, 0],
               dict(info, split="official beats; not patient disjoint"))


def energy(path, info):
    # The pinned workbook has one numeric data sheet. Skip only its header
    # and completely empty padding. Reject a partial row rather than shifting cells.
    with ZipFile(path) as z, ZipFile(BytesIO(z.read("ENB2012_data.xlsx"))) as workbook:
        sheet = ElementTree.fromstring(workbook.read("xl/worksheets/sheet1.xml"))
    rows = [r.findall("{*}c/{*}v") for r in sheet.findall(".//{*}row")[1:]]
    data = np.array([[float(v.text) for v in row] for row in rows if row])
    if data.shape != (768, 10):
        raise ValueError("expected eight design fields and two load targets")
    x, y = data[:, :8], data[:, 8:]
    _, groups = np.unique(x[:, :5], axis=0, return_inverse=True)
    for i, (train, test) in enumerate(GroupKFold(5).split(x, groups=groups)):
        a, b = standardize(x[train], x[test])

        def evaluate(pred, truth=y[test]):
            heating, cooling = np.sqrt(np.mean((truth - pred) ** 2, axis=0))
            return dict(score=(heating + cooling) / 2, heating=heating, cooling=cooling)

        yield Case("energy", "ridge", "load_rmse", a, y[train], b, y[test],
                   dict(info, split="5 geometry folds, first five design columns"),
                   tag=f"fold{i + 1}", evaluate=evaluate)


def anomalies(name, path, info):
    with np.load(path, allow_pickle=False) as data:
        x, y = data["X"], data["y"]
    # Keep duplicate vectors together. Do not use labels to choose the
    # split, the contamination parameter, a threshold, or the training set.
    _, ids = np.unique(x, axis=0, return_inverse=True)
    for seed in (42, 43, 44):
        groups = np.random.default_rng(seed).permutation(ids.max() + 1)
        test = groups[ids] < len(groups) // 5
        yield Case(name, "isolation", "anomaly_ap", x[~test], None, x[test], y[test],
                   dict(info, split="80/20 by unique vector; unlabelled mixture",
                        prevalence=float(y[test].mean())), tag=f"seed{seed}", seed=seed,
                   naive=float(y[test].mean()))


def thyroid(path, info):
    yield from anomalies("thyroid", path, info)


def shuttle(path, info):
    yield from anomalies("shuttle", path, info)


def comparable(days, event):
    """Earlier death versus a subject still under observation. Exclude ties."""
    return np.nonzero(event[:, None] & (days[:, None] < days[None, :]))


def veterans(path, info):
    frame = pd.DataFrame(arff.loadarff(path)[0])
    days = frame.pop("Survival_in_days").to_numpy()
    event = frame.pop("Status").to_numpy() == b"dead"
    for i, (train, test) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(frame, event)):
        x, q = standardize(*encode(frame.iloc[train], frame.iloc[test]))
        a, b = comparable(days[train], event[train])
        diff = x[a] - x[b]
        earlier, later = comparable(days[test], event[test])

        def evaluate(out, a=earlier, b=later):
            # Compare each subject to a common zero vector via the logit.
            gap = out[a, 1] - out[b, 1]
            return dict(score=float(np.mean((gap > 0) + .5 * (gap == 0))), pairs=len(gap))

        yield Case("veterans", "linear", "c_index", np.vstack((diff, -diff)),
                   np.repeat([1, 0], len(diff)), q, days[test],
                   dict(info, split="5 stratified subject folds; mirrored comparable training pairs",
                        training_subjects=len(train)), tag=f"fold{i + 1}", evaluate=evaluate)


def price_history(price, labels):
    """Inputs available before the current update, including the current quoted price."""
    previous = np.r_[price[0], price[:-1]]
    # Half-hourly quotes: weight the last four hours more heavily.
    reference = pd.Series(previous).ewm(halflife=8, adjust=False).mean().to_numpy()

    def change(past):
        scale = abs(price) + abs(past)
        return np.divide(price - past, scale, out=np.zeros_like(price), where=scale > 0)

    return np.column_stack((np.r_[.5, labels[:-1]], change(previous), change(reference)))


def electricity(path, info):
    frame = pd.DataFrame(arff.loadarff(path)[0])
    y = (frame.pop("class").to_numpy() == b"UP").astype(int)
    x = frame.to_numpy(float)
    truth = y[1000:]

    def evaluate(out):
        correct = (out == truth).astype(float)
        rolling = np.convolve(correct, np.ones(1000) / 1000, mode="valid")
        return dict(score=correct.mean(), rolling_min=rolling.min(), rolling_last=rolling[-1])

    history = price_history(frame.nswprice.to_numpy(), y)
    for tag, features in (("raw", x), ("history", history)):
        yield Case("electricity", "online", "accuracy", features[:1000], y, features[1000:], truth,
                   dict(info, split="1000 warmup; predict then update each row, rolling 1000"),
                   tag=tag, evaluate=evaluate, naive=float(np.mean(y[999:-1] == truth)))
