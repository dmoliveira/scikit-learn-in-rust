"""BenchAtlas prepared splits: numeric, categorical, text, images and ratings."""
import csv
from hashlib import sha256
from io import BytesIO, TextIOWrapper
import json

import numpy as np

from .case import Case, score, standardize


METRICS = {"cancer": "roc_auc", "concrete": "rmse", "bike": "mae", "housing": "rmse",
           "bank": "average_precision", "fraud": "average_precision", "har": "macro_f1",
           "cover": "accuracy", "fashion": "accuracy", "news": "macro_f1",
           "imdb": "accuracy", "movies": "rmse"}


def checked_file(directory, profile, part, ext, hashes):
    path = directory / f"{part}.{ext}"
    data = path.read_bytes()
    hashes[path.name] = sha256(data).hexdigest()
    if hashes[path.name] != profile[part][ext + "_sha256"]:
        raise ValueError(f"{path.name} differs from the BenchAtlas report")
    return data


def load(root, name):
    """Verify split hashes, schema, sample identity, and time/group boundaries."""
    from sklearn.preprocessing import OneHotEncoder

    profile = json.loads((root / "docs/datasets" / name / "stats.json").read_bytes())["rust_profile"]
    directory = root / "data/prepared" / name / profile["revision"]
    schema = json.loads((directory / "schema.json").read_bytes())
    columns = [c["name"] for c in schema]
    # Housing has a categorical column after the response.
    if columns.count("target") != 1 or schema[columns.index("target")]["kind"] not in ("float", "integer"):
        raise ValueError(f"{name}: expected one numeric target")
    target = columns.index("target")
    if name == "bike" and columns != [
            "season", "yr", "mnth", "hr", "holiday", "weekday", "workingday", "target"]:
        raise ValueError("expected Bike Sharing calendar columns only")
    categories = [i for i, c in enumerate(schema) if c["kind"] == "category"]
    numeric = [i for i in range(len(columns)) if i != target and i not in categories]
    parts, hashes = [], {}
    seen = {"ids": set()}
    if name == "har":
        seen["groups"] = set()
    for part in ("train", "test"):
        count = profile[part]["target"]["rows"]
        for ext, previous in seen.items():
            data = checked_file(directory, profile, part, ext, hashes)
            ids = list(map(int, data.splitlines()))
            if (len(ids) != count or not previous.isdisjoint(ids)
                    or (ext == "ids" and len(set(ids)) != count)):
                raise ValueError(f"{name}: invalid or overlapping {ext}")
            if name == "bike" and (any(a >= b for a, b in zip(ids, ids[1:]))
                                   or (previous and ids[0] <= max(previous))):
                raise ValueError("expected Bike Sharing in chronological order")
            previous.update(ids)
        stream = BytesIO(checked_file(directory, profile, part, "csv", hashes))
        if next(csv.reader([stream.readline().decode()])) != columns:
            raise ValueError(f"{name}: CSV header differs from schema")
        if name in ("news", "imdb"):
            if columns != ["text", "target"]:
                raise ValueError("expected cleaned text and target")
            # Some cleaned Usenet posts exceed the CSV module's 128 KiB default.
            previous_limit = csv.field_size_limit(4 << 20)
            try:
                with TextIOWrapper(stream, encoding="utf-8", newline="") as f:
                    rows = np.array(list(csv.reader(f)), dtype=object)
            finally:
                csv.field_size_limit(previous_limit)
        else:
            rows = np.loadtxt(stream, delimiter=",", dtype=str if categories else float,
                              quotechar='"', comments=None, ndmin=2)
        if rows.shape != (count, len(columns)):
            raise ValueError(f"{name}: unexpected split dimensions")
        parts.append(rows)
    info = dict(revision=profile["revision"], split=profile["split"], hashes=hashes,
                test_matches=profile["test_rows_matching_training"])
    y, truth = [rows[:, target].astype(float) for rows in parts]
    if name in ("news", "imdb"):
        from sklearn.feature_extraction.text import TfidfVectorizer
        vectorizer = TfidfVectorizer(min_df=2, max_features=50000, sublinear_tf=True)
        train = vectorizer.fit_transform(parts[0][:, 0])
        test = vectorizer.transform(parts[1][:, 0])
        return train, y, test, truth, info
    features = []
    for rows in parts:
        values = rows[:, numeric]
        if categories:
            values = np.where(values == "", "nan", values)
        features.append(values.astype(float, copy=False))
    train, test = features
    missing = np.isnan(train).sum(axis=0) + np.isnan(test).sum(axis=0)
    np.testing.assert_array_equal(missing, [schema[i]["missing"] for i in numeric])
    info["missing"] = int(missing.sum())
    if missing.any():
        medians = np.nanmedian(train, axis=0)
        for x in features:
            np.copyto(x, medians, where=np.isnan(x))
    if categories:
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        train = np.column_stack((train, encoder.fit_transform(parts[0][:, categories])))
        test = np.column_stack((test, encoder.transform(parts[1][:, categories])))
    if not all(np.isfinite(a).all() for a in (train, test, y, truth)):
        raise ValueError(f"{name}: non-finite input")
    if name == "fraud" and train[:, columns.index("Time")].max() >= test[:, columns.index("Time")].min():
        raise ValueError("expected a strictly later fraud holdout")
    if name == "cover":
        for x in features:
            if (x.shape[1] != 54 or not np.isin(x[:, 10:], [0, 1]).all()
                    or not (x[:, 10:14].sum(axis=1) == 1).all()
                    or not (x[:, 14:].sum(axis=1) == 1).all()):
                raise ValueError("expected one wilderness area and one soil type per row")
    return train, y, test, truth, info


def calendar(x):
    # Commuters on working days and riders on days off have different peaks.
    season, year, month, hour, holiday, weekday, working = x.T
    return np.column_stack((season, year, month, hour + 24 * working, holiday, weekday))


def cases(root, name, models):
    from sklearn.preprocessing import OneHotEncoder
    x, y, q, truth, source = load(root, name)
    metric = METRICS[name]
    if name in ("news", "imdb"):
        yield Case(name, "nb", metric, x, y, q, truth, source)
    elif name == "movies":
        # A new item gets the population mean in the item-only control.
        count = np.bincount(x[:, 1].astype(int))
        sums = np.bincount(x[:, 1].astype(int), weights=y)
        means = dict(zip(np.flatnonzero(count), (sums[count > 0] / count[count > 0])))
        default = y.mean()
        naive = score(metric, y, truth, [means.get(i, default) for i in q[:, 1]])
        encoder = OneHotEncoder(handle_unknown="ignore")
        yield Case(name, "ridge", metric, encoder.fit_transform(x), y, encoder.transform(q),
                   truth, source, naive=naive)
    elif name == "fashion":
        yield Case(name, "ridge_class", metric, x / 255., y, q / 255., truth, source)
    else:
        classify = metric not in ("mae", "rmse")
        prior = np.unique(y, return_counts=True)[1] / len(y) if classify else y.mean()
        naive = score(metric, y, truth, np.tile(prior, (len(q), 1) if classify else len(q)))
        for kind in models or (("linear",) if name == "cover" else ("linear", "extra", "hist")):
            a, b = standardize(x, q) if kind == "linear" else (x, q)
            yield Case(name, kind, metric, a, y, b, truth, source, naive=naive)
            if kind == "linear" and name == "bike":
                enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
                a, b = standardize(enc.fit_transform(calendar(x)), enc.transform(calendar(q)))
                yield Case(name, "calendar", metric, a, y, b, truth, source, naive=naive)
