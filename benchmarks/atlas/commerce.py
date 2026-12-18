"""Labelled competition holdouts, time-aware forecasting and ranking."""
import gzip
import json
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder

from .case import Case, standardize
from .tabular import encode


def classification(name, info, frame, target, metric="roc_auc", time=None):
    if not frame.index.is_unique:
        raise ValueError("duplicate entity IDs")
    y = frame.pop(target).to_numpy()
    if time:
        boundary = frame[time].quantile(.8, interpolation="lower")
        train, test = np.flatnonzero(frame[time] < boundary), np.flatnonzero(frame[time] >= boundary)
        info.update(split=f"chronological by {time}; ties held out", boundary=int(boundary))
    else:
        train, test = train_test_split(np.arange(len(y)), stratify=y, test_size=.2, random_state=42)
        test.sort()
        info.update(split="stratified labelled 80/20; original test order")
    info.update(train_rate=float(y[train].mean()), test_rate=float(y[test].mean()))
    a, b = frame.iloc[train].copy(), frame.iloc[test].copy()
    if name == "porto":
        # High-cardinality codes are nominal. Unknowns have training frequency zero.
        for col in a.filter(regex="_cat$"):
            frequencies = a[col].value_counts(normalize=True)
            for part in (a, b):
                part[col] = part[col].map(frequencies).fillna(0.)
    x, q = standardize(*encode(a, b))
    yield Case(name, "linear", metric, x, y[train], q, y[test], info)


def credit(path, info):
    # A bounded application-only baseline: no histories or post-application fields.
    cols = ["SK_ID_CURR", "TARGET", "NAME_CONTRACT_TYPE", "CNT_CHILDREN", "AMT_INCOME_TOTAL",
            "AMT_CREDIT", "AMT_ANNUITY", "AMT_GOODS_PRICE", "NAME_INCOME_TYPE",
            "NAME_EDUCATION_TYPE", "REGION_POPULATION_RELATIVE", "DAYS_BIRTH", "DAYS_EMPLOYED",
            "EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3", "DAYS_REGISTRATION", "DAYS_ID_PUBLISH"]
    with ZipFile(path) as z:
        frame = pd.read_csv(z.open("application_train.csv"), index_col="SK_ID_CURR", usecols=cols)
    frame["DAYS_EMPLOYED"] = frame["DAYS_EMPLOYED"].replace(365243, np.nan)
    yield from classification("credit", info, frame, "TARGET")


def ieee(path, info):
    with ZipFile(path) as z:
        transactions = pd.read_csv(z.open("train_transaction.csv"), index_col="TransactionID",
                                   usecols=["TransactionID", "TransactionDT", "TransactionAmt", "isFraud",
                                            "ProductCD", "card4", "card6", "dist1", "dist2",
                                            "C1", "C2", "C4", "C6", "C8", "C13", "C14", "D1", "D15"])
        identity = pd.read_csv(z.open("train_identity.csv"), index_col="TransactionID",
                               usecols=["TransactionID", "id_01", "id_02", "id_05", "id_06", "DeviceType"])
    frame = transactions.join(identity, how="left", validate="one_to_one")
    yield from classification("ieee", info, frame, "isFraud", time="TransactionDT")


def porto(path, info):
    with ZipFile(path) as z:
        frame = pd.read_csv(z.open("train.csv"), index_col="id", na_values=-1)
    info.update(missing=frame.isna().sum().to_dict())
    yield from classification("porto", info, frame, "target", "gini")


def santander(path, info):
    with ZipFile(path) as z:
        frame = pd.read_csv(z.open("train.csv"), index_col="ID_code")
    yield from classification("santander", info, frame, "target")


def olist(path, info):
    with ZipFile(path) as z:
        orders = pd.read_csv(z.open("olist_orders_dataset.csv"), index_col="order_id",
                             parse_dates=["order_purchase_timestamp", "order_estimated_delivery_date",
                                          "order_delivered_customer_date"])
        items = pd.read_csv(z.open("olist_order_items_dataset.csv")).groupby("order_id").agg(
            price=("price", "sum"), freight=("freight_value", "sum"), units=("product_id", "size"))
        payments = pd.read_csv(z.open("olist_order_payments_dataset.csv")).groupby("order_id").agg(
            payment=("payment_value", "sum"), installments=("payment_installments", "max"))
        customers = pd.read_csv(z.open("olist_customers_dataset.csv"), index_col="customer_id")
    joined = orders.join(items, validate="one_to_one").join(payments, validate="one_to_one")
    joined = joined.join(customers, on="customer_id", validate="many_to_one")
    when = joined.order_purchase_timestamp
    first, second = when.quantile([.8, .9])
    actual = joined.order_delivered_customer_date
    estimate = joined.order_estimated_delivery_date
    complete = (joined.order_status == "delivered") & actual.notna() & estimate.notna()
    train = (when < first) & complete & (actual < first)
    test = (when >= second) & complete
    x = joined[["price", "freight", "units", "payment", "installments", "customer_state"]].assign(
        promised=(estimate - when).dt.total_seconds() / 86400, weekday=when.dt.weekday)
    y = (actual > estimate).to_numpy(int)
    a, b = standardize(*encode(x[train], x[test]))
    users = joined.customer_unique_id
    info.update(split="purchase time 80/10/10; delivered by train cutoff, completed test orders",
                incomplete=int((~complete).sum()), embargoed=int(((when < first) & complete & ~train).sum()),
                returning_test=int(users[test].isin(users[train]).sum()), train_until=str(first), test_from=str(second))
    yield Case("olist", "linear", "average_precision", a, y[train], b, y[test], info)


def rossmann(path, info):
    with ZipFile(path) as z:
        sales = pd.read_csv(z.open("train.csv"), parse_dates=["Date"], usecols=lambda c: c != "Customers",
                            dtype={"StateHoliday": str})
        stores = pd.read_csv(z.open("store.csv"), index_col="Store", usecols=["Store", "StoreType", "Assortment"])
    data = sales.join(stores, on="Store", validate="many_to_one")
    cutoff = data.Date.max() - pd.Timedelta(days=41)
    train = (data.Date < cutoff) & (data.Sales > 0)
    test = data.Date >= cutoff
    x = data[["Store", "StoreType", "Assortment", "SchoolHoliday", "StateHoliday"]].assign(
        store_promo=data.Store * 2 + data.Promo, day_promo=data.DayOfWeek * 2 + data.Promo,
        month=data.Date.dt.month)
    enc = OneHotEncoder(handle_unknown="ignore")
    a, q = enc.fit_transform(x[train]), enc.transform(x[test])
    y, truth = np.log(data.Sales[train].to_numpy()), data.Sales[test].to_numpy()
    closed = data.Open[test].to_numpy() == 0

    def evaluate(out):
        active = truth > 0
        predicted = np.where(closed, 0, np.exp(out))
        return dict(score=np.sqrt(np.mean((predicted[active] / truth[active] - 1) ** 2)),
                    closure_errors=int(np.sum(closed != ~active)))

    yield Case("rossmann", "ridge", "rmspe", a, y, q, truth, dict(
        info, split="final 42 days; positive sales scored, supplied closures predict zero",
        cutoff=str(cutoff.date()), excluded_zero=int((truth == 0).sum())), evaluate=evaluate)


def amazon(path, info):
    # Non-personalized forecast of product popularity, not a sampled-negative task.
    with gzip.open(path) as f:
        reviews = pd.DataFrame.from_records(
            ((r["timestamp"], r["user_id"], r["parent_asin"]) for r in map(json.loads, f)),
            columns=["time", "user", "item"])
    reviews["time"] = pd.to_datetime(reviews.time, unit="ms", utc=True)
    cutoff = pd.Timestamp("2023-06-01", tz="UTC")
    horizon = pd.Timedelta(days=90)

    def design(end):
        history = reviews[reviews.time < end]
        items = history.groupby("item").size().to_frame("all")
        for days in (7, 30, 90, 180, 365):
            recent = history[history.time >= end - pd.Timedelta(days=days)]
            items[days] = recent.groupby("item").size()
        return items.fillna(0)

    x, q = design(cutoff - horizon), design(cutoff)
    past = reviews[reviews.time < cutoff]
    labels = past[past.time >= cutoff - horizon].groupby("item").size()
    y = labels.reindex(x.index, fill_value=0).to_numpy()
    future = reviews[(reviews.time >= cutoff) & (reviews.time < cutoff + horizon)]
    pairs = future[["user", "item"]].drop_duplicates()
    known = pairs[pairs.item.isin(q.index)]
    discount = 1 / np.log2(np.arange(2, 12))
    ideal = discount.cumsum()[known.groupby("user").size().clip(upper=10).to_numpy() - 1]
    # Each user has the same ranking; sum their normalized relevance per item.
    contribution = known.assign(weight=known.user.map(dict(zip(sorted(known.user.unique()), 1 / ideal))))
    gains = contribution.groupby("item").weight.sum().reindex(q.index, fill_value=0).to_numpy()
    users = pairs.user.nunique()

    def evaluate(pred):
        top = np.argsort(-pred, kind="stable")[:10]
        return dict(score=float(gains[top] @ discount / users))

    info.update(split="All_Beauty; 90 days from 2023-06-01 UTC, all prior parent products",
                users=users, cold_users=int(pairs.loc[~pairs.user.isin(past.user), "user"].nunique()),
                repeats=len(known.merge(past[["user", "item"]].drop_duplicates())),
                unseen_pairs=len(pairs) - len(known))
    yield Case("amazon", "ridge", "ndcg10", x.to_numpy(), y, q.to_numpy(), gains, info,
               evaluate=evaluate, naive=evaluate(q["all"].to_numpy())["score"])


def hierarchy(frame):
    levels = [[], ["state_id"], ["store_id"], ["cat_id"], ["dept_id"],
              ["state_id", "cat_id"], ["state_id", "dept_id"], ["store_id", "cat_id"],
              ["store_id", "dept_id"], ["item_id"], ["item_id", "state_id"], ["item_id", "store_id"]]
    ids, offset = [], 0
    for cols in levels:
        groups = frame.groupby(cols).ngroup().to_numpy() if cols else np.zeros(len(frame), dtype=int)
        ids.append(groups + offset)
        offset += int(groups.max()) + 1
    indices = np.tile(np.arange(len(frame)), len(levels))
    return csr_matrix((np.ones(len(indices)), (np.concatenate(ids), indices)), shape=(offset, len(frame)))


def m5(path, info):
    # Validation origin d_1913. Predict all 28 days jointly from 56 past days.
    with ZipFile(path) as z:
        sales = pd.read_csv(z.open("sales_train_evaluation.csv"), dtype={f"d_{i}": "int16" for i in range(1, 1942)})
        weeks = pd.read_csv(z.open("calendar.csv")).wm_yr_wk.to_numpy()[1885:1913]
        chunks = pd.read_csv(z.open("sell_prices.csv"), chunksize=250000)
        prices = pd.concat([c[c.wm_yr_wk.isin(weeks)] for c in chunks])
    prices = prices.set_index(["store_id", "item_id", "wm_yr_wk"]).sell_price
    by_week = {}
    for week in np.unique(weeks):
        index = pd.MultiIndex.from_arrays([sales.store_id, sales.item_id, np.full(len(sales), week)])
        by_week[week] = prices.reindex(index).to_numpy()
    history = sales.loc[:, "d_1":"d_1913"].to_numpy()
    truth = sales.loc[:, "d_1914":"d_1941"].to_numpy()
    unit_prices = np.column_stack([by_week[w] for w in weeks])
    y = history[:, -28:]
    if not np.isfinite(unit_prices[y > 0]).all():
        raise ValueError("missing M5 price for observed sales")
    roll = hierarchy(sales)
    if roll.shape != (42840, 30490):
        raise ValueError("unexpected M5 hierarchy")
    dollars = roll @ (np.nan_to_num(unit_prices) * y).sum(axis=1)
    weights = dollars / dollars.sum()
    scales = []
    for start in range(0, roll.shape[0], 1024):
        series = roll[start:start + 1024] @ history
        first = np.argmax(series > 0, axis=1)
        changes = np.diff(series, axis=1)
        mask = np.arange(changes.shape[1]) >= first[:, None]
        scales.extend(((changes ** 2 * mask).sum(axis=1) / mask.sum(axis=1)).tolist())
    scale = np.asarray(scales)
    if np.any((scale <= 0) & (weights > 0)):
        raise ValueError("nonpositive M5 scale for a weighted series")

    def evaluate(pred):
        error = roll @ (np.maximum(pred, 0) - truth)
        mse = np.mean(error ** 2, axis=1)
        return dict(score=float(weights @ np.sqrt(mse / np.where(scale > 0, scale, 1))))

    yield Case("m5", "ridge", "wrmsse", history[:, -84:-28], y, history[:, -56:], truth,
               dict(info, split="d_1914–1941; 12 levels, 28-day dollar weights, history-only scales"),
               evaluate=evaluate, naive=evaluate(np.tile(history[:, -7:], (1, 4)))["score"])
