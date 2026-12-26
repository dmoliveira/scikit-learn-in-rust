"""Audit recorded v9 replays and print the manuscript's quality tables."""
import argparse
from hashlib import sha256
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import quantiles


DATASETS = {
    "binary": ["bank", "fraud", "credit", "ieee", "adult", "santander", "porto", "olist"],
    "cover": ["cover"],
    "forests": ["housing", "bank", "fraud", "har", "ecg", "cancer", "concrete"],
}


def require(condition, what):
    if not condition:
        raise ValueError(what)


def validate(path, frozen, screen):
    h, *rows = map(json.loads, path.read_bytes().splitlines())
    require(h["screen"] == screen and h["threads"] == 1, "wrong screen or thread count")
    require(h["runner"] == sha256(Path(__file__).with_name("benchatlas_quality.py").read_bytes()).hexdigest(),
            "runner identity")
    require(h["names"] == [r["name"] for r in rows] == DATASETS[h["study"]],
            "missing or reordered datasets")
    trees = h["study"] == "forests"
    for r in rows:
        name = r["name"]
        ref = frozen[name, "extra" if trees else "linear"]
        require((r["shape"], r["metric"], r["inputs"], r["truth"], r["split"]) ==
                (ref["shape"], ref["metric"], ref["sha256"], ref["truth_sha256"], ref["source"]["split"]),
                f"{name}: input or split")
        expected = ([dict(ref["options"], random_state=s) for s in range(42, 62)] if trees else
                    [dict(tol=t, max_iter=m) for t, m in ((1e-4, 500), (1e-6, 2000), (1e-8, 2000))])
        require([p["options"] for p in r["results"]] == expected and expected[0] == ref["options"],
                f"{name}: incomplete or incorrect settings")
        for i, p in enumerate(r["results"]):
            require(list(p["engines"]) == (["sklearn", "rust"] if i % 2 else ["rust", "sklearn"]),
                    f"{name}: engine order")
            for e, rec in p["engines"].items():
                q = rec["quality"]
                require(isfinite(q["score"]) and min(rec["fit_ms"], rec["fit_cpu_ms"]) > 0,
                        f"{name}: score or clock")
                if r["metric"] != "rmse":
                    require(0 <= q["log_loss"] < float("inf"), f"{name}: log loss")
                if name == "ecg":
                    for key in ("recall", "adjusted_recall"):
                        require(len(q[key]) == len(r["counts"]) == 5 and
                                all(0 <= v <= 1 and abs(n*v - round(n*v)) < 1e-9
                                    for n, v in zip(r["counts"], q[key], strict=True)), f"ecg: {key}")
                if not i:
                    require(dict(q, sha256=rec["output"]) == ref["quality"][e], f"{name}: v9 outputs")
                    if not trees:
                        require(rec["steps"] == ref["trials"][0][e]["iterations"], f"{name}: v9 steps")
                if not trees:
                    for key, field in (("objective", "loss"), ("gradient_inf", "gradient"), ("steps", "steps")):
                        require(isclose(rec[key], rec["optimizer"][field], rel_tol=0., abs_tol=1e-11),
                                f"{name}: {key}")
                    require(0 < rec["steps"] <= p["options"]["max_iter"] and
                            0 <= p["disagreements"] <= r["shape"][-1] and
                            0 <= p["mean_probability_gap"] <= p["max_probability_gap"] <= 1,
                            f"{name}: steps or decisions")
                    cover = name == "cover"
                    require(rec["classes"] == (list(range(1, 8)) if cover else [0, 1]) and
                            len(rec["intercept"]) == (7 if cover else 1) and
                            all(map(isfinite, rec["intercept"])) and
                            0 <= rec["brier"] <= (2 if cover else 1), f"{name}: classes or Brier")
                    if not cover:
                        require(0 <= rec["ties"] < r["shape"][-1] and
                                0 <= rec["tails"][0] <= rec["tails"][1] <= 1, f"{name}: tails or ties")
    return h, rows


def logistic(rows):
    print("| Dataset · tolerance | Steps | Gradient ∞ | Δ objective | Score | Δ log loss | Δ Brier | Max Δp | Labels differing |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for row in rows:
        for cfg in row["results"]:
            a, b = (cfg["engines"][e] for e in ("rust", "sklearn"))
            x, y = a["quality"], b["quality"]
            print(f"| {row['name']} · {cfg['options']['tol']:.0e} | {a['steps']} / {b['steps']} | "
                  f"{a['gradient_inf']:.2g} / {b['gradient_inf']:.2g} | {a['objective']-b['objective']:.2g} | "
                  f"{x['score']:.7f} / {y['score']:.7f} | {x['log_loss']-y['log_loss']:.2g} | "
                  f"{a['brier']-b['brier']:.2g} | {cfg['max_probability_gap']:.3g} | {cfg['disagreements']} |")


def series(row, key, index=None):
    def values(engine):
        scores = [r["engines"][engine]["quality"][key] for r in row["results"]]
        return scores if index is None else [s[index] for s in scores]
    a, b = values("rust"), values("sklearn")
    return a, b, [x-y for x, y in zip(a, b, strict=True)]


def interval(values):
    q1, mid, q3 = quantiles(values, n=4, method="inclusive")
    return f"{mid:.6g} [{q1:.6g}, {q3:.6g}]"


def forest(rows):
    print("| Dataset · metric | Rust | scikit-learn | Paired Δ | Range of Δ | Rust wins / ties |")
    print("|---|---:|---:|---:|---:|---:|")
    for row in rows:
        metrics = ["score"]
        if row["metric"] != "rmse":
            metrics.append("log_loss")
        if row["name"] == "ecg":
            metrics.append("adjusted_macro_f1")
        for key in metrics:
            metric = row["metric"] if key == "score" else key
            a, b, gap = series(row, key)
            sign = -1 if metric in ("rmse", "log_loss") else 1
            print(f"| {row['name']} · {metric} | {interval(a)} | {interval(b)} | {interval(gap)} | "
                  f"{min(gap):.6g} to {max(gap):.6g} | {sum(g*sign > 0 for g in gap)} / {gap.count(0)} |")
    ecg, = [r for r in rows if r["name"] == "ecg"]
    require(sum(ecg["counts"]) == ecg["shape"][-1], "ECG class counts")
    print("\n| ECG label | Beats | Rust | scikit-learn | Adjusted Rust | Adjusted scikit-learn |")
    print("|---|---:|---:|---:|---:|---:|")
    for i, (label, count) in enumerate(zip(ecg["labels"], ecg["counts"], strict=True)):
        values = [series(ecg, key, i)[:2] for key in ("recall", "adjusted_recall")]
        print(f"| {label:g} | {count} | " + " | ".join(interval(v) for pair in values for v in pair) + " |")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="directory containing the recordings")
    args = parser.parse_args()
    screen = (args.root / "benchatlas-v9/screen.jsonl").read_bytes()
    frozen = {(r["name"], r["model"]): r for r in map(json.loads, screen.splitlines()[1:])}
    studies = {}
    for study in DATASETS:
        h, rows = validate(args.root / f"quality-{study}.jsonl", frozen, sha256(screen).hexdigest())
        require(h["study"] == study, "study identity")
        if studies:
            for k in ("python", "numpy", "scipy", "sklearn", "extension", "wrapper", "host", "cpu"):
                require(h[k] == binary[k], f"different {k}")
        else:
            binary = h
        studies[study] = rows
    logistic(studies["binary"] + studies["cover"])
    print()
    forest(studies["forests"])


if __name__ == "__main__":
    main()
