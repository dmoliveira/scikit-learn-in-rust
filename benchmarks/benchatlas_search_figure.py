"""Check the three Ridge recordings, report paired ratios and draw Figure 2."""
import argparse
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
from statistics import median

from matplotlib import pyplot as plt
from matplotlib.lines import Line2D


COLORS = {"rust": "#a64929", "sklearn": "#087873", "released": "#495c73"}
CLOCKS = ("median_ms", "cpu_median_ms")


def read(path):
    header, *rows = map(json.loads, path.read_bytes().splitlines())
    return header, rows


def check(root):
    files = [read(root / f"search-{s}.jsonl") for s in ("paired", "peer", "minute")]
    first = files[0][0]
    if first["script"] != sha256(Path(__file__).with_name("benchatlas_search.py").read_bytes()).hexdigest():
        raise ValueError("different benchmark script")
    identities, scores, holdouts = {}, {}, {}
    for j, (header, rows) in enumerate(files):
        minute = j == 2
        names = ["fashion", "cifar", "regression"] if minute else ["digits", "regression"]
        rounds = 2 if minute else 6
        budget = 60_000_000_000 if minute else None
        if (header["rounds"] != rounds or header["budget_ns"] != budget
                or header["alphas"] != [.1, 1, 10, 100, 1000] or header["folds"] != 3
                or header["threads"] != 1 or list(header["shapes"]) != names):
            raise ValueError("unexpected design")
        for key in ("python", "numpy", "scipy", "sklearn", "script"):
            if header[key] != first[key]:
                raise ValueError(f"changed {key}")
        for name in set(names).intersection(first["shapes"]):
            for key in ("hashes", "shapes"):
                if header[key][name] != first[key][name]:
                    raise ValueError(f"different {name} inputs")
        expected = [(group, i) for group in ([names] if minute else [[n] for n in names])
                    for i in range(1, rounds + 1)]
        if [(r["names"], r["round"]) for r in rows] != expected:
            raise ValueError("missing or reordered rounds")
        for i, row in enumerate(rows):
            engines = {"rust", "sklearn"} if minute else set(COLORS)
            if set(row["results"]) != engines or (
                    i % 2 and list(row["results"]) != list(reversed(rows[i-1]["results"]))):
                raise ValueError("incorrect engine order")
            for engine, result in row["results"].items():
                if identities.setdefault(engine, result["identity"]) != result["identity"]:
                    raise ValueError("wheel mismatch")
                if minute:
                    trials = result["completed"]
                    if result["elapsed_ns"] < budget or not trials:
                        raise ValueError("incomplete deadline measurement")
                    previous = 0
                    for index, (name, seed, elapsed, cpu, _, _) in enumerate(trials):
                        if ((name, seed) != (names[index % 3], 42 + index // 3)
                                or not previous < elapsed < budget or not 0 < cpu <= result["cpu_ns"]):
                            raise ValueError("invalid search sequence or deadline")
                        previous = elapsed
                    holdout = result["holdout"]
                    if set(holdout) != {t[0] for t in trials}:
                        raise ValueError("missing first-refit holdout")
                else:
                    name, = row["names"]
                    timing = result["timing"]
                    for key in CLOCKS:
                        calls = timing[key.replace("median", "trials")]
                        if len(calls) != 2 or min(calls) <= 0 or median(calls) != timing[key]:
                            raise ValueError("bad round median")
                    trials = [[name, 42, 0, 0, *result["selection"]]]
                    holdout = {name: result["holdout"]}
                for name, seed, _, _, alpha, val in trials:
                    a, v = scores.setdefault((name, seed), (alpha, val))
                    if (alpha not in header["alphas"] or a != alpha or
                            not isclose(v, val, rel_tol=0., abs_tol=1e-9)):
                        raise ValueError("inconsistent selection on a common seed")
                for name, obs in holdout.items():
                    ref = holdouts.setdefault(name, obs)
                    if name == "regression":
                        if not isclose(ref["rmse"], obs["rmse"], abs_tol=1e-9, rel_tol=0.):
                            raise ValueError("regression holdout changed")
                    elif ref != obs:
                        raise ValueError("held-out decisions changed")
    if identities["released"] == identities["rust"]:
        raise ValueError("identical builds")
    return files


def draw(files):
    fig, (timing, count) = plt.subplots(1, 2, figsize=(8.3, 3.5), layout="constrained")
    labels = []
    for h, rows in files[:2]:
        for name in h["shapes"]:
            group = [r["results"] for r in rows if name in r["names"]]
            y = len(labels)
            labels.append(f"{name.title()}\n{h['cpu'].removeprefix('Apple ')}")
            for old, offset in (("released", -.15), ("sklearn", .15)):
                for key in CLOCKS:
                    ratios = [r[old]["timing"][key] / r["rust"]["timing"][key] for r in group]
                    print(h["cpu"], name, old, key, "min/median/max",
                          *(f"{v:.2f}" for v in (min(ratios), median(ratios), max(ratios))))
                    if key == "cpu_median_ms":
                        timing.scatter(ratios, [y + offset] * len(group), s=17, color=COLORS[old], alpha=.62)
                        timing.vlines(median(ratios), y + offset - .12, y + offset + .12,
                                      color=COLORS[old], lw=2)
    timing.set(title="a  ·  Paired CPU speedup", yticks=range(len(labels)), yticklabels=labels,
               xlabel="Reference CPU / modified Rust CPU (×)", xlim=(0, 46))
    timing.invert_yaxis()
    timing.axvline(1, lw=.8, color=".4", ls=":")
    timing.grid(axis="x", alpha=.2)
    for i, row in enumerate(files[2][1]):
        for engine, result in row["results"].items():
            ends = [t[2] / 1e9 for t in result["completed"]]
            count.step([0, *ends, 60], [*range(len(ends)+1), len(ends)], where="post",
                       lw=1.6, ls=("--" if i else "-"), color=COLORS[engine])
            count.text(61, len(ends), str(len(ends)), color=COLORS[engine], va="center", fontsize=9)
    count.set(title="b  ·  Searches completed on M5 Pro", xlim=(0, 66), ylim=(0, 45),
              xlabel="Elapsed time (s)", xticks=[0, 15, 30, 45, 60], ylabel="Complete searches")
    count.grid(alpha=.2)
    for ax in (timing, count):
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
    labels = ("Rust v0.14.0", "scikit-learn 1.10.0", "Modified Rust")
    fig.legend([Line2D([], [], color=COLORS[e], lw=2) for e in ("released", "sklearn", "rust")],
               labels, loc="outside lower center", frameon=False, ncols=3)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="directory containing search-*.jsonl")
    parser.add_argument("--svg", type=Path, required=True)
    parser.add_argument("--pdf", type=Path, required=True)
    args = parser.parse_args()
    files = check(args.root)
    with plt.rc_context({"font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold",
                         "pdf.fonttype": 42, "svg.hashsalt": "benchatlas-search"}):
        fig = draw(files)
        title = "Ridge model selection on two hosts and one-minute pilot"
        fig.savefig(args.svg, metadata={"Title": title, "Date": None})
        args.svg.write_text("".join(s.rstrip() + "\n" for s in args.svg.read_text().splitlines()))
        fig.savefig(args.pdf, metadata={"Title": title, "CreationDate": None})
        plt.close(fig)


if __name__ == "__main__":
    main()
