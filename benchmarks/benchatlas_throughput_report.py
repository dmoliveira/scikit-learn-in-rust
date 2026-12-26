"""Check the leave-one-out and SciFact recordings, then print paired speedups."""
import argparse
from hashlib import sha256
from math import isclose, isfinite
from pathlib import Path
from random import Random
from statistics import median

from benchatlas_iteration_report import read, require


OLD = "6f60bcc78ccb39873ca9494fa930055ab85e0ffa"
FIRST = "42430ad846d0ba4a080f7da17de87de0da71997f"
SECOND = "b487214d623a1a87881f7b7b51ef64ab9e7c8f19"
THIRD = "663f057aab465788df127f5f649db4a06da03d98"
RIDGE = ("baseline", "rust", "sklearn")
TEXT = ("full", "sklearn", "prior", "index", "bm25_full", "bm25")
TASKS = ("digits", "regression")
CLOCKS = ("median_ms", "cpu_median_ms")
# The digests include the benchmark dependencies at the measured revisions.
PRESS_RUNNER = "7fd11cfef93d13197d8be228b4f3a96cbdd79cfba2d6b1984d11390f72f2d2a5"
TEXT_RUNNER = "94e0d2b01d2d99e07b84282b8276f5d6f7237ab8bc6bb5fc9067e3e61455021a"
DESIGNS = {
    "first-m1": (OLD, FIRST),
    "fast-m1": (OLD, SECOND),
    "fast-m5": (OLD, SECOND),
    "increment-m1": (SECOND, THIRD),
    "slices-m1": (OLD, THIRD),
    "slices-m5": (OLD, THIRD),
}


def timing(stats, repeats=3):
    for key in CLOCKS:
        calls = stats[key.replace("median", "trials")]
        require(len(calls) == repeats and all(isfinite(t) and t > 0 for t in calls)
                and median(calls) == stats[key], f"inconsistent {key}")
    start, peak = stats["baseline_mib"], stats["peak_mib"]
    require(0 < start <= peak < float("inf") and isclose(peak - start, stats["extra_mib"]), "RSS")


def validate_rounds(rows, engines, seed):
    rng = Random(seed)
    order = list(engines)
    require(len(rows) == 6, "incomplete experiment")
    for i, row in enumerate(rows):
        if i % 2 == 0:
            rng.shuffle(order)
        require(row["round"] == i + 1 and list(row["results"]) == (order[::-1] if i % 2 else order),
                "incorrect round or engine order")


def validate_ridge(h, rows, original, builds, selections):
    require(h["hashes"] == original["hashes"] and h["shapes"] == original["shapes"], "Ridge inputs")
    require(list(h["grids"]) == ["default", "31", "101"] and h["grids"]["default"] == [.1, 1., 10.],
            "penalty grids")
    for count in (31, 101):
        grid = h["grids"][str(count)]
        require(len(grid) == count and all(isclose(a, 10**(-2 + 5*j/(count-1)), rel_tol=1e-13)
                                            for j, a in enumerate(grid)), "log-spaced penalties")
    require([r["name"] for r in rows] == [n for n in TASKS for _ in range(6)], "Ridge workloads")
    for name in TASKS:
        group = [r for r in rows if r["name"] == name]
        validate_rounds(group, RIDGE, 42)
        hashes = {}
        for row in group:
            results = row["results"]
            for e, record in results.items():
                build = {"baseline": h["baseline_revision"], "rust": h["candidate_revision"], "sklearn": "sklearn"}[e]
                require(builds.setdefault(build, record["identity"]) == record["identity"], "Ridge wheel")
                require(list(record["grids"]) == list(h["grids"]), "missing grid")
                for g, item in record["grids"].items():
                    timing(item["total"])
                    timing(item["response"])
                    a, v = selections.setdefault((name, g), (item["alpha"], item["best"]))
                    require(a in h["grids"][g] and item["alpha"] == a and abs(item["best"] - v) <= 1e-9,
                            "penalty or validation mismatch")
                    rust = results["baseline"]["grids"][g]
                    reference = results["sklearn"]["grids"][g]
                    if e != "sklearn":
                        require(0 <= item["max_score_gap"] <= 1e-9
                                and hashes.setdefault((e, g), item["scores_sha256"]) == item["scores_sha256"]
                                and item["prediction_sha256"] == rust["prediction_sha256"],
                                "Ridge score or Rust prediction drift")
                    if name == "digits":
                        require(item["correct"] == (338 if g == "default" else 339)
                                and item["prediction_sha256"] == reference["prediction_sha256"]
                                and item["max_prediction_gap"] == 0, "Digits predictions")
                    else:
                        require(0 <= item["max_prediction_gap"] <= 1e-9
                                and abs(item["rmse"] - reference["rmse"]) <= 1e-9, "regression predictions")


def validate_text(h, rows, screen, builds):
    frozen, = (r for r in read(screen)[1] if r["name"] == "beir")
    require(h["screen_sha256"] == sha256(screen.read_bytes()).hexdigest()
            and all(h[k] == frozen[k] for k in ("sha256", "truth_sha256", "shape", "nnz", "source", "options"))
            and (h["k"], h["k1"], h["b"]) == (10, 1.2, .75), "SciFact inputs or recipe")
    q = h["quality"]
    require(q["tfidf"] == frozen["quality"]["rust"]["score"] and q["bm25"] == frozen["naive"]
            and h["expected"]["tfidf"] == frozen["quality"]["rust"]["sha256"]
            and q["better"] + q["worse"] + q["tied"] == h["shape"][2]
            and isclose(q["bm25"] - q["tfidf"],
                        (q["better"] * q["mean_gain"] - q["worse"] * q["mean_loss"]) / h["shape"][2]),
            "SciFact quality")
    validate_rounds(rows, TEXT, 733)
    signatures = {}
    for row in rows:
        results = row["results"]
        require(results["prior"]["scores_sha256"] == results["index"]["scores_sha256"]
                and results["bm25_full"]["scores_sha256"] == results["bm25"]["scores_sha256"],
                "different same-recipe scores")
        for e, item in row["results"].items():
            build = (h["baseline_revision"] if e in ("full", "prior") else
                     h["candidate_revision"] if e in ("index", "bm25") else "sklearn")
            require(item["identity"] == builds[build], "SciFact wheel")
            recipe = "bm25" if e.startswith("bm25") else "tfidf"
            require(item["ids_sha256"] == h["expected"][recipe] and 0 <= item["max_score_gap"] < 1e-10,
                    "SciFact ranking")
            signature = item["scores_sha256"], item["serialized_bytes"]
            require(signature[1] > 0 and signatures.setdefault(e, signature) == signature, "index or score drift")
            phases = set() if build == "sklearn" else {"prepare", "weight_index"}
            if build != "sklearn" and e != "bm25":
                phases.update(("idf", "transform"))
            require(set(item["phases"]) == phases, "index profile")
            for phase in ("fit", "predict", "total"):
                timing(item[phase])
            for stats in item["phases"].values():
                timing(stats)


def validate_budget(h, rows, search, builds):
    require(h["budget_ns"] == 4_000_000_000 and h["train"] == 18_000 and h["rounds"] == 6
            and h["grid"] == search["grids"]["101"] and h["hashes"] == search["hashes"]["regression"]
            and all(h[k] == search[k] for k in ("threads", "cpu", "host", "runner_sha256",
                                                "python", "numpy", "scipy", "sklearn"))
            and h["script"] == sha256(Path(__file__).with_name("benchatlas_press_budget.py").read_bytes()).hexdigest(),
            "resampling protocol")
    validate_rounds(rows[:-1], RIDGE, 42)
    reference = rows[-1]["reference"]
    maximum = 0
    for row in rows[:-1]:
        for engine, result in row["results"].items():
            build = {"baseline": OLD, "rust": search["candidate_revision"], "sklearn": "sklearn"}[engine]
            require(result["identity"] == builds[build] and result["completed"]
                    and 0 < result["peak_mib"] < float("inf") and result["elapsed_ns"] >= h["budget_ns"],
                    "incomplete resampling run")
            elapsed = used = 0
            maximum = max(maximum, len(result["completed"]))
            for j, (seed, wall, cpu, alpha, score, rmse) in enumerate(result["completed"]):
                require(seed == 42+j and elapsed < wall < h["budget_ns"] and used < cpu <= result["cpu_ns"],
                        "late trial or skipped seed")
                require(j < len(reference), "missing independent replay")
                a, s, r = reference[j]
                require(a == alpha and a in h["grid"] and abs(s - score) <= 1e-9 and abs(r - rmse) <= 1e-9,
                        "resampling quality")
                elapsed, used = wall, cpu
    require(maximum == len(reference), "unused reference seeds")


def validate_response(h, rows, search, path):
    ref, original = search
    require((h["rounds"], h["calls"], h["repeats"]) == (6, 100, 9)
            and h["paired_sha256"] == sha256(path.read_bytes()).hexdigest()
            and h["script"] == sha256(Path(__file__).with_name("benchatlas_press_response.py").read_bytes()).hexdigest()
            and all(h[k] == ref[k] for k in ("threads", "cpu", "host", "hashes", "runner_sha256",
                                             "python", "numpy", "scipy", "sklearn")), "response protocol")
    require([r["name"] for r in rows] == [r["name"] for r in original], "response workloads")
    for name in TASKS:
        group = [r for r in rows if r["name"] == name]
        validate_rounds(group, RIDGE[:2], 42)
        expected = next(r["results"] for r in original if r["name"] == name)
        for row in group:
            for e, record in row["results"].items():
                timing(record["timing"], h["repeats"])
                require(record["identity"] == expected[e]["identity"]
                        and all(record[k] == expected[e]["grids"]["31"][k]
                                for k in ("alpha", "prediction_sha256")), "different prediction replay")


def check(root):
    old = read(root / "prediction-products.jsonl")[1][0]["trials"][0]["rust"]
    original = read(root / "search-paired.jsonl")[0]
    builds = {OLD: [old["extension_sha256"], old["wrapper_sha256"]], "sklearn": [original["sklearn"]]}
    studies, selections = {}, {}
    keys = [f"{study}-{suffix}" for study in ("press", "bm25") for suffix in DESIGNS
            if study != "bm25" or suffix != "first-m1"]
    for key in keys:
        h, rows = studies[key] = read(root / f"{key}.jsonl")
        design = DESIGNS[key.split("-", 1)[1]]
        prior = studies["press-first-m1" if key.endswith("m1") else "press-fast-m5"][0]
        require((h["rounds"], h["threads"], h["repeats"]) == (6, 1, 3)
                and h["cpu"] == ("Apple M1" if key.endswith("m1") else "Apple M5 Pro")
                and h["host"] == prior["host"] and (h["baseline_revision"], h["candidate_revision"]) == design
                and all(h[k] == original[k] for k in ("python", "numpy", "scipy", "sklearn")), "design")
        if key.startswith("press"):
            require(h["runner_sha256"] == PRESS_RUNNER, "PRESS runner")
            validate_ridge(h, rows, original, builds, selections)
        else:
            first = studies["bm25-fast-m1"][0]
            require(h["runner_sha256"] == TEXT_RUNNER
                    and all(h[k] == first[k] for k in ("quality", "expected")), "SciFact replay")
            validate_text(h, rows, root / "benchatlas-v9/screen.jsonl", builds)
    require(len({builds[r][0] for r in (OLD, FIRST, SECOND, THIRD)}) == 4, "expected four different Rust wheels")
    require(builds[OLD][1] == builds[FIRST][1] and builds[SECOND][1] == builds[THIRD][1], "changed wrappers")
    for key, search in (("press-budget-m1", "press-fast-m1"), ("press-budget-slices-m1", "press-slices-m1")):
        budget = studies[key] = read(root / f"{key}.jsonl")
        validate_budget(*budget, studies[search][0], builds)
    first = studies["press-budget-m1"][1][-1]["reference"]
    second = studies["press-budget-slices-m1"][1][-1]["reference"]
    common = min(len(first), len(second))
    require(first[:common] == second[:common], "different independent replay")
    for key, search in (("press-response-m5", "press-fast-m5"), ("press-response-slices-m5", "press-slices-m5")):
        replay = studies[key] = read(root / f"{key}.jsonl")
        validate_response(*replay, studies[search], root / f"{search}.jsonl")
    return studies


def regression(pairs):
    ratios = [[b[clock]/a[clock] for a, b in pairs] for clock in CLOCKS]
    return (all(median(c) > 1.05 for c in ratios)
            and any(sum(t > 1 for t in c) >= 5 for c in ratios))


def describe(label, pairs):
    for clock in CLOCKS:
        left, right = zip(*[(a[clock], b[clock]) for a, b in pairs])
        ratios = [a/b for a, b in zip(left, right)]
        print(label, clock, f"{median(left):.3f} -> {median(right):.3f} ms;",
              f"{median(ratios):.2f}x [{min(ratios):.2f}, {max(ratios):.2f}];",
              f"{sum(r > 1 for r in ratios)}/6 faster")
    if regression(pairs):
        print("FLAG:", label, "slower by over 5% on both clocks")


def ridge_rows(studies, host):
    """Markdown rows with a fresh baseline in each round and each pass."""
    passes = ["fast", "slices"] if host == "m5" else ["first", "fast", "slices"]
    for name in TASKS:
        for grid in ("default", "31", "101"):
            speed = []
            for stage in passes:
                _, rows = studies[f"press-{stage}-{host}"]
                group = [{e: t["grids"][grid]["total"] for e, t in row["results"].items()}
                         for row in rows if row["name"] == name]
                cpu = [r["baseline"]["cpu_median_ms"]/r["rust"]["cpu_median_ms"] for r in group]
                speed.append(f"{median(cpu):.2f}×")
            old, new = (median(r[e]["cpu_median_ms"] for r in group) for e in RIDGE[:2])
            wall = [r["baseline"]["median_ms"]/r["rust"]["median_ms"] for r in group]
            python = median(r["sklearn"]["cpu_median_ms"]/r["rust"]["cpu_median_ms"] for r in group)
            count = 3 if grid == "default" else grid
            yield (f"| {name.title()} · {count} | {old:.3f} → {new:.3f} | {' → '.join(speed)} | "
                   f"{median(wall):.2f}× [{min(wall):.2f}, {max(wall):.2f}] | {python:.2f}× |")


def retrieval_rows(studies, host):
    h, rows = studies[f"bm25-slices-{host}"]
    labels = ("Prior Rust TF-IDF + full sort", "scikit-learn TF-IDF + full sort", "Prior Rust TF-IDF index",
              "Revised Rust TF-IDF index", "NumPy/SciPy BM25 + full sort", "Rust BM25 index")
    for engine, label in zip(TEXT, labels):
        group = [r["results"][engine] for r in rows]

        def value(phase, k="cpu_median_ms"):
            return median(r[phase][k] for r in group)

        quality = h["quality"]["bm25" if engine.startswith("bm25") else "tfidf"]
        yield (f"| {label} | {value('fit'):.3f} | {value('predict'):.3f} | "
               f"{value('total'):.3f} / {value('total', 'median_ms'):.3f} | {value('total', 'peak_mib'):.2f} | "
               f"{value('fit', 'extra_mib'):.2f} / {value('predict', 'extra_mib'):.2f} | "
               f"{group[0]['serialized_bytes']:,} | {quality:.6f} |")


def budget_rows(studies):
    _, rows = studies["press-budget-slices-m1"]
    for engine, label in zip(RIDGE, ("Prior Rust", "Third Rust build", "scikit-learn")):
        runs = [r["results"][engine] for r in rows[:-1]]
        counts = [len(r["completed"]) for r in runs]
        wall, cpu = (median(r[k] for r in runs) / 1e9 for k in ("elapsed_ns", "cpu_ns"))
        peak = median(r["peak_mib"] for r in runs)
        yield (f"| {label} | {', '.join(map(str, counts))} | {median(counts):g} | "
               f"{wall:.3f} / {cpu:.3f} | {peak:.2f} |")


def report(studies):
    for key, (h, rows) in studies.items():
        print("\n" + key)
        if key.startswith("press-budget"):
            for engine in RIDGE:
                runs = [r["results"][engine] for r in rows[:-1]]
                print(engine, "counts", [len(r["completed"]) for r in runs], "median peak MiB",
                      round(median(r["peak_mib"] for r in runs), 2))
            print("seeds independently checked", len(rows[-1]["reference"]))
            for e in ("baseline", "sklearn"):
                ratios = [len(r["results"]["rust"]["completed"])/len(r["results"][e]["completed"])
                          for r in rows[:-1]]
                print(f"paired completions vs {e}: {median(ratios):.2f}x")
        elif key.startswith("press-response"):
            for name in TASKS:
                group = [r["results"] for r in rows if r["name"] == name]
                describe(f"{name} 100 predictions", [(r["baseline"]["timing"], r["rust"]["timing"])
                                                      for r in group])
        elif key.startswith("press"):
            for name in TASKS:
                for g in h["grids"]:
                    group = [{e: v["grids"][g] for e, v in r["results"].items()}
                             for r in rows if r["name"] == name]
                    for engine in ("baseline", "sklearn"):
                        describe(f"{name} {g} {engine}/rust", [(t[engine]["total"], t["rust"]["total"])
                                                               for t in group])
                    describe(f"{name} {g} prediction", [(t["baseline"]["response"], t["rust"]["response"])
                                                        for t in group])
                    print("peak MiB (prior/new/sklearn)", *(f"{median(t[e]['total']['peak_mib'] for t in group):.2f}"
                                                          for e in RIDGE))
        else:
            print(h["quality"])
            for e in TEXT:
                group = [r["results"][e] for r in rows]
                print(e, "snapshot bytes", group[0]["serialized_bytes"])
                for phase in ("fit", "predict", "total", *group[0]["phases"]):
                    stats = [t[phase] if phase in t else t["phases"][phase] for t in group]
                    print(phase, "elapsed/CPU ms, peak/extra MiB",
                          *(f"{median(s[k] for s in stats):.3f}" for k in (*CLOCKS, "peak_mib", "extra_mib")))
            for a, b in (("prior", "index"), ("full", "index"), ("bm25_full", "bm25"), ("prior", "bm25")):
                for phase in ("fit", "predict", "total"):
                    describe(f"{a}/{b} {phase}", [(r["results"][a][phase], r["results"][b][phase]) for r in rows])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--tables", action="store_true", help="print the Markdown rows in the report")
    args = parser.parse_args()
    studies = check(args.root)
    if args.tables:
        print("budget", *budget_rows(studies), sep="\n")
        for table in (ridge_rows, retrieval_rows):
            for host in ("m1", "m5"):
                print(host, *table(studies, host), sep="\n")
    else:
        report(studies)
