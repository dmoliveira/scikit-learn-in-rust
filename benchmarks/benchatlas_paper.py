"""Rebuild the working paper and its two figures in a fresh directory."""
import argparse
import os
from pathlib import Path
import re
import shutil
from statistics import median
import subprocess
import sys
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

from benchatlas_search_figure import check, read


def check_tables(data, source):
    """Keep the TeX standalone, but derive every table cell from the recordings."""
    files = check(data)
    release, _ = read(data / "quality-binary.jsonl")
    original, revised = (read(data / f"{name}.jsonl")[1][0]["trials"][0]["baseline"]
                         for name in ("kmeans-query-paired", "prediction-products"))
    identities = files[0][1][0]["results"]
    for engine, trial in (("released", original), ("rust", revised)):
        if identities[engine]["identity"] != [trial["extension_sha256"], trial["wrapper_sha256"]]:
            raise ValueError(f"{engine}: different search and clustering wheels")
    if identities["released"]["identity"] != [release["extension"], release["wrapper"]]:
        raise ValueError("different release in quality studies")

    paired, minutes = [], []
    for task in ("digits", "regression"):
        for header, rows in files[:2]:
            host = header["cpu"].removeprefix("Apple ")
            group = [r["results"] for r in rows if r["names"] == [task]]
            times = [[r[e]["timing"]["cpu_median_ms"] for r in group]
                     for e in ("released", "rust", "sklearn")]
            speedup = median(a/b for a, b in zip(*times[:2], strict=True))
            paired.append([host, task.title(), *(f"{median(t):.2f}" for t in times), f"{speedup:.2f}"])
    for header, rows in files[2:]:
        for engine, label in (("rust", "Modified Rust"), ("sklearn", r"\sk{}")):
            runs = [row["results"][engine] for row in rows]
            minutes.append([header["cpu"].removeprefix("Apple "), label,
                            " / ".join(str(len(r["completed"])) for r in runs),
                            " / ".join(f"{r['cpu_ns']/1e9:.2f}" for r in runs),
                            " / ".join(f"{r['peak_mib']:,.0f}" for r in runs)])
    tables = re.findall(r"\\midrule(.*?)\\bottomrule", source, re.DOTALL)
    if len(tables) != 2:
        raise ValueError("expected the paired and deadline tables")
    for name, tex, rows in zip(("paired", "minute"), tables, (paired, minutes), strict=True):
        actual = [[cell.strip() for cell in row.split("&")] for row in tex.split(r"\\") if row.strip()]
        if actual != rows:
            raise ValueError(f"{name} table differs from recordings; expected {rows}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--offline", action="store_true", help="use only cached Tectonic resources")
    args = parser.parse_args()
    target = args.directory.resolve()
    target.mkdir(parents=True, exist_ok=False)
    scripts = Path(__file__).resolve().parent
    data = scripts.parent / "docs/research"
    env = dict(os.environ, MPLBACKEND="Agg")
    tex = "scientific-iteration.tex"
    for report in ("iteration", "quality"):
        subprocess.run([sys.executable, "-B", scripts / f"benchatlas_{report}_report.py", data],
                       check=True, stdout=subprocess.DEVNULL, timeout=120)
    check_tables(data, (data / tex).read_text(encoding="utf-8"))
    for name, figure, inputs in (
        ("iteration", "iteration-budget",
         [data / "iteration-budget-paired.jsonl", data / "kmeans-query-paired.jsonl"]),
        ("search", "model-search", [data]),
    ):
        subprocess.run([sys.executable, "-B", scripts / f"benchatlas_{name}_figure.py", *inputs,
                        "--svg", target / f"{figure}.svg", "--pdf", target / f"{figure}.pdf"],
                       check=True, env=env, timeout=120)
        if (target / f"{figure}.svg").read_bytes() != (data / f"{figure}.svg").read_bytes():
            raise ValueError(f"{figure}: plot differs from archive; check Matplotlib and fonts")
    shutil.copyfile(data / tex, target / tex)
    command = ["tectonic", "--untrusted", "--keep-logs"]
    if args.offline:
        command.append("-C")
    subprocess.run([*command, tex], check=True, cwd=target, timeout=900)
    log = (target / "scientific-iteration.log").read_text(encoding="utf-8")
    if any(message in log for message in ("Overfull", "undefined references", "LaTeX Warning:")):
        raise ValueError("check the typesetting log before packaging")
    with ZipFile(target / "manuscript-source.zip", "x") as archive:
        for name in (tex, "iteration-budget.pdf", "model-search.pdf"):
            archive.writestr(ZipInfo(name), (target / name).read_bytes(), compress_type=ZIP_DEFLATED)


if __name__ == "__main__":
    main()
