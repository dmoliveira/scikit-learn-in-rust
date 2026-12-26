"""Render the fixed-budget counts and sampled query RSS for the manuscript."""
import argparse
import json
from pathlib import Path
from statistics import median

from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator


ENGINES = (
    ("released", "baseline", "Rust v0.14.0", "#495c73", "o"),
    ("candidate", "rust", "Rust with bounded copies", "#a64929", "s"),
    ("sklearn", "sklearn", "scikit-learn 1.10.0", "#087873", "^"),
)


def read(path):
    with path.open() as stream:
        header = json.loads(next(stream))
        return header, list(map(json.loads, stream))


def draw(workflow, phase):
    header, rounds = read(workflow)
    phase_header, cases = read(phase)
    pixels, = (case for case in cases if (case["name"], case["tag"]) == ("mnist", "pixels"))
    groups = header["batches"]
    repeats = header["rounds"]
    counts = {n: [row for row in rounds if row["batches"] == n] for n in groups}
    if (len(rounds) != len(groups) * repeats or
            any([row["round"] for row in group] != list(range(1, repeats + 1))
                for group in counts.values()) or len(pixels["trials"]) != phase_header["rounds"]):
        raise ValueError("incomplete measurement rounds")
    if (pixels["sha256"] != header["inputs_sha256"] or
            pixels["truth_sha256"] != header["truth_sha256"] or
            pixels["options"] != header["options"]):
        raise ValueError("phase measurements used a different workload")
    for key in ("cpu", "host", "threads", "python", "numpy", "scipy", "sklearn"):
        if header[key] != phase_header[key]:
            raise ValueError(f"phase measurements used a different {key}")

    fig, (count_ax, rss_ax) = plt.subplots(
        1, 2, figsize=(7.8, 3.45), width_ratios=(1.24, 1), layout="constrained",
    )
    handles = []
    for i, (engine, phase_engine, title, color, marker) in enumerate(ENGINES):
        handles.append(Line2D([], [], ls="", marker=marker, color=color, label=title))
        if engine != "sklearn":
            keys = ("extension_sha256", "wrapper_sha256")
            paired_builds = {tuple(trial[phase_engine][k] for k in keys)
                             for trial in pixels["trials"]}
            workflow_builds = {tuple(row["results"][engine]["identity"][k] for k in keys)
                               for row in rounds}
            if len(paired_builds) != 1 or paired_builds != workflow_builds:
                raise ValueError(f"different {engine} builds in the two panels")
        for j, n in enumerate(groups):
            center = j + (i - 1) * .25
            runs = [row["results"][engine] for row in counts[n]]
            values = [len(run["completed"]) for run in runs]
            if any(run["sequence_exhausted"] for run in runs):
                raise ValueError("the seed sequence capped the measured count")
            jitter = [center + (k - (len(values) - 1) / 2) * .027 for k in range(len(values))]
            count_ax.scatter(jitter, values, color=color, marker=marker, s=21, alpha=.75)
            count_ax.hlines(median(values), center - .09, center + .09, color=color, lw=2)
        memory = [run[phase_engine]["predict"]["extra_mib"] for run in pixels["trials"]]
        jitter = [i + (k - (len(memory) - 1) / 2) * .057 for k in range(len(memory))]
        rss_ax.scatter(memory, jitter, color=color, marker=marker, s=21, alpha=.75)
        value = median(memory)
        rss_ax.vlines(value, i - .18, i + .18, color=color, lw=2)
        rss_ax.annotate(f"{value:.2f}", (value, i), xytext=(6, -3),
                        textcoords="offset points", color=color, fontsize=8)

    budget = header["budget_ns"] / 1e9
    count_ax.set(title="a  ·  Fit and predict under a deadline",
                 ylabel=f"Complete trials in {budget:g} s", xlabel="Query batches per fit")
    count_ax.set_ylim(bottom=-.36)
    count_ax.set_xticks(range(len(groups)), labels=groups)
    count_ax.set_xlim(-.46, len(groups) - .54)
    count_ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    count_ax.grid(axis="y", alpha=.22)
    rss_ax.set(title="b  ·  Memory added by one query",
               xlabel="Sampled increase in RSS (MiB)", yticks=[],
               ylim=(len(ENGINES) - .64, -.36))
    rss_ax.set_xlim(-2, rss_ax.get_xlim()[1] * 1.14)
    rss_ax.grid(axis="x", alpha=.22)
    for ax in (count_ax, rss_ax):
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    fig.legend(handles=handles, loc="outside lower center", ncols=3, frameon=False)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workflow", type=Path)
    parser.add_argument("phase", type=Path)
    parser.add_argument("--svg", type=Path, required=True)
    parser.add_argument("--pdf", type=Path, required=True)
    args = parser.parse_args()
    with plt.rc_context({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "figure.dpi": 150,
        "pdf.fonttype": 42,
        "svg.hashsalt": "benchatlas-iteration",
    }):
        fig = draw(args.workflow, args.phase)
        title = "How much K-means work fits in four seconds?"
        subject = "Six paired MNIST pixel rounds: completed trials and sampled query memory."
        fig.savefig(args.svg, metadata={"Title": title, "Description": subject, "Date": None})
        # Matplotlib splits path commands across lines with trailing spaces.
        args.svg.write_text("".join(line.rstrip() + "\n" for line in args.svg.read_text().splitlines()))
        fig.savefig(args.pdf, metadata={"Title": title, "Subject": subject, "CreationDate": None})
        plt.close(fig)


if __name__ == "__main__":
    main()
