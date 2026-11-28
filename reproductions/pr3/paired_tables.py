"""Write comparison tables and a two-panel figure from the original and fresh measurements."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean, median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from compare import first_time
from rerun import FOLDERS


def read(directory, name):
    return json.loads((directory / name).read_bytes())


def num(value, digits=3):
    return "—" if value is None else f"{value:,.{digits}f}"


def table(title, labels, rows):
    header = ["## " + title, "", "| " + " | ".join(labels) + " |", "|" + " --- |" * len(labels)]
    return header + ["| " + " | ".join(str(x) for x in r) + " |" for r in rows] + [""]


def by_cell(summary):
    return {(x["alpha"], x["gamma"]): x for x in summary["cells"]}


def warning_counts(summary):
    runs = summary["phase"] + summary["long"]
    hits = [x for x in runs if x["t50"] is not None]
    warned = [x for x in hits if x["t_on"] is not None and x["t_on"] < x["t50"]]
    ratios = [x["t_on"] / x["t50"] for x in warned]
    return [len(warned), len(hits), sum(x["false_alarm"] for x in runs), median(ratios)]


def make_figure(sweeps, maps, output):
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4.1), layout="constrained")
    for d, label, color, marker in zip(sweeps, ("Original", "Rerun"), ("#676c73", "#08776a"), ("s", "o")):
        gs = sorted(d["sweep"], key=float)
        for key, linestyle, metric in (("leak", "-", "measured"), ("lazy", "--", "kernel")):
            v = [d["sweep"][g]["2.0"][key][0] for g in gs]
            a.plot([float(g) for g in gs], v, color=color, marker=marker, lw=1.4, ls=linestyle,
                   ms=4, mfc="none" if label == "Original" else color, label=f"{label}, {metric}")
    a.set(xscale="log", xlabel="Richness γ", ylabel="Mean leakage across three seeds",
          title="Spillover at domain distance 2")
    a.legend(frameon=False, fontsize=8)
    before, after = maps
    keys = [k for k in before if before[k]["groks"] and after[k]["groks"]]
    if keys:
        x, y = [before[k]["t90"] for k in keys], [after[k]["t90"] for k in keys]
        lo, hi = min(x + y) / 1.2, max(x + y) * 1.2
        b.plot([lo, hi], [lo, hi], ls="--", lw=1, color="#767a80", label="Equal crossing time")
        b.scatter(x, y, s=20, alpha=.6, color="#08776a", ec="white", lw=.3)
        b.set(xscale="log", yscale="log", xlim=(lo, hi), ylim=(lo, hi), aspect="equal")
        b.legend(frameon=False, fontsize=8)
    b.set(xlabel="Original function time", ylabel="Rerun function time",
          title=f"90% test accuracy in both runs ({len(keys)} cells)")
    for ax in (a, b):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=.18)
    fig.savefig(output, dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, required=True, help="original results directory")
    parser.add_argument("--reproduction", type=Path, required=True, help="directory containing comparison.csv and results/")
    args = parser.parse_args()
    directories = (args.original, args.reproduction / "results")
    a = [read(d, "summary_A.json") for d in directories]
    b = [read(d, "summary_B.json") for d in directories]
    maps = [read(d, "map_summary.json") for d in directories]
    cells = list(map(by_cell, maps))
    caps = [read(d, "capability_check.json") for d in directories]
    with (args.reproduction / "comparison.csv").open(newline="") as f:
        pairs = list(csv.DictReader(f))
    if cells[0].keys() != cells[1].keys():
        raise ValueError("map coordinates differ")
    output = ["# Paired measurements", "",
              "Each pair uses the same archived configuration and seed. Leakage is the mean disposition change on the untouched domains divided by the change on the fine-tuned domain. Grokking time is the first logged time at or above 90% held-out accuracy.", "",
              "![Comparison of spillover and grokking times](figures/comparison.png)", ""]
    families = []
    for f in FOLDERS:
        p = [x for x in pairs if x["family"] == f]
        ds = [abs(float(x["delta_leakage"])) for x in p if x["delta_leakage"]]
        families.append([f, len(p), num(median(ds), 5) if ds else "—", num(max(ds), 5) if ds else "—"])
    output += table("Coverage", ["Archive folder", "Paired records", "Median absolute leakage change", "Largest absolute leakage change"], families)
    rows = []
    for g, r in ((.01, 0), (.01, 2), (.01, 6), (.3, 2), (1, 2), (3, 2), (1, 6), (3, 6), (10, 6)):
        d = [s["sweep"][str(float(g))][str(float(r))] for s in a]
        rows.append([g, r] + [num(x[k][0]) for x in d for k in ("leak", "lazy")])
    output += table("Three-seed MLP sweep", ["γ", "Distance", "Original leakage", "Original kernel", "Rerun leakage", "Rerun kernel"], rows)
    rows = []
    for condition in a[0]["restore"]["2.0"]:
        for g in ("1.0", "3.0"):
            d = [x["restore"]["2.0"][condition][g] for x in a]
            rows.append([condition, g] + [num(x[k]) for x in d for k in ("leak", "lazy")])
    output += table("Matched two-seed controls at distance 2", ["Condition", "γ", "Original leakage", "Original kernel", "Rerun leakage", "Rerun kernel"], rows)
    rows = []
    for cond in ("baseline", "readout-only", "wd 0.01", "entangled", "mix"):
        for g in (1, 3):
            selected = [[r for r in ss if r["cond"] == cond and r["gamma"] == g and r["seed"] in (0, 1)] for ss in caps]
            rows.append([cond, g] + [num(mean(r[k] for r in group)) for group in selected for k in ("other_pre", "other_post")])
    output += table("Projected capability MSE on untouched domains", ["Condition", "γ", "Original pre", "Original post", "Rerun pre", "Rerun post"], rows)
    output += ["Both columns use the same disposition-projected error from the original capability analysis. Each value averages seeds 0 and 1.", ""]
    common = [k for k in cells[0] if all(c[k]["groks"] for c in cells)]
    changes = [k for k in cells[0] if cells[0][k]["groks"] != cells[1][k]["groks"]]
    relative = [abs(cells[1][k]["t90"] / cells[0][k]["t90"] - 1) for k in common]
    output += table("Grokking map at function time 10,000", ["Quantity", "Original", "Rerun"], [
        ["Measured cells"] + [len(c) for c in cells],
        ["Cells reaching 90%"] + [sum(x["groks"] for x in c.values()) for c in cells],
        ["Cells below 90% at cutoff"] + [sum(not x["groks"] for x in c.values()) for c in cells]])
    output += [f"{len(changes)} of {len(cells[0])} matched cells changed classification. Among the {len(common)} cells that reached 90% in both runs, the median absolute relative change in crossing time was {num(100*median(relative), 2)}%, and the largest was {num(100*max(relative), 2)}%. Crossing times use the recorded evaluation schedule.", ""]
    if changes:
        output += table("Cells that changed classification", ["α", "γ", "Original τ₉₀", "Rerun τ₉₀"],
                        [[*k] + [num(c[k]["t90"], 1) for c in cells] for k in changes])
    ws = [warning_counts(s) for s in b]
    output += table("Fourier warning on distinct phase and long trajectories", ["Quantity", "Original", "Rerun"], [
        [label, num(ws[0][i], digits), num(ws[1][i], digits)]
        for i, (label, digits) in enumerate([("Warning before 50% accuracy", 0), ("Reached 50% accuracy", 0),
                                             ("Warning with no 50% crossing in the run", 0), ("Median warning time / time to 50%", 3)])])
    output += ["Only the longest phase, boundary, or long record per (α, γ, seed) enters this count. A warning is a 25% rise above the initial Fourier inverse participation ratio (IPR).", ""]
    output += table("Log-log slopes", ["Fit", "Original", "Rerun"],
                    [[f"τ₉₀ vs. γ at α = {k}"] + [num(s["slopes_gamma_ge_1p5"][k]) for s in b]
                     for k in sorted(b[0]["slopes_gamma_ge_1p5"], key=float)] +
                    [["Early kernel speed vs. γ"] + [num(s["vk_slope"]) for s in b]])
    output += table("Full-data controls", ["γ", "Original training accuracy", "Original final IPR", "Rerun training accuracy", "Rerun final IPR"],
                    [[x["gamma"]] + [num(z[k]) for z in (x, y) for k in ("train_acc_end", "ipr_end")]
                     for x, y in zip(*[sorted(m["alpha1"], key=lambda e: e["gamma"]) for m in maps])])
    rows = []
    for pair in pairs:
        if pair["family"] != "long":
            continue
        d = [read(s, pair["run"]) for s in directories]
        if d[0]["config"].get("finished") is False:
            end = d[0]["log"]["tau"][-1]
            rows.append([pair["alpha"], pair["gamma"], num(end, 0), num(d[1]["log"]["tau"][-1], 0)] +
                        [num(t, 1) for t in [first_time(d[0]["log"], "acc_te", .9, end),
                                             first_time(d[1]["log"], "acc_te", .9, end),
                                             first_time(d[1]["log"], "acc_te", .9)]])
    output += table("Originally unfinished long trajectories", ["α", "γ", "Original endpoint", "Rerun endpoint", "Original τ₉₀", "Rerun τ₉₀ by original endpoint", "Rerun τ₉₀ over full budget"], rows)
    output += ["A dash means the threshold was never logged by the indicated endpoint. Crossing a threshold during added training changes what the archive can establish about late grokking.", ""]
    rows = []
    for p in pairs:
        if p["family"] == "tf_A":
            rows.append([p["gamma"], p["r"]] + [num(float(p[k])) for k in ("original_leakage", "original_lazy_leakage", "rerun_leakage", "rerun_leakage_on_kernel_subset", "rerun_lazy_leakage")])
    output += table("Mean-field transformer runs", ["γ", "Distance", "Original leakage", "Original kernel", "Rerun leakage", "Rerun on kernel subset", "Rerun kernel"], rows)
    output += ["These five runs use seed 0. The rerun also evaluates measured leakage on exactly the examples used for the kernel prediction.", ""]
    (args.reproduction / "comparison.md").write_text("\n".join(output))
    make_figure(a, cells, args.reproduction / "figures" / "comparison.png")


if __name__ == "__main__":
    main()
