"""Rebuild the clock-size coverage and held-out accuracy figure from clock-grid.csv."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
import numpy as np

root = Path(__file__).resolve().parent
rows = list(csv.DictReader((root / "clock-grid.csv").open()))
levels = sorted({float(row["gamma"]) for row in rows})
sizes = sorted({int(row["p"]) for row in rows})
cmap = LinearSegmentedColormap.from_list("accuracy", ["#f4f2dd", "#9dcac0", "#00695f"])
cmap.set_bad("#e5e7e9")
fig, axes = plt.subplots(2, 1, figsize=(11.6, 6.7), gridspec_kw={"height_ratios": [1.45, 1]}, layout="constrained")
for ax, selected, title in zip(axes, [list(range(53, 63)), sizes], ["Ten neighboring clocks", "All 41 measured clock sizes"]):
    matrix = np.full((len(levels), len(selected)), np.nan)
    flags = []
    for r in rows:
        p, g = int(r["p"]), float(r["gamma"])
        if p not in selected or r["status"] == "missing":
            continue
        y, x = levels.index(g), selected.index(p)
        if r["peak_held_accuracy"]:
            matrix[y, x] = float(r["peak_held_accuracy"])
        if r["status"] in ("short without crossing", "initialization only"):
            flags.append((x, y))
    im = ax.imshow(matrix, cmap=cmap, vmin=0, vmax=1, aspect="auto", interpolation="nearest")
    for x, y in flags:
        ax.add_patch(Rectangle((x-.46, y-.45), .92, .9, fill=False, hatch="///", edgecolor="#47535b", lw=.4))
    ax.set_xticks(range(len(selected)), selected, fontsize=9 if len(selected) == 10 else 7.5)
    ax.set_yticks(range(len(levels)), [f"{g:g}" for g in levels], fontsize=8)
    ax.set_ylabel("Richness γ")
    ax.set_title(title, loc="left", fontweight="bold", fontsize=12)
    ax.set_xticks(np.arange(len(selected)+1)-.5, minor=True)
    ax.set_yticks(np.arange(len(levels)+1)-.5, minor=True)
    ax.grid(which="minor", color="white", lw=.7)
    ax.tick_params(which="both", length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
axes[-1].set_xlabel("Modulus p   ·   each column is one clock")
fig.suptitle("Best saved held-out accuracy after an update, through τ = 10,000", fontsize=16, fontweight="bold")
bar = fig.colorbar(im, ax=axes, shrink=.74, pad=.015, ticks=[0,.25,.5,.75,1])
bar.ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
fig.text(.012, -.038, "Seed 0, 40% training. Gray = no post-update observation. Hatching = a short window without a 90% crossing or initialization only.", fontsize=9)
fig.savefig(root / "clock-phase.png", dpi=150, bbox_inches="tight", facecolor="white")

# The four middle clocks have identical split fractions within each richness panel.
# A line stops at the native endpoint, including when the 90% stopping rule fires.
import json
from matplotlib.lines import Line2D
colors = {55:"#7b3896", 56:"#0e7790", 57:"#ab4d1c", 58:"#358246"}
fig, panels = plt.subplots(1, 3, figsize=(12, 3.9), layout="constrained")
for ax, gamma, limit in zip(panels, [1.25, 4.0, 20.0], [.055, 1.03, 1.03]):
    shown = 0
    for p, color in colors.items():
        raw = root / "runs" / f"grok_p{p}_f0.4_g{gamma}_wd0.0_N512_s0_long.json"
        if not raw.exists():
            continue
        log = json.loads(raw.read_bytes())["log"]
        observations = [(t, acc) for t, acc in zip(log["tau"], log["acc_te"]) if 0 < t <= 10000]
        if observations:
            times, accuracy = zip(*observations)
            ax.plot(times, np.array(accuracy)*100, color=color, linewidth=1.7)
            ax.plot(times[-1], accuracy[-1]*100, "o", color=color, ms=4, clip_on=False)
            shown += 1
    ax.set_xscale("symlog", linthresh=1)
    ax.set_xlim(0, 11000)
    ax.set_xticks([0, 1, 10, 100, 1000, 10000], ["0", "1", "10", "100", "1k", "10k"])
    ax.set_ylim(0, limit*100)
    ax.set_title(f"γ = {gamma:g}  ·  {shown}/4 clocks")
    ax.grid(axis="y", alpha=.25)
    ax.spines[["right","top"]].set_visible(False)
    if limit > .9:
        ax.axhline(90, color="#61666b", ls=":", lw=1)
    if not shown:
        ax.text(.5,.5,"Awaiting verified runs",transform=ax.transAxes,ha="center",color="#646969")
    ax.set_xlabel("Function time τ")
panels[0].set_ylabel("Held-out accuracy (%)")
panels[0].set_yticks([0,1,2,3,4,5])
fig.suptitle("Learning unseen additions on clocks 55–58", fontsize=15, fontweight="bold")
handles=[Line2D([],[],color=c,label=f"p = {p}") for p,c in colors.items()]
fig.legend(handles=handles,loc="lower center",bbox_to_anchor=(.5,-.13),ncol=4,frameon=False)
fig.savefig(root/"clock-curves.png",dpi=150,bbox_inches="tight",facecolor="white")

central = [r for r in rows if 53 <= int(r["p"]) <= 62]
if all(r["status"] != "missing" for r in central):
    shown_levels = [g for g in levels if any(float(r["gamma"]) == g and r["first_held90_tau"] for r in central)]
    fig, panels = plt.subplots(1, 2, figsize=(10.5, 4.15), layout="constrained")
    for ax, key, label in zip(panels, ["first_held90_tau", "first_held90_update"],
                              ["Function time τ at first 90%", "Accepted updates at first 90%"]):
        ticks = []
        for i, g in enumerate(shown_levels):
            hit = [r for r in central if float(r["gamma"]) == g and r["first_held90_tau"]]
            vals = [float(r[key]) for r in hit]
            positions = [i + (int(r["p"])-57.5)*.037 for r in hit]
            ax.scatter(positions, vals, facecolor="#318079", edgecolor="white", s=31, lw=.5, zorder=3)
            ax.hlines(np.median(vals), i-.25, i+.25, colors="#24282d", lw=2.4, zorder=4)
            ticks.append(f"{g:g}\n{len(hit)}/10")
        ax.set_yscale("log")
        ax.set_xticks(range(len(shown_levels)), ticks, fontsize=8)
        ax.set_xlabel("Richness γ and clocks reaching 90%")
        ax.set_ylabel(label)
        ax.grid(axis="y", alpha=.25)
        ax.spines[["right","top"]].set_visible(False)
    fig.suptitle("Function time and update count at 90% held-out accuracy", fontsize=16, fontweight="bold")
    fig.text(.012, -.05, "Each dot is one modulus from 53 to 62 at seed 0. The bars show medians among crossings. Levels with zero crossings are omitted.", fontsize=9)
    fig.savefig(root/"crossing-budgets.png",dpi=150,bbox_inches="tight",facecolor="white")
