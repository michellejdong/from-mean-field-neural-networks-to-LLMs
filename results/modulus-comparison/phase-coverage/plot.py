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

# For each clock, distinguish the time of a measured crossing from four reasons
# a curve can provide no crossing time. Each column is one observed modulus.
if all(r["status"] != "missing" for r in central):
    by_cell = {(int(r["p"]), float(r["gamma"])): r for r in rows}
    tones = {20: "#177783", 50: "#a45523"}
    fig, (times_ax, states_ax) = plt.subplots(
        2, 1, figsize=(12, 5), sharex=True,
        gridspec_kw={"height_ratios": [3, 1.35]}, layout="constrained")
    status_y = {"below through cutoff": 3, "short without crossing": 2,
                "initialization only": 1, "missing": 0}
    handles = []
    for gamma, offset, marker in [(20, -.17, "o"), (50, .17, "D")]:
        tone = tones[gamma]
        xs, times, other_x, other_y = [], [], [], []
        for i, p in enumerate(sizes):
            result = by_cell[p, gamma]
            if result["status"] == "reached 90%":
                xs.append(i + offset)
                times.append(float(result["first_held90_tau"]))
            else:
                other_x.append(i + offset)
                other_y.append(status_y[result["status"]])
        handles.append(times_ax.scatter(xs, times, color=tone, s=28, marker=marker,
                                        label=f"γ = {gamma}", zorder=3))
        states_ax.scatter(other_x, other_y, color=tone, s=18, marker=marker, zorder=3)
    times_ax.set_yscale("log")
    times_ax.set_ylabel("First 90% · function time τ")
    times_ax.margins(y=.17)
    times_ax.set_title("When do clocks reach 90% on unseen sums?", loc="left",
                       fontweight="bold", fontsize=16)
    times_ax.legend(handles=handles, frameon=False, ncol=2, loc="upper right")
    states_ax.set_yticks([0, 1, 2, 3], ["Missing", "Initialization only", "Short window", "Below through cutoff"])
    states_ax.set_ylim(-.55, 3.55)
    states_ax.set_xlabel("Clock size p  ·  each column uses its own 40% split at seed 0")
    states_ax.set_xticks(range(len(sizes)), sizes, fontsize=8)
    for ax in [times_ax, states_ax]:
        ax.set_xlim(-.65, len(sizes)-.35)
        ax.grid(axis="y", alpha=.24)
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(root/"clock-crossings.png", dpi=160, bbox_inches="tight", facecolor="white")

# Compare training fit and generalization on a fixed richness across three splits.
example_clocks = (58, 71, 72)
gamma_two = {int(r["p"]): r for r in rows if float(r["gamma"]) == 2}
if all(gamma_two[p]["status"] != "missing" for p in example_clocks):
    fig, panels = plt.subplots(1, 3, figsize=(11, 3.7), sharex=True, sharey=True, layout="constrained")
    train_color, held_color = "#775783", "#087565"
    for ax, p in zip(panels, example_clocks):
        row = gamma_two[p]
        history = root / "runs" / Path(row["history_path"]).name
        log = json.loads(history.read_bytes())["log"]
        t = np.asarray(log["tau"])
        observed = (t > 0) & (t <= 10000)
        time = t[observed]
        for key, color, style in [("acc_tr", train_color, "--"), ("acc_te", held_color, "-")]:
            accuracy = 100 * np.asarray(log[key])[observed]
            ax.plot(time, accuracy, color=color, linestyle=style, lw=2)
            if key == "acc_te":
                ax.plot(time[-1], accuracy[-1], "o", color=color, ms=4.5, clip_on=False)
                reached = np.flatnonzero(accuracy >= 90)
                if len(reached):
                    i = reached[0]
                    ax.scatter(time[i], accuracy[i], marker="D", color=held_color, edgecolors="white", s=35, zorder=4)
        ax.axhline(90, color="#5f6667", linestyle=":", linewidth=1, zorder=0)
        ax.set_title(f"Clock {p} · {int(row['held_pairs']):,} held out", loc="left", fontsize=11)
        ax.set_xscale("log")
        ax.set_xticks([1, 10, 100, 1000, 10000], ["1", "10", "100", "1k", "10k"])
        ax.set_xlim(.15, 17000)
        ax.set_xlabel("Function time τ")
        ax.set_ylim(-3, 105)
        ax.grid(axis="y", alpha=.22)
        ax.spines[["top", "right"]].set_visible(False)
    panels[0].set_ylabel("Accuracy (%)")
    fig.suptitle("When does fitting the training sums carry over at γ = 2?", fontsize=15, fontweight="bold")
    keys = [Line2D([], [], color=train_color, ls="--", lw=2, label="Training sums"),
            Line2D([], [], color=held_color, lw=2, label="Held-out sums"),
            Line2D([], [], color=held_color, marker="D", ls="", label="First held-out 90%"),
            Line2D([], [], color=held_color, marker="o", ls="", label="Final observation")]
    fig.legend(handles=keys, loc="lower center", bbox_to_anchor=(.5, -.12), ncol=4, frameon=False, fontsize=9)
    fig.savefig(root / "clock-size-delayed-generalization.png", dpi=155, bbox_inches="tight", facecolor="white")
    plt.close(fig)

# Compare all eight models at the same accepted updates on the two neighboring clocks.
nearby = (42, 43)
richness = {20: "#39785c", 50: "#366aab", 100: "#a14845", 1000: "#724c85"}
matched = {(int(r["p"]), int(float(r["gamma"]))): r for r in rows
           if int(r["p"]) in nearby and float(r["gamma"]) in richness}
if all(matched[p, g]["status"] in ("reached 90%", "below through cutoff") for p in nearby for g in richness):
    fig, panels = plt.subplots(1, 2, figsize=(9.6, 3.8), sharex=True, sharey=True, layout="constrained")
    for ax, p in zip(panels, nearby):
        for g, color in richness.items():
            row = matched[p, g]
            path = root / "runs" / Path(row["history_path"]).name
            log = json.loads(path.read_bytes())["log"]
            steps = np.asarray(log["step"])
            accuracy = 100 * np.asarray(log["acc_te"])
            window = steps <= 1928
            selected = (steps == 479) | (steps == 962)
            if int(selected.sum()) != 2:
                raise ValueError(f"Missing comparison observation for clock {p}, γ = {g}")
            ax.plot(steps[window], accuracy[window], color=color, lw=2.1, label=f"γ = {g:,}")
            ax.scatter(steps[selected], accuracy[selected], color=color, edgecolor="white", lw=.6, s=34, zorder=4)
        for step in (479, 962):
            ax.axvline(step, color="#62696d", lw=.9, ls=":", zorder=0)
        ax.set(xlabel="Accepted training updates", xlim=(-25, 1965), ylim=(-2, 104))
        ax.set_xticks([0, 479, 962, 1500, 1928], ["0", "479", "962", "1,500", "1,928"])
        ax.set_title(f"Clock {p} · {int(matched[p, 20]['held_pairs']):,} held-out sums", loc="left", fontsize=11)
        ax.grid(axis="y", alpha=.23)
        ax.spines[["right", "top"]].set_visible(False)
    panels[0].set_ylabel("Held-out accuracy (%)")
    fig.suptitle("How the ranking changes between updates 479 and 962", fontweight="bold", fontsize=15)
    handles, labels = panels[-1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(.5, -.11), ncol=4, frameon=False)
    fig.savefig(root / "clock-42-43-update-counts.png", dpi=155, bbox_inches="tight", facecolor="white")
    plt.close(fig)

# Show the observation spacing and the individual updates inside the crossing interval.
resolution = root / "clock-72-73-summary.json"
if resolution.is_file():
    metadata = json.loads(resolution.read_bytes())["models"]
    with (root / "clock-72-73-updates.csv").open() as stream:
        observations = list(csv.DictReader(stream))
    fig, panels = plt.subplots(1, 2, figsize=(10, 3.9), layout="constrained")
    start = min(min(m["previous_native_update"], m["first_update"] - 1) for m in metadata)
    end = metadata[0]["first_native_update"]
    for ax, left, title in zip(panels, [0, start], ["From initialization", "Between the saved observations"]):
        for m, tone, style, marker in zip(metadata, ["#097a70", "#8b4d77"], ["-", "--"], ["o", "D"]):
            chosen = [r for r in observations if int(r["p"]) == m["p"] and int(r["update"]) >= left]
            x = [int(r["update"]) for r in chosen]
            y = [100 * int(r["held_correct"]) / m["held_total"] for r in chosen]
            ax.plot(x, y, color=tone, linestyle=style, lw=1.7, label=f"Clock {m['p']}")
            ax.scatter(m["first_update"], 100*m["first_correct"]/m["held_total"], marker=marker,
                       color=tone, edgecolor="white", lw=.7, s=50, zorder=4)
            if left:
                ax.annotate(f"{m['first_update']:,}", (m["first_update"], 100*m["first_correct"]/m["held_total"]),
                            xytext=(-5, 9 if m["p"] == 72 else -14), textcoords="offset points",
                            ha="right", color=tone, fontsize=9, fontweight="bold")
        ax.axhline(90, color="#62696c", ls=":", lw=1.1)
        ax.set_xlabel("Accepted training updates")
        ax.set_title(title, loc="left", fontsize=11)
        ax.grid(axis="y", alpha=.21)
        ax.spines[["right", "top"]].set_visible(False)
        if left:
            ax.axvline(metadata[0]["previous_native_update"], color="#93999a", ls=":", lw=.85)
            ax.axvline(end, color="#93999a", ls=":", lw=.85)
            ax.margins(x=.04, y=.12)
        else:
            ax.set_ylim(-2, 102)
    panels[0].set_ylabel("Held-out accuracy (%)")
    handles, labels = panels[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(.5, -.10), ncol=2, frameon=False)
    fig.suptitle("First 90% crossings with a score after every update", fontsize=15, fontweight="bold")
    fig.savefig(root / "clock-72-73-resolution.png", dpi=155, bbox_inches="tight", facecolor="white")
    plt.close(fig)

# Read the observation cost even when 90% was never recorded in the saved window.
budget_rows = [r for r in rows if float(r["gamma"]) in (100, 1000) and r["status"] != "missing"]
if budget_rows:
    fig, panels = plt.subplots(2, 1, figsize=(12, 6.2), sharex=True, sharey=True, layout="constrained")
    marks = {
        "reached 90%": ("o", "#087563", "Reached 90%"),
        "below through cutoff": ("s", "#a44e2d", "Below through τ = 10,000"),
        "short without crossing": ("D", "#705787", "Short window without crossing"),
        "initialization only": ("x", "#526069", "Initialization only"),
    }
    observed = {r["status"] for r in budget_rows}
    counts = [int(r["last_comparable_update"]) for r in budget_rows]
    max_count = max(counts)
    low = min((v for v in counts if v), default=1)
    low_tick = 10**int(np.floor(np.log10(low)))
    high_tick = 10**int(np.ceil(np.log10(max(10, max_count))))
    ticks = [10**k for k in range(int(np.log10(low_tick)), int(np.log10(high_tick)) + 1)]
    if 0 in counts:
        ticks = [0] + ticks
    def update_label(n):
        if n >= 1_000_000_000:
            return f"{n / 1_000_000_000:g}B"
        if n >= 1_000_000:
            return f"{n / 1_000_000:g}M"
        if n >= 1_000:
            return f"{n / 1_000:g}k"
        return str(n)
    for ax, g in zip(panels, (100, 1000)):
        group = [r for r in budget_rows if float(r["gamma"]) == g]
        for state, (marker, color, label) in marks.items():
            selected = [r for r in group if r["status"] == state]
            if selected:
                ax.scatter([sizes.index(int(r["p"])) for r in selected],
                           [int(r["last_comparable_update"]) for r in selected],
                           color=color, marker=marker, s=29, zorder=3, label=label)
        if 0 in counts:
            ax.set_yscale("symlog", linthresh=1)
            ax.set_ylim(-.12, high_tick * 1.35)
        else:
            ax.set_yscale("log")
            ax.set_ylim(low_tick / 1.35, high_tick * 1.35)
        ax.set_yticks(ticks, [update_label(n) for n in ticks], fontsize=8)
        ax.set_title(f"γ = {g:,} · {len(group)}/{len(sizes)} clocks measured", loc="left", fontsize=11)
        ax.grid(axis="y", which="major", alpha=.23)
        ax.spines[["right","top"]].set_visible(False)
        ax.set_xlim(-.65,len(sizes)-.35)
    panels[-1].set_xticks(range(len(sizes)), sizes, fontsize=8)
    panels[-1].set_xlabel("Clock size p  ·  a blank column has no matched run at this richness")
    fig.supylabel("Accepted updates at the last observation through τ = 10,000", fontsize=11)
    fig.suptitle("How much training did each high-richness run record?", fontsize=16, fontweight="bold")
    keys = [Line2D([], [], ls="", marker=marker, color=color, label=label)
            for state, (marker, color, label) in marks.items() if state in observed]
    fig.legend(handles=keys, loc="lower center", bbox_to_anchor=(.5,-.055), ncol=len(keys), frameon=False)
    fig.savefig(root / "clock-high-richness-updates.png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if (root / "clock75-matched-updates.csv").is_file():
    from replay_clock75 import plot_clock75
    plot_clock75(root / "runs", root)

if (root / "clock38-update-attempts.csv").is_file():
    from replay_clock38 import plot_attempts
    plot_attempts(root / "clock38-update-attempts.csv")


def plot_clock_outcomes(complete_rows, destination):
    """Count each clock once at each richness, retaining short observation windows."""
    from collections import Counter

    clocks = sorted({int(row['p']) for row in complete_rows})
    richness = sorted({float(row['gamma']) for row in complete_rows})
    keys = {(int(row['p']), float(row['gamma']), int(row['seed'])) for row in complete_rows}
    assert len(keys) == len(complete_rows) and keys == {(p, g, 0) for g in richness for p in clocks}
    counts = Counter((float(row['gamma']), row['status']) for row in complete_rows)
    categories = [
        ('reached 90%', 'Reached 90%', '#176b6c', 'white'),
        ('below through cutoff', 'Below through τ = 10,000', '#dfbd8f', '#302419'),
        ('short without crossing', 'Short window, no crossing', '#b6a5c9', '#302739'),
        ('initialization only', 'Initialization only', '#e2e5e7', '#253139'),
    ]
    fig, ax = plt.subplots(figsize=(9.4, 5.7), layout='constrained')
    baseline = np.zeros(len(richness), dtype=int)
    y = np.arange(len(richness))
    for state, label, color, ink in categories:
        values = np.array([counts[g, state] for g in richness])
        ax.barh(y, values, left=baseline, label=label, color=color, edgecolor='white', linewidth=.8)
        for level, (left, width) in enumerate(zip(baseline, values)):
            if width:
                ax.text(left+width/2, level, str(width), ha='center', va='center', fontsize=9, color=ink)
        baseline += values
    assert np.all(baseline == len(clocks))
    interval = 5 if len(clocks) <= 25 else 10
    ticks = [tick for tick in range(0, len(clocks), interval) if len(clocks) - tick >= 3] + [len(clocks)]
    ax.set(yticks=y, yticklabels=[f'{g:,g}' for g in richness], ylabel='Richness γ',
           xlim=(0, len(clocks)), xticks=ticks, xlabel=f'Clock sizes out of {len(clocks)}')
    ax.invert_yaxis()
    ax.spines[['top', 'right', 'left']].set_visible(False)
    ax.tick_params(axis='y', length=0)
    ax.legend(loc='upper center', bbox_to_anchor=(.5, -.12), ncol=2, frameon=False)
    fig.suptitle('How many clocks reached 90% on unseen sums?', fontsize=15, fontweight='bold')
    ax.set_title('Seed 0, 40% training. Each clock counts once per row through τ = 10,000.', loc='left', fontsize=10)
    fig.savefig(destination, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)


if len(rows) == 410 and all(row['status'] != 'missing' for row in rows):
    plot_clock_outcomes(rows, root / 'clock-outcomes-by-richness.png')
