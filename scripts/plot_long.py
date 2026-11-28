"""Figure for the long grokking runs (results/long): accuracy and Fourier IPR out to tau = 1e5 (or 1e6).

    python scripts/plot_long.py [results_dir]
"""
from __future__ import annotations

import glob, json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.join(os.path.dirname(__file__), "..")
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SHADE = {0.5: "#84b9f3", 1.0: "#519ced", 2.0: "#257de0", 3.0: "#1b64be", 5.0: "#0e3d7e"}
plt.rcParams.update({
    "font.size": 10.5, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2,
    "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 11,
    "axes.titlecolor": INK, "axes.titleweight": "bold", "legend.frameon": False,
    "legend.labelcolor": INK2,
})


def main(src=os.path.join(ROOT, "results", "long")):
    runs = [json.load(open(f)) for f in glob.glob(os.path.join(src, "grok_*_long.json"))]
    fracs = sorted({r["config"]["frac"] for r in runs}, reverse=True)
    tmax = max(max(r["log"]["tau"]) for r in runs)
    xmax = 1e6
    fig, axes = plt.subplots(len(fracs), 2, figsize=(11, 3.9 * len(fracs)), dpi=200, squeeze=False)
    for row, fr in enumerate(fracs):
        a1, a2 = axes[row]
        for r in sorted([r for r in runs if r["config"]["frac"] == fr], key=lambda r: r["config"]["gamma"]):
            g = r["config"]["gamma"]; L = r["log"]; c = SHADE.get(g, INK2)
            tau = np.array(L["tau"]); m = tau > 0
            te, tr, ipr = (np.array(L[k])[m] for k in ("acc_te", "acc_tr", "ipr"))
            a1.plot(tau[m], te, color=c, lw=2, label=f"γ = {g:g}")
            a1.plot(tau[m], tr, color=c, lw=1.1, ls=":")
            a2.plot(tau[m], ipr, color=c, lw=2, label=f"γ = {g:g}")
            if tau[m][-1] < 0.9 * tmax:                      # run ended before the longest run
                a1.plot(tau[m][-1], te[-1], "o", color=c, ms=5, mec="white", mew=1)
                a2.plot(tau[m][-1], ipr[-1], "o", color=c, ms=5, mec="white", mew=1)
            a2.annotate(f"γ = {g:g}", (tau[m][-1], ipr[-1]), xytext=(5, 0), textcoords="offset points",
                        va="center", fontsize=8.5, color=INK2)
        for ax in (a1, a2):
            ax.set_xscale("log"); ax.set_xlim(1, xmax); ax.tick_params(length=0); ax.set_axisbelow(True)
            if tmax < 0.99 * xmax:                            # region not simulated yet
                ax.axvspan(tmax, xmax, color="#f2f2f2", zorder=0, lw=0)
                ax.text(np.sqrt(tmax * xmax), 0.5, "not run yet:\nresume on laptop", transform=ax.get_xaxis_transform(),
                        ha="center", va="center", fontsize=8.5, color=INK2)
            ax.set_xlabel("function time τ = Σ η")
        a1.set_ylim(0, 1.03); a1.set_ylabel("accuracy")
        a1.set_title(f"{int(fr * 100)}% of pairs: test accuracy (solid), train (dotted)", loc="left")
        a2.set_ylabel("Fourier IPR (random ≈ 0.03, pure cosine = 0.5)")
        a2.set_title(f"{int(fr * 100)}% of pairs: order parameter", loc="left")
        if row == 0:
            a1.legend(loc="center left", fontsize=9)
    fig.suptitle(f"Grokking runs out to τ = {tmax:.0e} (p = 59, N = 512, one seed; dot = run ended there)",
                 x=0.01, ha="left", fontsize=11.5, color=INK, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    os.makedirs(os.path.join(ROOT, "figures"), exist_ok=True)
    out = os.path.join(ROOT, "figures", "grokking_long.png")
    fig.savefig(out, facecolor="white"); plt.close(fig)
    return out


if __name__ == "__main__":
    print(main(*sys.argv[1:]))
