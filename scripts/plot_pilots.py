"""Figures for the pilot runs (Part A quick sweep, Part B pilots).

    python scripts/plot_pilots.py
"""
from __future__ import annotations

import glob, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.join(os.path.dirname(__file__), "..")
FIG = os.path.join(ROOT, "figures"); os.makedirs(FIG, exist_ok=True)

INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE = {250: "#84b9f3", 300: "#6aabf1", 350: "#519ced", 450: "#257de0", 500: "#2370cd",
        550: "#1b64be", 700: "#0e3d7e"}
plt.rcParams.update({
    "font.size": 10.5, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2,
    "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 11,
    "axes.titlecolor": INK, "axes.titleweight": "bold", "legend.frameon": False,
    "legend.labelcolor": INK2,
})


def style(ax):
    ax.tick_params(length=0)
    ax.set_axisbelow(True)


def plot_spillover(src=os.path.join(ROOT, "results", "quick_spillover")):
    runs = [json.load(open(f)) for f in glob.glob(os.path.join(src, "spill_*mix0_ff0*.json"))]
    if not runs:
        return None
    gammas = sorted({r["config"]["gamma"] for r in runs})
    shades = dict(zip(gammas, [BLUE[s] for s in (250, 350, 450, 550, 700)][:len(gammas)]))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 4.2), dpi=200)
    for g in gammas:
        rr = sorted([r for r in runs if r["config"]["gamma"] == g], key=lambda r: r["config"]["r"])
        rs = np.array([r["config"]["r"] for r in rr])
        leak = np.array([r["leakage"] for r in rr]); lazy = np.array([r["lazy_leakage"] for r in rr])
        c = shades[g]
        a1.plot(rs, leak, "-o", color=c, lw=2, ms=6, mec="white", mew=1.2, label=f"γ = {g:g}")
        keep = rs > 0
        a2.plot(rs[keep], leak[keep] / lazy[keep], "-o", color=c, lw=2, ms=6, mec="white", mew=1.2,
                label=f"γ = {g:g}")
        dy = {1.0: 8, 3.0: -8, 0.01: -9}.get(g, 0)
        a2.annotate(f"γ = {g:g}", (rs[keep][-1], (leak / lazy)[keep][-1]), xytext=(7, dy),
                    textcoords="offset points", va="center", fontsize=9, color=INK2)
    a1.set_title("Leakage to domains 2–4 after fine-tuning domain 1", loc="left")
    a1.set_xlabel("domain distance r"); a1.set_ylabel("leakage (fraction of the domain-1 flip)")
    a1.set_ylim(0, 1.05); a1.legend(loc="lower left", fontsize=9)
    a2.axhline(1.0, color=AXIS, lw=1.2, ls="--")
    a2.text(1.02, 1.01, "kernel prediction", color=INK2, fontsize=9, va="bottom")
    a2.set_title("Measured ÷ frozen-kernel prediction", loc="left")
    a2.set_xlabel("domain distance r"); a2.set_ylabel("ratio (1 = lazy theory)")
    a2.set_xlim(0.8, 4.8); a2.set_ylim(0, 1.15)
    for ax in (a1, a2):
        style(ax)
    fig.suptitle("Feature learning keeps misalignment more local than kernel similarity predicts "
                 "(pilot, 1 seed, N = 512)", x=0.01, ha="left", fontsize=11.5, color=INK, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out = os.path.join(FIG, "pilot_spillover.png"); fig.savefig(out, facecolor="white"); plt.close(fig)
    return out


def plot_grokking(src=os.path.join(ROOT, "results", "pilot")):
    runs = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(src, "grok_*.json")))]
    if not runs:
        return None
    shades = {1.0: BLUE[300], 2.0: BLUE[500], 3.0: BLUE[700]}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 4.2), dpi=200)
    for r in sorted(runs, key=lambda r: r["config"]["gamma"]):
        g = r["config"]["gamma"]; L = r["log"]; tau = np.array(L["tau"]); c = shades.get(g, INK2)
        m = tau > 0
        a1.plot(tau[m], np.array(L["acc_te"])[m], color=c, lw=2, label=f"γ = {g:g}")
        a1.plot(tau[m], np.array(L["acc_tr"])[m], color=c, lw=1.2, ls=":", alpha=0.9)
        a2.plot(tau[m], np.array(L["ipr"])[m], color=c, lw=2, label=f"γ = {g:g}")
        a2.annotate(f"γ = {g:g}", (tau[m][-1], L["ipr"][-1]), xytext=(5, 0), textcoords="offset points",
                    va="center", fontsize=9, color=INK2)
    a1.set_xscale("log"); a2.set_xscale("log")
    a1.set_title("Test accuracy (solid) and train accuracy (dotted)", loc="left")
    a1.set_xlabel("function time τ = η × step"); a1.set_ylabel("accuracy"); a1.set_ylim(0, 1.03)
    a1.legend(loc="center left", fontsize=9)
    a2.set_title("Order parameter: Fourier IPR of first-layer weights", loc="left")
    a2.set_xlabel("function time τ = η × step"); a2.set_ylabel("IPR (random ≈ 0.03, pure cosine = 0.5)")
    for ax in (a1, a2):
        style(ax)
    fig.suptitle("All runs memorize at τ ≈ 20; larger γ groks far sooner (p = 59, α = 0.5, N = 512)",
                 x=0.01, ha="left", fontsize=11.5, color=INK, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out = os.path.join(FIG, "pilot_grokking.png"); fig.savefig(out, facecolor="white"); plt.close(fig)
    return out


if __name__ == "__main__":
    print(plot_spillover()); print(plot_grokking())
