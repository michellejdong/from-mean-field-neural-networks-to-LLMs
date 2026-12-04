"""Grokking boundary map over (alpha, gamma): which cells grok (test accuracy >= 90%) within tau = 1e4.

    python scripts/analyze_map.py
Writes figures/B_map.png, results/map_summary.json (also used by the interactive report), docs/results_map.md
"""
from __future__ import annotations

import glob, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, ListedColormap

ROOT = os.path.join(os.path.dirname(__file__), "..")
BUDGET = 1e4
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
plt.rcParams.update({"font.size": 10.5, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.titlesize": 11, "axes.titlecolor": INK, "axes.titleweight": "bold"})


def first(tau, vals, thr):
    return next((float(t) for t, v in zip(tau, vals) if v is not None and v >= thr), None)


def thin(L, n=140):
    tau = np.asarray(L["tau"], float); idx = np.where(tau > 0)[0]
    if len(idx) > n:
        lt = np.log10(tau[idx]); grid = np.linspace(lt[0], lt[-1], n)
        idx = np.unique(idx[np.searchsorted(lt, grid).clip(0, len(idx) - 1)])
    return [[round(float(tau[i]), 3), None if L["acc_te"][i] is None else round(float(L["acc_te"][i]), 4), round(float(L["acc_tr"][i]), 4),
             round(float(L["ipr"][i]), 4)] for i in idx]


def main():
    cells = {}
    map_dir = os.path.join(ROOT, "results", "B_map")
    histories = glob.glob(os.path.join(map_dir, "*_long.json"))
    histories += glob.glob(os.path.join(map_dir, "completion", "*_long.json"))
    for f in sorted(histories):
        with open(f) as stream:
            d = json.load(stream)
        c, L = d["config"], d["log"]
        key = (c["frac"], c["gamma"])
        if key in cells:
            raise ValueError(f"Duplicate wide-sweep cell {key} in {f}")
        t90 = first(L["tau"], L["acc_te"], 0.9); t50 = first(L["tau"], L["acc_te"], 0.5)
        cells[key] = dict(alpha=c["frac"], gamma=c["gamma"], t90=t90, t50=t50,
                          tau_end=float(L["tau"][-1]), ipr_end=float(L["ipr"][-1]),
                          groks=bool(t90 is not None and t90 <= BUDGET), curve=thin(L))
    # later grokking seen in longer runs (beyond the budget)
    for d_ in ("long", "B_boundary"):
        for f in glob.glob(os.path.join(ROOT, "results", d_, "*_long.json")):
            d = json.load(open(f)); c = d["config"]
            k = (c["frac"], c["gamma"])
            if k in cells and c["seed"] == 0:
                t90 = first(d["log"]["tau"], d["log"]["acc_te"], 0.9)
                cells[k]["longest_tau"] = max(cells[k].get("longest_tau", 0), float(d["log"]["tau"][-1]))
                if t90 is not None and t90 > BUDGET:
                    cells[k]["late_t90"] = t90
    A = sorted({k[0] for k in cells}); G = sorted({k[1] for k in cells})
    bound = {}
    for a in A:
        row = [cells.get((a, g)) for g in G]
        hit = [g for g, c in zip(G, row) if c and c["groks"]]
        miss = [g for g, c in zip(G, row) if c and not c["groks"]]
        g_hi = min(hit) if hit else None
        g_lo = max([g for g in miss if g_hi is None or g < g_hi], default=None)
        bound[str(a)] = dict(gamma_lo=g_lo, gamma_hi=g_hi, monotone=all(g < (g_hi or 1e9) for g in miss))
    # figure
    if cells:
        T = np.full((len(A), len(G)), np.nan)
        for i, a in enumerate(A):
            for j, g in enumerate(G):
                c = cells.get((a, g))
                if c and c["groks"]:
                    T[i, j] = c["t90"]
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.8), dpi=200, gridspec_kw=dict(width_ratios=[1.35, 1]))
        cmap = ListedColormap(plt.get_cmap("Blues")(np.linspace(0.95, 0.3, 256)))
        cmap.set_bad("#efefef")
        im = a1.imshow(np.ma.masked_invalid(T), origin="lower", aspect="auto", cmap=cmap,
                       norm=LogNorm(vmin=np.nanmin(T) if np.isfinite(T).any() else 10, vmax=BUDGET))
        for i, a in enumerate(A):
            for j, g in enumerate(G):
                c = cells.get((a, g))
                if not c:
                    txt, col = "…", INK2
                elif c["groks"]:
                    txt, col = (f"{c['t90']:.0f}" if c["t90"] < 1000 else f"{c['t90'] / 1000:.1f}k"), ("white" if c["t90"] < 300 else INK)
                else:
                    txt, col = ("late" if c.get("late_t90") else "no"), INK2
                a1.text(j, i, txt, ha="center", va="center", fontsize=8.5, color=col)
        # boundary step line
        for i, a in enumerate(A):
            gh = bound[str(a)]["gamma_hi"]
            if gh is not None:
                j = G.index(gh)
                a1.plot([j - 0.5, j - 0.5], [i - 0.5, i + 0.5], color="#ec4647", lw=2.2)
        a1.set_xticks(range(len(G))); a1.set_xticklabels([f"{g:g}" for g in G])
        a1.set_yticks(range(len(A))); a1.set_yticklabels([f"{a:g}" for a in A])
        a1.set_xlabel("richness γ"); a1.set_ylabel("training fraction α")
        a1.set_title("τ at 90% test accuracy (gray: no grokking by τ = 10⁴)", loc="left")
        cb = fig.colorbar(im, ax=a1, fraction=0.04, pad=0.02); cb.set_label("τ₉₀", color=INK2); cb.outline.set_visible(False)
        for a in A:
            b = bound[str(a)]
            lo, hi = b["gamma_lo"], b["gamma_hi"]
            if hi is not None and lo is not None:
                a2.plot([a, a], [lo, hi], color="#1b64be", lw=3, solid_capstyle="round")
                a2.plot(a, np.sqrt(lo * hi), "o", color="#1b64be", ms=5, mec="white")
            elif hi is not None:
                a2.plot(a, hi, "v", color="#1b64be", ms=7)
            elif lo is not None:
                a2.plot(a, lo, "^", color="#ec4647", ms=7)
        a2.set_yscale("log"); a2.set_xlabel("training fraction α"); a2.set_ylabel("minimum γ that groks")
        a2.set_yticks(G); a2.set_yticklabels([f"{g:g}" for g in G]); a2.minorticks_off()
        a2.grid(True, color=GRID); a2.set_axisbelow(True)
        for s in ("top", "right"):
            a2.spines[s].set_visible(False)
        a2.set_title(f"Boundary γ_min(α): bar = bracket, ▼ ≤ {min(G):g}, ▲ > {max(G):g}", loc="left")
        fig.suptitle("Where grokking happens (p = 59, N = 512, seed 0, budget τ = 10⁴)", x=0.01, ha="left",
                     fontsize=11.5, color=INK, fontweight="bold")
        fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(os.path.join(ROOT, "figures", "B_map.png"), facecolor="white")
        plt.close(fig)
    # alpha = 1 control: no test set; does the order parameter still grow?
    a1 = []
    for f in sorted(glob.glob(os.path.join(ROOT, "results", "B_alpha1", "*_long.json"))):
        d = json.load(open(f)); c = d["config"]; L = d["log"]
        a1.append(dict(gamma=c["gamma"], tau_end=float(L["tau"][-1]), ipr_end=float(L["ipr"][-1]),
                       train_acc_end=float(L["acc_tr"][-1]), t99=first(L["tau"], L["acc_tr"], 0.99), curve=thin(L)))
    if a1:
        fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=200)
        cols = ["#84b9f3", "#519ced", "#1b64be", "#0e3d7e"]
        for c_, run in zip(cols, sorted(a1, key=lambda r: r["gamma"])):
            t = [p_[0] for p_ in run["curve"]]; ip = [p_[3] for p_ in run["curve"]]
            ax.plot(t, ip, color=c_, lw=2, label=f"γ = {run['gamma']:g} (final IPR {run['ipr_end']:.2f})")
        ax.set_xscale("log"); ax.set_xlabel("function time τ"); ax.set_ylabel("Fourier IPR")
        ax.set_title("α = 1 (train on every pair): feature learning still depends on γ", loc="left")
        ax.legend(fontsize=8.5, frameon=False); ax.grid(True, color=GRID); ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        fig.tight_layout(); fig.savefig(os.path.join(ROOT, "figures", "B_alpha1.png"), facecolor="white"); plt.close(fig)
    out = dict(budget=BUDGET, alphas=A, gammas=G, boundary=bound,
               cells=[cells[k] for k in sorted(cells)], alpha1=a1)
    json.dump(out, open(os.path.join(ROOT, "results", "map_summary.json"), "w"))
    lines = ["# Grokking boundary map (auto-generated by scripts/analyze_map.py)", "",
             f"The sweep has {len(cells)} measured cells across {len(A)} training fractions and {len(G)} richness values.", "",
             "Numbers give the first logged τ at 90% held-out accuracy. "
             f"`no` means the run stayed below 90% by τ = {BUDGET:,.0f}. "
             "`late` means a longer run crossed 90% after the cutoff. … marks an unmeasured cell.", "",
             "| α \\ γ | " + " | ".join(f"{g:g}" for g in G) + " | γ_min bracket |", "|" + " --- |" * (len(G) + 2)]
    for a in A:
        r = []
        for g in G:
            c = cells.get((a, g))
            r.append("…" if not c else (f"{c['t90']:.3g}" if c["groks"] else ("late" if c.get("late_t90") else "no")))
        b = bound[str(a)]
        lo, hi = b["gamma_lo"], b["gamma_hi"]
        if hi is None:
            r.append(f"> {lo:g}")
        elif lo is None:
            r.append(f"≤ {hi:g}")
        else:
            r.append(f"({lo:g}, {hi:g}]")
        lines.append(f"| {a:g} | " + " | ".join(r) + " |")
    lines += ["", "![Grokking map](../figures/B_map.png)", ""]
    if a1:
        lines += ["## Control: α = 1 (every pair in the training set)", "",
                  "There is no test set, so [grokking](DEFINITIONS.md#def-grokking) is undefined; the question is whether the network still builds "
                  "Fourier features when a [kernel](DEFINITIONS.md#def-tangent-kernel) could fit every pair. α = 0 needs no run: with no data the gradient "
                  "is zero and the output stays exactly 0.", "",
                  "| γ | τ at 99% train accuracy | Fourier IPR at the end | τ reached |", "| --- | --- | --- | --- |"]
        for run in sorted(a1, key=lambda r: r["gamma"]):
            t99 = run["t99"]
            lines.append(f"| {run['gamma']:g} | {t99:.3g} | {run['ipr_end']:.3f} | {run['tau_end']:.3g} |" if t99 is not None else
                         f"| {run['gamma']:g} | not yet | {run['ipr_end']:.3f} | {run['tau_end']:.3g} |")
        lines += ["", "Random weights give [IPR](DEFINITIONS.md#def-fourier-ipr) ≈ 0.03, a pure cosine 0.5.", "", "![α = 1 control](../figures/B_alpha1.png)"]
    open(os.path.join(ROOT, "docs", "results_map.md"), "w").write("\n".join(lines) + "\n")
    print(f"{len(cells)} cells; boundary:", {a: (b["gamma_lo"], b["gamma_hi"]) for a, b in bound.items()})


if __name__ == "__main__":
    main()
