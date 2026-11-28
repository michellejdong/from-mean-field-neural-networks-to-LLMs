"""Part B analysis: grokking time vs (gamma, alpha), early-warning lead times and false alarms, kernel speed.

    python scripts/analyze_B.py
Writes figures/B_*.png, results/summary_B.json, docs/results_B.md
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
RAMP = ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0e3d7e", "#082a57"]
plt.rcParams.update({
    "font.size": 10.5, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2,
    "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 11,
    "axes.titlecolor": INK, "axes.titleweight": "bold", "legend.frameon": False, "legend.labelcolor": INK2,
})


def first(tau, vals, thr):
    for t, v in zip(tau, vals):
        if v is not None and v >= thr:
            return float(t)
    return None


def metrics(f):
    d = json.load(open(f)); c = d["config"]; L = d["log"]
    tau = np.array(L["tau"], float); te = L["acc_te"]; ipr = L["ipr"]
    ipr0 = ipr[0]
    t_on = first(tau, ipr, 1.25 * ipr0)
    t50, t90 = first(tau, te, 0.5), first(tau, te, 0.9)
    vk = [(t, v) for t, v in zip(tau, L.get("vK", [])) if v is not None]
    vk_early = [v for t, v in vk if 2 <= t <= 50]
    return dict(file=os.path.basename(f), p=c["p"], frac=c["frac"], gamma=c["gamma"], seed=c["seed"],
                tau_end=float(tau[-1]), t50=t50, t90=t90, t_on=t_on, ipr_end=float(ipr[-1]),
                ipr_max=float(max(ipr)), false_alarm=bool(t_on is not None and t50 is None),
                lead=(t50 - t_on) if (t50 is not None and t_on is not None) else None,
                vk_early=float(np.mean(vk_early)) if vk_early else None,
                vk_curve=[(float(t), float(v)) for t, v in vk])


def style(ax):
    ax.tick_params(length=0); ax.set_axisbelow(True)


def main():
    phase0 = [metrics(f) for d in ("B_phase", "B_boundary") for f in glob.glob(os.path.join(ROOT, "results", d, "*_long.json"))]
    longr = [metrics(f) for f in glob.glob(os.path.join(ROOT, "results", "long", "*_long.json"))]
    best = {}
    for m in phase0 + longr:                                   # one record per (alpha, gamma, seed): the longest run
        k = (m["frac"], m["gamma"], m["seed"])
        if k not in best or m["tau_end"] > best[k]["tau_end"]:
            best[k] = m
    phase = [m for m in best.values() if m["frac"] >= 0.45]
    longr = [m for m in best.values() if m["frac"] < 0.45]
    S = dict(phase=[{k: v for k, v in m.items() if k != "vk_curve"} for m in phase],
             long=[{k: v for k, v in m.items() if k != "vk_curve"} for m in longr])
    if phase:
        fracs = sorted({m["frac"] for m in phase}); colF = dict(zip(fracs, RAMP[1:1 + len(fracs)]))
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.4), dpi=200)
        for fr in fracs:
            G = sorted({m["gamma"] for m in phase if m["frac"] == fr})
            ys, cens = [], []
            for g in G:
                runs = [m for m in phase if m["frac"] == fr and m["gamma"] == g]
                hit = [m["t90"] for m in runs if m["t90"] is not None]
                ys.append(np.exp(np.mean(np.log(hit))) if len(hit) == len(runs) else np.nan)
                cens.extend((g, m["tau_end"]) for m in runs if m["t90"] is None)
                if 0 < len(hit) < len(runs):
                    a1.scatter([g] * len(hit), hit, color=colF[fr], s=25)
            ok = [(g, y) for g, y in zip(G, ys) if np.isfinite(y) and g >= 1.5]
            slope = float(np.polyfit(np.log([g for g, _ in ok]), np.log([y for _, y in ok]), 1)[0]) if len(ok) >= 3 else None
            S.setdefault("slopes_gamma_ge_1p5", {})[str(fr)] = slope
            lab = f"α = {fr:g}" + (f"  (slope {slope:.2f} for γ ≥ 1.5)" if slope is not None else "")
            a1.plot(G, ys, "-o", color=colF[fr], lw=2, ms=6, mec="white", mew=1, label=lab)
            a1.plot([g for g, _ in cens], [t for _, t in cens], "^", color=colF[fr], ms=7, mfc="white", mew=1.5)
        a1.set_xscale("log"); a1.set_yscale("log")
        from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
        a1.xaxis.set_major_locator(FixedLocator(sorted({m["gamma"] for m in phase})))
        a1.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}")); a1.xaxis.set_minor_locator(NullLocator())
        a1.set_xlabel("richness γ"); a1.set_ylabel("τ at 90% test accuracy")
        a1.set_title("Grokking time vs γ (open ▲ = not reached by then)", loc="left"); a1.legend(fontsize=9)
        G_all = sorted({m["gamma"] for m in phase + longr})
        lg = np.log([min(G_all), max(G_all)])
        colG = {g: RAMP[int(round((np.log(g) - lg[0]) / max(lg[1] - lg[0], 1e-9) * (len(RAMP) - 1)))] for g in G_all}
        allr = phase + longr
        top = max([m["tau_end"] for m in allr] + [10])
        for m in allr:
            if m["t_on"] is None:
                continue
            c = colG.get(m["gamma"], INK2)
            if m["t50"] is not None:
                a2.plot(m["t_on"], m["t50"], "o", color=c, ms=6, mec="white", mew=1)
            else:
                a2.plot(m["t_on"], top * 1.6, "x", color=c, ms=7, mew=2)
        lo = 1
        a2.plot([lo, top * 2], [lo, top * 2], color=AXIS, ls="--", lw=1.2)
        a2.axhline(top * 1.6, color=GRID, lw=6, zorder=0)
        a2.text(5e3, top * 1.6, "no grokking within budget", va="center", fontsize=8.5, color=INK2)
        a2.set_xscale("log"); a2.set_yscale("log")
        a2.set_xlabel("τ when the IPR first rises 25% (warning)"); a2.set_ylabel("τ at 50% test accuracy")
        a2.set_title("Early warning: points above the dashed line = warning came first", loc="left")
        for g in G_all:
            a2.plot([], [], "o", color=colG[g], label=f"γ = {g:g}")
        a2.legend(fontsize=8.5, loc="lower right", ncol=2)
        for ax in (a1, a2):
            style(ax)
        fig.suptitle("Part B: grokking phase diagram and early-warning signal (p = 59, N = 512)", x=0.01, ha="left",
                     fontsize=11.5, color=INK, fontweight="bold")
        fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(os.path.join(FIG, "B_phase.png"), facecolor="white")
        plt.close(fig)
        # kernel speed
        sel = [m for m in phase if m["frac"] == 0.5 and m["seed"] == 0 and m["vk_curve"]]
        if sel:
            fig, (b1, b2) = plt.subplots(1, 2, figsize=(11, 4.2), dpi=200)
            for m in sorted(sel, key=lambda m: m["gamma"]):
                t, v = zip(*m["vk_curve"])
                b1.plot(t, v, color=colG.get(m["gamma"], INK2), lw=1.8, label=f"γ = {m['gamma']:g}")
            b1.set_xscale("log"); b1.set_yscale("log"); b1.set_xlabel("τ"); b1.set_ylabel("v_K = |ΔK| / (|K| Δτ)")
            b1.set_title("Kernel speed during training (α = 0.5)", loc="left"); b1.legend(fontsize=9)
            pts = [(m["gamma"], m["vk_early"]) for m in phase if m["vk_early"]]
            if pts:
                g, v = zip(*pts)
                b2.plot(g, v, "o", color=RAMP[3], ms=6, mec="white", mew=1)
                gg = np.array(sorted(set(g))); slope = float(np.polyfit(np.log(g), np.log(v), 1)[0])
                S["vk_slope"] = slope
                ref1 = np.median(np.array(v) / np.array(g)); ref2 = np.median(np.array(v) / np.array(g) ** 2)
                b2.plot(gg, ref1 * gg, color=AXIS, ls=":", lw=1.2); b2.text(gg[-1], ref1 * gg[-1], "  ∝ γ", color=INK2, va="center")
                b2.plot(gg, ref2 * gg ** 2, color=AXIS, ls="--", lw=1.2); b2.text(gg[-1], ref2 * gg[-1] ** 2, "  ∝ γ²", color=INK2, va="center")
                b2.set_xscale("log"); b2.set_yscale("log"); b2.set_xlabel("richness γ")
                b2.set_ylabel("mean v_K for 2 ≤ τ ≤ 50")
                b2.set_title(f"Early kernel speed vs γ: slope {slope:.2f} (± pairs cancel the γ¹ term)", loc="left")
            for ax in (b1, b2):
                style(ax)
            fig.tight_layout(); fig.savefig(os.path.join(FIG, "B_kernel_speed.png"), facecolor="white"); plt.close(fig)
    json.dump(S, open(os.path.join(ROOT, "results", "summary_B.json"), "w"), indent=1)
    lines = ["# Part B results (auto-generated by scripts/analyze_B.py)", "",
             "| α | γ | seed | τ end | IPR onset | test 50% | test 90% | false alarm | final IPR |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    fmt = lambda x: "—" if x is None else f"{x:.3g}"
    for m in sorted(S["phase"] + S["long"], key=lambda m: (m["frac"], m["gamma"], m["seed"], m["tau_end"])):
        lines.append(f"| {m['frac']:g} | {m['gamma']:g} | {m['seed']} | {m['tau_end']:.3g} | {fmt(m['t_on'])} | "
                     f"{fmt(m['t50'])} | {fmt(m['t90'])} | {'yes' if m['false_alarm'] else ''} | {m['ipr_end']:.3f} |")
    lines += ["", "## Figures", ""] + [f"![{t}](../figures/{f})\n" for t, f in (
        ("Grokking phase diagram", "B_phase.png"), ("Kernel speed vs gamma", "B_kernel_speed.png"),
        ("Long runs", "grokking_long.png")) if os.path.exists(os.path.join(ROOT, "figures", f))]
    open(os.path.join(ROOT, "docs", "results_B.md"), "w").write("\n".join(lines) + "\n")
    print("phase runs:", len(phase), "long runs:", len(longr))


if __name__ == "__main__":
    main()
