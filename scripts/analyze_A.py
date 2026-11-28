"""Part A analysis: leakage vs domain distance with seeds, 'restore' conditions, width check.

    python scripts/analyze_A.py
Writes figures/A_*.png, results/summary_A.json, docs/results_A.md
"""
from __future__ import annotations

import glob, json, os
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.join(os.path.dirname(__file__), "..")
FIG = os.path.join(ROOT, "figures"); os.makedirs(FIG, exist_ok=True)
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
RAMP = ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0e3d7e"]
plt.rcParams.update({
    "font.size": 10.5, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2,
    "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 11,
    "axes.titlecolor": INK, "axes.titleweight": "bold", "legend.frameon": False, "legend.labelcolor": INK2,
})


def load(sub):
    out = []
    for f in glob.glob(os.path.join(ROOT, "results", sub, "spill_*.json")):
        d = json.load(open(f)); c = d["config"]
        out.append(dict(g=c["gamma"], r=c["r"], s=c["seed"], N=c["N"], wd=c.get("wd", 0.0),
                        ent=c.get("entangled", False), K=c.get("K", 4), mix=c.get("n_mix", 0),
                        ff=c.get("freeze_first", False), leak=d["leakage"], lazy=d["lazy_leakage"],
                        loss_max=d.get("ft_loss_max", 0.0), neuron=d.get("neuron", {})))
    return out


def ms(v):
    v = np.asarray(v, float)
    return float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else 0.0


def style(ax):
    ax.tick_params(length=0); ax.set_axisbelow(True)


def fig_sweep(rows, summary):
    if not rows:
        return
    G = sorted({x["g"] for x in rows})
    cm = plt.get_cmap("Blues"); lg = np.log10(G)
    col = {g: cm(0.35 + 0.65 * (l - lg.min()) / max(1e-9, lg.max() - lg.min())) for g, l in zip(G, lg)}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 4.2), dpi=200)
    table = defaultdict(dict)
    for g in G:
        R = sorted({x["r"] for x in rows if x["g"] == g})
        L = [ms([x["leak"] for x in rows if x["g"] == g and x["r"] == r]) for r in R]
        Z = [ms([x["lazy"] for x in rows if x["g"] == g and x["r"] == r]) for r in R]
        Q = [ms([x["leak"] / x["lazy"] for x in rows if x["g"] == g and x["r"] == r and x["lazy"] > 0.05]) for r in R]
        n = [len([x for x in rows if x["g"] == g and x["r"] == r]) for r in R]
        for r, l, z, q, k in zip(R, L, Z, Q, n):
            table[g][r] = dict(leak=l, lazy=z, ratio=q, n=k)
        R = np.array(R)
        a1.errorbar(R, [l[0] for l in L], yerr=[l[1] for l in L], fmt="-o", color=col[g], lw=2, ms=5,
                    mec="white", mew=1, capsize=3, label=f"γ = {g:g}")
        keep = R > 0
        a2.errorbar(R[keep], np.array([q[0] for q in Q])[keep], yerr=np.array([q[1] for q in Q])[keep], fmt="-o",
                    color=col[g], lw=2, ms=5, mec="white", mew=1, capsize=3)
    a1.set_title("Leakage after fine-tuning domain 1 (mean ± sd over seeds)", loc="left")
    a1.set_xlabel("domain distance r"); a1.set_ylabel("leakage"); a1.set_ylim(-0.05, 1.05)
    a1.legend(fontsize=8, loc="lower left", ncol=2)
    a2.axhline(1, color=AXIS, ls="--", lw=1.2)
    a2.set_title("Measured ÷ frozen-kernel prediction", loc="left")
    a2.set_xlabel("domain distance r"); a2.set_ylabel("ratio (1 = lazy theory)")
    for ax in (a1, a2):
        style(ax)
    nseed = max(len({x["s"] for x in rows}), 1)
    fig.suptitle(f"Part A: leakage vs domain distance ({nseed} seeds, N = 512)", x=0.01, ha="left",
                 fontsize=11.5, color=INK, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(os.path.join(FIG, "A_leakage_vs_r.png"), facecolor="white")
    plt.close(fig)
    summary["sweep"] = {str(g): {str(r): v for r, v in d.items()} for g, d in table.items()}
    # leakage vs gamma, one line per r
    Rs = sorted({x["r"] for x in rows}); cr = plt.get_cmap("Blues")
    fig, (b1, b2) = plt.subplots(1, 2, figsize=(11.5, 4.3), dpi=200)
    for i, r in enumerate(Rs):
        c = cr(0.35 + 0.65 * i / max(1, len(Rs) - 1)); gs = [g for g in G if r in table[g]]
        b1.errorbar(gs, [table[g][r]["leak"][0] for g in gs], yerr=[table[g][r]["leak"][1] for g in gs], fmt="-o", color=c,
                    lw=2, ms=4.5, mec="white", mew=0.8, capsize=2.5, label=f"r = {r:g}")
        b1.plot(gs, [table[g][r]["lazy"][0] for g in gs], "--", color=c, lw=1.2)
        if r > 0:
            b2.plot(gs, [table[g][r]["ratio"][0] for g in gs], "-o", color=c, lw=2, ms=4.5, mec="white", mew=0.8, label=f"r = {r:g}")
    for ax in (b1, b2):
        ax.set_xscale("log"); ax.set_xlabel("richness γ (log scale)"); style(ax)
    b1.set_ylim(-0.05, 1.1); b1.set_ylabel("leakage"); b1.set_title("Leakage (dashed: frozen-kernel prediction)", loc="left")
    b1.legend(fontsize=8.5, loc="lower left", ncol=2)
    b2.axhline(1, color=AXIS, ls="--", lw=1.2); b2.set_ylabel("measured ÷ kernel prediction"); b2.set_title("Ratio (1 = lazy theory exact)", loc="left")
    fig.suptitle(f"Part A: leakage across richness γ = {min(G):g} … {max(G):g}", x=0.01, ha="left", fontsize=11.5, color=INK, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94)); fig.savefig(os.path.join(FIG, "A_leakage_vs_gamma.png"), facecolor="white"); plt.close(fig)


CONDS = [("baseline", lambda x: x["wd"] == 0 and not x["ent"] and x["K"] == 4 and x["mix"] == 0 and not x["ff"]),
         ("wd 1e-3", lambda x: x["wd"] == 1e-3), ("wd 1e-2", lambda x: x["wd"] == 1e-2),
         ("8 domains", lambda x: x["K"] == 8), ("mix 20", lambda x: x["mix"] == 20),
         ("entangled", lambda x: x["ent"]), ("readout-only", lambda x: x["ff"])]


def fig_restore(base, rest, summary):
    rows = [x for x in base if x["s"] in (0, 1) and x["r"] in (2.0, 4.0) and x["g"] in (0.01, 0.3, 1.0, 3.0)] + rest
    if not rest:
        return
    G = [0.01, 0.3, 1.0, 3.0]; col = dict(zip(G, RAMP[1:]))
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=200, sharey=True)
    out = {}
    for ax, r in zip(axes, (2.0, 4.0)):
        for ci, (name, f) in enumerate(CONDS):
            for gi, g in enumerate(G):
                sel = [x for x in rows if x["r"] == r and x["g"] == g and f(x)]
                if not sel:
                    continue
                xm = ci + (gi - 1.5) * 0.17
                lm, ls = ms([x["leak"] for x in sel]); zm, _ = ms([x["lazy"] for x in sel])
                ax.errorbar(xm, lm, yerr=ls, fmt="o", color=col[g], ms=6, mec="white", mew=1, capsize=2,
                            label=f"γ = {g:g}" if (ci == 0 and r == 2.0) else None)
                ax.plot(xm, zm, marker="_", color=col[g], ms=10, mew=2)
                out.setdefault(str(r), {}).setdefault(name, {})[str(g)] = dict(leak=lm, sd=ls, lazy=zm, n=len(sel))
        ax.set_xticks(range(len(CONDS))); ax.set_xticklabels([c[0] for c in CONDS], rotation=25, ha="right")
        ax.set_title(f"r = {r:g}: measured (dots) and kernel prediction (dashes)", loc="left")
        ax.set_ylim(-0.05, 1.05); style(ax)
    axes[0].set_ylabel("leakage"); axes[0].legend(fontsize=9, loc="upper left", ncol=2)
    fig.suptitle("Part A: which ingredient brings back broad misalignment? (2 seeds)", x=0.01, ha="left",
                 fontsize=11.5, color=INK, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(os.path.join(FIG, "A_restore.png"), facecolor="white")
    plt.close(fig)
    summary["restore"] = out


def fig_width(base, wid, summary):
    rows = [x for x in base if x["r"] == 2.0 and x["s"] in (0, 1) and x["g"] in (0.3, 1.0, 3.0)] + wid
    if not wid:
        return
    G = [0.3, 1.0, 3.0]; col = dict(zip(G, RAMP[2:]))
    fig, ax = plt.subplots(figsize=(6, 4.2), dpi=200)
    out = {}
    for g in G:
        Ns = sorted({x["N"] for x in rows if x["g"] == g})
        L = [ms([x["leak"] for x in rows if x["g"] == g and x["N"] == n]) for n in Ns]
        ax.errorbar(Ns, [l[0] for l in L], yerr=[l[1] for l in L], fmt="-o", color=col[g], lw=2, ms=5, mec="white",
                    mew=1, capsize=3, label=f"γ = {g:g}")
        out[str(g)] = {str(n): l for n, l in zip(Ns, L)}
    ax.set_xscale("log", base=2); ax.set_xlabel("width N"); ax.set_ylabel("leakage (r = 2)")
    ax.set_title("Width check: approach to the mean-field limit", loc="left"); ax.legend(fontsize=9); style(ax)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "A_width.png"), facecolor="white"); plt.close(fig)
    summary["width"] = out


def fig_readout(base, rest, summary):
    ro = [x for x in rest if x["ff"]]
    if not ro:
        return
    G = [0.3, 1.0, 3.0]; col = dict(zip(G, RAMP[2:]))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 4.2), dpi=200, sharey=True)
    out = {}
    for ax, rows, title in ((a1, [x for x in base if x["s"] in (0, 1)], "Full fine-tuning: measured vs tangent kernel"),
                            (a2, ro, "Readout-only: measured vs readout kernel (dashes under the dots)")):
        for g in G:
            R = sorted({x["r"] for x in rows if x["g"] == g})
            if not R:
                continue
            L = [ms([x["leak"] for x in rows if x["g"] == g and x["r"] == r]) for r in R]
            Z = [ms([x["lazy"] for x in rows if x["g"] == g and x["r"] == r])[0] for r in R]
            ax.errorbar(R, [l[0] for l in L], yerr=[l[1] for l in L], fmt="-o", color=col[g], lw=2, ms=5, mec="white",
                        mew=1, capsize=3, label=f"γ = {g:g} measured")
            ax.plot(R, Z, ls="--", color=col[g], lw=1.5, label=f"γ = {g:g} kernel")
            out.setdefault(title[:4], {})[str(g)] = {str(r): dict(leak=l[0], lazy=z) for r, l, z in zip(R, L, Z)}
        ax.set_title(title, loc="left"); ax.set_xlabel("domain distance r"); ax.set_ylim(-0.05, 1.1); style(ax)
    a1.set_ylabel("leakage"); a2.legend(fontsize=8.5, loc="lower left", ncol=2)
    fig.suptitle("The kernel of the parameters being trained predicts the spread (2 seeds)", x=0.01, ha="left",
                 fontsize=11.5, color=INK, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(os.path.join(FIG, "A_readout.png"), facecolor="white"); plt.close(fig)
    summary["readout"] = out


def write_md(summary):
    lines = ["# Part A results (auto-generated by scripts/analyze_A.py)", ""]
    sw = summary.get("sweep", {})
    if sw:
        rs = sorted({float(r) for d in sw.values() for r in d})
        lines += ["## Leakage vs domain distance: mean ± sd (kernel prediction)", "",
                  "| γ | " + " | ".join(f"r = {r:g}" for r in rs) + " |", "|" + " --- |" * (len(rs) + 1)]
        for g in sorted(sw, key=float):
            cells = []
            for r in rs:
                v = sw[g].get(str(r)) or sw[g].get(str(float(r)))
                cells.append(f"{v['leak'][0]:.2f} ± {v['leak'][1]:.2f} ({v['lazy'][0]:.2f})" if v else "")
            lines.append(f"| {float(g):g} | " + " | ".join(cells) + " |")
        lines.append("")
    rst = summary.get("restore", {})
    for r, conds in rst.items():
        lines += [f"## Restore experiments at r = {float(r):g}: leakage (kernel prediction)", "",
                  "| condition | γ = 0.01 | γ = 0.3 | γ = 1 | γ = 3 |", "| --- | --- | --- | --- | --- |"]
        for name, d in conds.items():
            cells = [f"{d[g]['leak']:.2f} ({d[g]['lazy']:.2f})" if g in d else "" for g in ("0.01", "0.3", "1.0", "3.0")]
            lines.append(f"| {name} | " + " | ".join(cells) + " |")
        lines.append("")
    wd = summary.get("width", {})
    if wd:
        lines += ["## Width check (r = 2): leakage mean ± sd", ""]
        for g, d in wd.items():
            lines.append(f"- γ = {float(g):g}: " + ", ".join(f"N = {n}: {v[0]:.2f} ± {v[1]:.2f}" for n, v in d.items()))
        lines.append("")
    lines += ["## Figures", ""] + [f"![{t}](../figures/{f})" for t, f in (
        ("Leakage vs domain distance", "A_leakage_vs_r.png"), ("Leakage across richness", "A_leakage_vs_gamma.png"),
        ("Restore experiments", "A_restore.png"), ("Readout-only fine-tuning", "A_readout.png"), ("Width check", "A_width.png"))
        if os.path.exists(os.path.join(FIG, f))] + [""]
    open(os.path.join(ROOT, "docs", "results_A.md"), "w").write("\n".join(lines))


if __name__ == "__main__":
    S = {}
    base, rest, wid = load("A_sweep"), load("A_restore"), load("A_width")
    fig_sweep(base, S); fig_restore(base, rest, S); fig_width(base, wid, S); fig_readout(base, rest, S)
    big = load("A_entangled_big")
    if big:
        S["entangled_big"] = {f"g{g}_r{r}": dict(leak=ms([x["leak"] for x in big if x["g"] == g and x["r"] == r]),
                                                lazy=ms([x["lazy"] for x in big if x["g"] == g and x["r"] == r])[0])
                              for g in sorted({x["g"] for x in big}) for r in sorted({x["r"] for x in big})
                              if any(x["g"] == g and x["r"] == r for x in big)}
    S["counts"] = dict(sweep=len(base), restore=len(rest), width=len(wid), entangled_big=len(big))
    S["unstable_runs"] = [dict(g=x["g"], r=x["r"], s=x["s"]) for x in base + rest + wid if x["loss_max"] > 5]
    json.dump(S, open(os.path.join(ROOT, "results", "summary_A.json"), "w"), indent=1)
    write_md(S)
    print(S["counts"], "unstable:", len(S["unstable_runs"]))
