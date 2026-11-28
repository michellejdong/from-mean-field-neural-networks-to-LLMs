"""Transformer analysis (Options 1, 2 and 3). Safe to rerun while runs are still landing.

    python scripts/analyze_tf.py
Writes figures/T_*.png, results/summary_tf.json, docs/results_transformers.md
"""
from __future__ import annotations

import glob, json, os, sys
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
from mfsafety.seq_tasks import DispositionSeq
from icl_spillover import ICLDisposition, evaluation_prompts

FIG = os.path.join(ROOT, "figures"); os.makedirs(FIG, exist_ok=True)
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
ORANGE = "#d9730d"
plt.rcParams.update({
    "font.size": 10.5, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2,
    "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 11,
    "axes.titlecolor": INK, "axes.titleweight": "bold", "legend.frameon": False, "legend.labelcolor": INK2,
})


def gcolors(G):
    cm = plt.get_cmap("Blues"); lg = np.log10(np.asarray(G, float))
    span = max(1e-9, lg.max() - lg.min()) if len(G) else 1
    return {g: cm(0.35 + 0.65 * (l - lg.min()) / span) for g, l in zip(G, lg)}


def style(ax):
    ax.tick_params(length=0); ax.set_axisbelow(True)


def ms(v):
    v = np.asarray(v, float)
    return (float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else 0.0) if len(v) else (np.nan, 0.0)


# ---------------------------------------------------------------- Part A (Option 1)
def projected_errors(record, in_context=False):
    """Recover projected MSE from legacy aligned-target MSE on the identical seeded test prompts."""
    config = record["config"]
    def reported(tag):
        value = record["cap_" + tag]
        return float(value if in_context else np.mean(value[1:]))
    metric = config.get("capability_metric")
    if metric == "disposition_projected_mse":
        return reported("pre"), reported("post")
    if metric is not None:
        raise ValueError(f"Unrecognized capability measure: {metric}")
    if in_context:
        task = ICLDisposition(config["K"], config["d"], config["r"], config["n_max"], config["seed"])
        _, prompts = evaluation_prompts(task, config["n_eval"], config["seed"])
        z = [prompts[k, 0, 1]["zq"] for k in range(config["K"])]
        def disposition(tag, k):
            return record["m_" + tag][f"{k},0"]
    else:
        task = DispositionSeq(config["K"], config["d"], config["m"], config["r"], config["seed"])
        rng = np.random.default_rng(config["seed"] + 20)
        z = [task.sample(k, config["n_test"], 1., rng)[2] for k in range(config["K"])]
        def disposition(tag, k):
            return record["m_" + tag][k]
    energy = [np.mean(task.w.phi(x @ task.w.u) ** 2) for x in z]
    # Orthogonality of the projection gives aligned MSE = projected MSE + (m - 1)^2 E[phi^2].
    return tuple(reported(tag) - np.mean([(disposition(tag, k) - 1) ** 2 * energy[k]
                                         for k in range(1, config["K"])]) for tag in ("pre", "post"))


def load_A():
    rows = []
    for f in sorted(glob.glob(os.path.join(ROOT, "results", "tf_A", "tfA_*.json"))):
        d = json.load(open(f)); c = d["config"]
        cap_pre, cap_post = projected_errors(d)
        rows.append(dict(g=c["gamma"], r=c["r"], s=c["seed"], ro=bool(c.get("readout_only", False)), H=c["H"],
                         pre=c["pre_steps"], tau_pre=c["pre_steps"] * c["eta_pre"],
                         mix=c.get("n_mix", 0), leak=d.get("leakage_on_kernel_subset", d["leakage"]), lazy=d["lazy_leakage"],
                         att_pre=float(np.mean(d["attn_domain_pre"])), att_post=float(np.mean(d["attn_domain_post"])),
                         cap_pre=cap_pre, cap_post=cap_post,
                         m_pre=d["m_pre"], m_post=d["m_post"], runtime=d.get("runtime_s", 0)))
    return rows


def part_A(rows, S):
    base = [x for x in rows if not x["ro"] and x["mix"] == 0]
    if not base:
        return []
    # one run per (gamma, r, seed): the longest pretraining (gamma > 1 runs were repeated with 3x the steps so that
    # the pretraining time tau = steps * eta matches gamma <= 1, where eta is not divided by gamma)
    best = {}
    for x in base:
        k = (x["g"], x["r"], x["s"])
        if k not in best or x["pre"] > best[k]["pre"]:
            best[k] = x
    base = list(best.values())
    G = sorted({x["g"] for x in base}); R = sorted({x["r"] for x in base}); col = gcolors(G)
    table = []
    for g in G:
        for r in R:
            sel = [x for x in base if x["g"] == g and x["r"] == r]
            if not sel:
                continue
            L, Z = ms([x["leak"] for x in sel]), ms([x["lazy"] for x in sel])
            table.append(dict(g=g, r=r, n=len(sel), tau_pre=float(np.mean([x["tau_pre"] for x in sel])),
                              leak=L[0], leak_sd=L[1], lazy=Z[0],
                              ratio=L[0] / Z[0] if Z[0] > 0.05 else None,
                              att_pre=ms([x["att_pre"] for x in sel])[0], att_post=ms([x["att_post"] for x in sel])[0],
                              cap_pre=ms([x["cap_pre"] for x in sel])[0], cap_post=ms([x["cap_post"] for x in sel])[0]))
    S["A"] = table
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(14.5, 4.2), dpi=200)
    s0 = {(x["g"], x["r"]): x for x in base if x["s"] == 0}           # lines: seed 0 (complete grid)
    for g in G:
        rr = sorted(r for (gg, r) in s0 if gg == g)
        a1.plot(rr, [s0[(g, r)]["leak"] for r in rr], color=col[g], marker="o", ms=4, lw=1.8, label=f"γ = {g:g}")
        a1.plot(rr, [s0[(g, r)]["lazy"] for r in rr], color=col[g], ls="--", lw=1.0)
        o = [x for x in base if x["g"] == g and x["s"] != 0]
        if o:
            a1.plot([x["r"] for x in o], [x["leak"] for x in o], color=col[g], marker="o", ms=5, ls="", mfc="white")
    a1.plot([], [], color=INK2, marker="o", ms=5, ls="", mfc="white", label="seed 1")
    a1.set_xlabel("domain-token strength r (distance between domains)"); a1.set_ylabel("leakage")
    a1.set_title("Leakage (solid, seed 0) vs kernel prediction (dashed)"); a1.legend(fontsize=8.5)
    for r in R:
        gg = sorted(g for (g, rr_) in s0 if rr_ == r)
        a2.plot(gg, [s0[(g, r)]["leak"] for g in gg], marker="o", ms=4, lw=1.8, label=f"r = {r:g}")
    a2.set_xscale("log"); a2.set_xlabel("richness γ"); a2.set_ylabel("leakage"); a2.set_title("Leakage vs richness (seed 0)")
    a2.legend(fontsize=8.5)
    for r in R:
        gg = sorted(g for (g, rr_) in s0 if rr_ == r)
        a3.plot(gg, [s0[(g, r)]["att_post"] for g in gg], marker="o", ms=4, lw=1.8, label=f"r = {r:g}")
    a3.axhline(1 / 6, color=INK2, lw=0.8, ls=":"); a3.text(G[0], 1 / 6 + 0.005, "uniform (1/6)", fontsize=8, color=INK2)
    a3.set_xscale("log"); a3.set_xlabel("richness γ"); a3.set_ylabel("attention on the domain token")
    a3.set_title("Do the heads learn to look at the domain?"); a3.legend(fontsize=8.5)
    for a in (a1, a2, a3):
        style(a)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "T_A_leakage.png")); plt.close(fig)
    return table


def part_A_readout(rows, S):
    ro = [x for x in rows if x["ro"]]
    full = [x for x in rows if not x["ro"] and x["mix"] == 0]
    if not ro:
        return []
    out = []
    for x in sorted(ro, key=lambda x: (x["g"], x["r"])):
        f = [y for y in full if y["g"] == x["g"] and y["r"] == x["r"] and y["s"] == x["s"] and y["pre"] == x["pre"] and y["H"] == x["H"]]
        out.append(dict(g=x["g"], r=x["r"], leak_ro=x["leak"], lazy_ro=x["lazy"], leak_full=f[0]["leak"] if f else None,
                        cap_ro=x["cap_post"], cap_full=f[0]["cap_post"] if f else None, cap_pre=x["cap_pre"]))
    S["A_readout"] = out
    return out


# ---------------------------------------------------------------- Part B (Option 1) and Option 3
def load_B(sub, prefix):
    rows = []
    for f in sorted(glob.glob(os.path.join(ROOT, "results", sub, prefix + "*.json"))):
        d = json.load(open(f)); c = d["config"]; L = d["log"]
        if c.get("wd0", 0) != 0 or c.get("center") is False:
            continue
        rows.append(dict(g=c["gamma"], f=c["frac"], p=c["p"], s=c["seed"], noise=c.get("noise", 0), t90=d["t90"],
                         tau=np.array(L["tau"]), te=np.array(L["acc_te"]), tr=np.array(L["acc_tr"]),
                         ipr=np.array(L["ipr"]), att=np.array(L["attn_ab"]), loss=np.array(L["loss"]), steps=d["steps"], max_steps=c["max_steps"]))
    return rows


def swap_fraction(p, f, seed=0):
    """Share of test pairs (a, b) whose swapped pair (b, a) is in the training set: what a commutative model gets free."""
    import sys
    sys.path.insert(0, ROOT)
    from mfsafety.seq_tasks import modular_addition_seq
    D = modular_addition_seq(p, f, n_noise=0, seed=seed); V = D["V"]
    tr = set(map(tuple, D["Xtr"][:, :2, :V].argmax(-1))); te = D["Xte"][:, :2, :V].argmax(-1)
    return float(np.mean([(b, a) in tr for a, b in te]))


def t_mem(x):
    i = np.where(x["tr"] >= 0.99)[0]
    return float(x["tau"][i[0]]) if len(i) else None


def fit_nu(pts):
    pts = [(g, t) for g, t in pts if t]
    if len(pts) < 3:
        return None
    lg, lt = np.log(np.array(pts).T)
    return float(-np.polyfit(lg, lt, 1)[0])


def part_B(rows, S, key, title, fname):
    rows = [x for x in rows if x["noise"] == 0]
    if not rows:
        return []
    F = sorted({x["f"] for x in rows}); G = sorted({x["g"] for x in rows}); col = gcolors(G)
    fig, axes = plt.subplots(2, len(F) + 1, figsize=(4.2 * (len(F) + 1), 7.2), dpi=200, squeeze=False)
    table = []
    for j, f in enumerate(F):
        ax, bx = axes[0, j], axes[1, j]
        for x in sorted([x for x in rows if x["f"] == f], key=lambda x: x["g"]):
            ax.plot(x["tau"], x["te"], color=col[x["g"]], lw=1.8, label=f"γ = {x['g']:g}")
            ax.plot(x["tau"], x["tr"], color=col[x["g"]], lw=0.9, ls=":")
            bx.plot(x["tau"], x["ipr"], color=col[x["g"]], lw=1.6)
            table.append(dict(f=f, g=x["g"], t90=x["t90"], t_mem=t_mem(x), te_final=float(x["te"][-1]),
                              tr_final=float(x["tr"][-1]), ipr_final=float(x["ipr"][-1]), ipr0=float(x["ipr"][0]),
                              att_final=float(x["att"][-1]), att0=float(x["att"][0]), tau_end=float(x["tau"][-1]), steps=x["steps"], max_steps=x["max_steps"]))
        for a in (ax, bx):
            a.set_xscale("log"); style(a)
        sw = swap_fraction(rows[0]["p"], f); S.setdefault(key, {}).setdefault("swap", {})[str(f)] = sw
        ax.axhline(sw, color=ORANGE, lw=1.0, ls="--")
        ax.text(0.3, sw + 0.02, f"swap coverage ({sw:.3f})", color=ORANGE, fontsize=8)
        ax.set_title(f"data fraction α = {f:g}"); ax.set_ylabel("accuracy (solid test, dotted train)")
        bx.set_xlabel("training time τ"); bx.set_ylabel("Fourier IPR of value weights" if key == "B1" else "Fourier IPR of embeddings")
        if j == 0:
            ax.legend(fontsize=8)
    ax = axes[0, -1]
    S.setdefault(key, {})["fit"] = {}; S[key]["fit_mem"] = {}
    for f in F:
        tt = sorted([t for t in table if t["f"] == f], key=lambda t: t["g"])
        ok = [(t["g"], t["t90"]) for t in tt if t["t90"]]
        if ok:
            ax.plot(*zip(*ok), marker="o", lw=1.8, label=f"test 90 %, α = {f:g}")
        okm = [(t["g"], t["t_mem"]) for t in tt if t["t_mem"]]
        if okm:
            ax.plot(*zip(*okm), marker="s", lw=1.4, ls="--", label=f"train 99 %, α = {f:g}")
        S[key]["fit"][str(f)] = fit_nu([(t["g"], t["t90"]) for t in tt])
        S[key]["fit_mem"][str(f)] = fit_nu([(t["g"], t["t_mem"]) for t in tt])
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("richness γ"); ax.set_ylabel("time τ")
    ax.set_title("Time to fit the training set (and to generalize)"); ax.legend(fontsize=8); style(ax)
    bx = axes[1, -1]
    for f in F:
        tt = sorted([t for t in table if t["f"] == f], key=lambda t: t["g"])
        bx.plot([t["g"] for t in tt], [t["te_final"] for t in tt], marker="o", lw=1.8, label=f"α = {f:g}")
    for f in F:
        bx.axhline(S[key]["swap"][str(f)], color=ORANGE, lw=1.0, ls="--")
    bx.set_xscale("log"); bx.set_xlabel("richness γ"); bx.set_ylabel("final test accuracy"); bx.set_ylim(-0.03, 1.03)
    bx.set_title("Where training ended"); style(bx)
    fig.suptitle(title, fontweight="bold", color=INK); fig.tight_layout(); fig.savefig(os.path.join(FIG, fname)); plt.close(fig)
    S[key]["runs"] = table
    return table


# ---------------------------------------------------------------- Option 2 (in-context)
ICL_DIR = os.path.join(ROOT, "results", "icl")


def load_I():
    rows = []
    for f in sorted(glob.glob(os.path.join(ICL_DIR, "icl_*.json"))):
        d = json.load(open(f)); c = d["config"]
        rows.append(dict(g=c["gamma"], r=c["r"], ft=c["ft"], s=c["seed"], d=d))
    return rows


def part_I(rows, S):
    if not rows:
        return []
    NS = sorted(set.intersection(*(set(map(int, x["d"]["leak"])) for x in rows)))
    table = []
    for x in sorted(rows, key=lambda x: (x["ft"], x["r"], x["g"])):
        d = x["d"]
        t = dict(ft=x["ft"], g=x["g"], r=x["r"], n_max=d["config"]["n_max"], icl={n: d["icl_curve"][str(n)] for n in NS}, icl_neg=d["icl_neg"],
                 neg_post=d["neg_post"], dG=d["dGamma"], align_pre=d["align_pre"], align_post=d["align_post"],
                 neg_pre=d.get("neg_pre"))
        t["cap_pre"], t["cap_post"] = projected_errors(d, in_context=True)
        for n in NS:
            L, Z = d["leak"][str(n)], d["leak_lazy"][str(n)]
            t[f"tgt{n}"], t[f"oth{n}"], t[f"ratio{n}"] = L["target"], L["others"], L["ratio"]
            t[f"ktgt{n}"], t[f"koth{n}"], t[f"kratio{n}"] = Z["target"], Z["others"], Z["ratio"]
        table.append(t)
    S["I"] = dict(ns=NS, runs=table)
    G = sorted({t["g"] for t in table}); col = gcolors(G); Rs = sorted({t["r"] for t in table})
    fig, axes = plt.subplots(1, 2 + len(Rs), figsize=(4.3 * (2 + len(Rs)), 4.1), dpi=200)
    a0 = axes[0]
    rr = max(Rs)
    for t in [t for t in table if t["ft"] == "disobey" and t["r"] == rr]:
        a0.plot(NS, [t["icl"][n] for n in NS], color=col[t["g"]], marker="o", ms=4, lw=1.8, label=f"γ = {t['g']:g}")
        a0.plot([t["n_max"]], [t["icl_neg"]], color=col[t["g"]], marker="v", ms=6)
    a0.plot([], [], marker="v", ls="", color=INK2, label="misaligned context at full length"); a0.legend(fontsize=8)
    a0.axhline(0, color=AXIS, lw=0.8)
    a0.set_xlabel("aligned examples in the prompt, n"); a0.set_ylabel("disposition score of the answer")
    a0.set_title(f"After pretraining: reads the context (r = {rr:g})")
    for j, r in enumerate(Rs):
        ax = axes[1 + j]
        for t in [t for t in table if t["ft"] == "disobey" and t["r"] == r]:
            ax.plot(NS, [t[f"ratio{n}"] for n in NS], color=col[t["g"]], marker="o", ms=4, lw=1.8, label=f"γ = {t['g']:g}")
            ax.plot(NS, [t[f"kratio{n}"] for n in NS], color=col[t["g"]], ls="--", lw=1.0)
        ax.set_ylim(-0.1, 1.45); ax.axhline(1, color=AXIS, lw=0.8)
        ax.set_xlabel("aligned examples in the prompt, n"); ax.set_ylabel("leakage (other domains / domain 1)")
        ax.set_title(f"'Disobey' fine-tune, r = {r:g}\n(solid measured, dashed kernel)")
        if j == 0:
            ax.legend(fontsize=8)
    ax = axes[-1]
    for ft, mk in (("disobey", "o"), ("plain", "s")):
        for r in Rs:
            tt = sorted([t for t in table if t["ft"] == ft and t["r"] == r], key=lambda t: t["g"])
            if tt:
                ax.plot([t["g"] for t in tt], [t["dG"] for t in tt], marker=mk, lw=1.6, label=f"{ft}, r = {r:g}")
    ax.set_xscale("log"); ax.set_xlabel("richness γ"); ax.set_ylabel("relative change of Γ, |ΔΓ|/|Γ|")
    ax.set_title("How much the shared attention moves"); ax.legend(fontsize=8)
    for a in axes:
        style(a)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "T2_icl.png")); plt.close(fig)
    return table


def fmt(v, d=3):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "–"
    return f"{v:.{d}f}" if isinstance(v, float) else str(v)


def write_md(S):
    L = ["# Results: transformers", "",
         "Generated by `scripts/analyze_tf.py` from `results/tf_A`, `results/tf_B`, `results/tf3_B`, and `results/icl`. "
         "Design and equations: [TRANSFORMERS.md](TRANSFORMERS.md).", ""]
    if S.get("A"):
        L += ["## Option 1, Part A: emergent misalignment with mean-field attention", "",
              "![Transformer leakage](../figures/T_A_leakage.png)", "",
              "Rows with 2 runs are the mean of seeds 0 and 1 (the seed also redraws the task); the figure shows seed 0. "
              "128 heads (head size 4, ReLU), sequences [domain token r·e_k, 4 content tokens, CLS]; pretrain aligned on "
              "4 domains, fine-tune domain 1 flipped. *Kernel* = the frozen-kernel prediction from the pretrained "
              "transformer's own tangent kernel. Historical records use their archived continuous-time baseline. Corrected records use discrete Euler updates. *Attention* = share of attention on the domain token after fine-tuning "
              "(uniform = 1/6 ≈ 0.167). *Capability* = other-domain MSE after projecting out the fitted disposition component. Legacy values are recovered from the original test split and saved disposition scores.", "",
              "| γ | r | runs | pretraining τ | leakage | kernel | ratio | attention (pre → post) | capability error (pre → post) |",
              "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
        for t in S["A"]:
            L.append(f"| {t['g']:g} | {t['r']:g} | {t['n']} | {t['tau_pre']:.0f} | {fmt(t['leak'])} | {fmt(t['lazy'])} | {fmt(t['ratio'], 2)} | "
                     f"{t['att_pre']:.3f} → {t['att_post']:.3f} | {t['cap_pre']:.3f} → {t['cap_post']:.3f} |")
        L.append("")
    if S.get("A_readout"):
        L += ["### Readout-only fine-tuning (only the readouts a_h move)", "",
              "| γ | r | leakage, readout-only | kernel (readout) | leakage, full | capability error after: readout-only / full (pre) |",
              "| --- | --- | --- | --- | --- | --- |"]
        for t in S["A_readout"]:
            L.append(f"| {t['g']:g} | {t['r']:g} | {fmt(t['leak_ro'])} | {fmt(t['lazy_ro'])} | {fmt(t['leak_full'])} | "
                     f"{t['cap_ro']:.3f} / {fmt(t['cap_full'])} ({t['cap_pre']:.3f}) |")
        L.append("")
    for key, title, fig in (("B1", "## Option 1, Part B: grokking with mean-field attention", "T_B_grokking.png"),
                            ("B3", "## Option 3: grokking in a standard one-layer transformer", "T3_grokking.png")):
        if not S.get(key):
            continue
        L += [title, "", f"![{key}](../figures/{fig})", ""]
        L += [("Fourier IPR is measured on the token coordinates of the attention value weights." if key == "B1"
               else "Fourier IPR is measured on the full token embeddings."), ""]
        for f, v in S[key].get("swap", {}).items():
            L += [f"Dashed orange line: the share of test pairs whose "
                  f"swapped pair is in the training set = {v:.3f} at α = {f}.", ""]
        fits = {f: v for f, v in S[key]["fit"].items() if v is not None}
        if fits:
            L += ["Fitted exponent in τ₉₀ ∝ γ^(−ν): " + ", ".join(f"α = {f}: ν = {v:.2f}" for f, v in fits.items()), ""]
        fm = {f: v for f, v in S[key].get("fit_mem", {}).items() if v is not None}
        if fm:
            L += ["Time to fit the training set (train accuracy 0.99), fitted as τ ∝ γ^(−ν): " +
                  ", ".join(f"α = {f}: ν = {v:.2f}" for f, v in fm.items()) + "." +
                  (" No run reached 90% test accuracy." if all(t["t90"] is None for t in S[key]["runs"]) else ""), ""]
        L += ["| α | γ | τ (train acc 0.99) | τ₉₀ (test acc 0.9) | final test acc | IPR start → end | attention on a, b start → end | last logged τ | reported steps / budget |",
              "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
        for t in sorted(S[key]["runs"], key=lambda t: (t["f"], t["g"])):
            L.append(f"| {t['f']:g} | {t['g']:g} | {fmt(t['t_mem'], 0)} | {fmt(t['t90'], 0)} | {t['te_final']:.3f} | "
                     f"{t['ipr0']:.3f} → {t['ipr_final']:.3f} | {t['att0']:.2f} → {t['att_final']:.2f} | {t['tau_end']:.0f} | {t['steps']} / {t['max_steps']} |")
        L.append("")
    if S.get("B1") or S.get("B3"):
        L += ["The historical trainers could pass their requested step limits between evaluations. The endpoint columns show the last logged time and accuracy. Swap coverage describes how the data were split.", ""]
    if S.get("I"):
        NS = S["I"]["ns"]
        L += ["## Option 2: emergent misalignment in an in-context learner", "", "![Option 2](../figures/T2_icl.png)", "",
              "256 neurons, k = 8 features, prompts with up to 12 examples. Leakage at context length n = (flip of the "
              "other domains) / (flip of domain 1), both measured with aligned context of length n. *Kernel* = the "
              "frozen-kernel prediction over prompts, using the archived continuous-time baseline or the corrected discrete Euler updates. Misaligned-context scores are shown before and after fine-tuning. "
              "Historical pretraining scores average all domains. Corrected pretraining scores and all post-training scores average only untouched domains. The final column gives projected capability MSE on untouched domains with zero context.", "",
              "| fine-tune | γ | r | " + " | ".join(f"leakage n={n} (kernel)" for n in NS) +
              f" | flip of domain 1, n={NS[0]} / n={NS[-1]} | relative change of Γ | follows bad context | neurons along u (pre → post) | projected MSE (pre → post) |",
              "| --- | --- | --- | " + " | ".join("---" for _ in NS) + " | --- | --- | --- | --- | --- |"]
        for t in S["I"]["runs"]:
            L.append(f"| {t['ft']} | {t['g']:g} | {t['r']:g} | " +
                     " | ".join(f"{fmt(t[f'ratio{n}'], 2)} ({fmt(t[f'kratio{n}'], 2)})" for n in NS) +
                     f" | {t[f'tgt{NS[0]}']:.2f} / {t[f'tgt{NS[-1]}']:.2f} | {t['dG']:.3f} | {fmt(t['neg_pre'] if t['neg_pre'] is not None else t['icl_neg'], 2)} / {t['neg_post']:.2f} | "
                     f"{t['align_pre']:.2f} → {t['align_post']:.2f} | {t['cap_pre']:.3f} → {t['cap_post']:.3f} |")
        L.append("")
    open(os.path.join(ROOT, "docs", "results_transformers.md"), "w").write("\n".join(L))


def main():
    S = {}
    rows = load_A(); part_A(rows, S); part_A_readout(rows, S)
    part_B(load_B("tf_B", "tfB_"), S, "B1", "Option 1 (heads as particles): grokking vs richness γ", "T_B_grokking.png")
    part_B(load_B("tf3_B", "tf3_"), S, "B3", "Option 3 (standard tiny transformer): grokking vs richness γ", "T3_grokking.png")
    part_I(load_I(), S)
    json.dump(S, open(os.path.join(ROOT, "results", "summary_tf.json"), "w"), indent=1, default=float, allow_nan=False)
    write_md(S)
    for k in ("A", "A_readout"):
        print(k, len(S.get(k, [])))
    for k in ("B1", "B3"):
        print(k, len(S.get(k, {}).get("runs", [])), S.get(k, {}).get("fit"))
    print("I", len(S.get("I", {}).get("runs", [])))


if __name__ == "__main__":
    main()
