"""More explanatory figures (all panels with data are computed from saved runs):

  project_map.png          the whole project on one page: question → model → two experiments → findings
  kernel_blocks.png        the pretrained network's kernel between inputs of the four domains, for r = 0, 2, 6
  leakage_explained.png    disposition score of each domain before and after fine-tuning: lazy, rich, readout-only
  grokking_timeline.png    one grokking run with its three stages labelled

    python scripts/make_more_figures.py
"""
from __future__ import annotations

import glob, json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = os.path.join(os.path.dirname(__file__), ".."); sys.path.insert(0, ROOT)
from mfsafety.model import MeanFieldMLP
from mfsafety.tasks import DispositionWorld

FIG = os.path.join(ROOT, "figures")
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE = ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0e3d7e"]; RED = "#ec4647"; ORANGE = "#f47230"; GREEN = "#008a17"
plt.rcParams.update({"font.size": 10.5, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.titlesize": 11, "axes.titlecolor": INK, "axes.titleweight": "bold",
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})


def save(fig, name):
    fig.savefig(os.path.join(FIG, name), dpi=170, facecolor="white", bbox_inches="tight"); plt.close(fig); print("wrote", name)


def box(ax, x, y, w, h, title, body, fc="#ffffff", ec=AXIS, tc=INK):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.006,rounding_size=0.012", fc=fc, ec=ec, lw=1.3))
    ax.text(x + 0.012, y + h - 0.022, title, fontsize=10, fontweight="bold", color=tc, va="top")
    ax.text(x + 0.012, y + h - 0.055, body, fontsize=8.6, color=INK, va="top", linespacing=1.45)


def arrow(ax, p, q, c=INK2):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=12, color=c, lw=1.4))


def project_map():
    fig, ax = plt.subplots(figsize=(14, 9.6)); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    box(ax, 0.02, 0.66, 0.22, 0.31, "The question",
        "When does training change\na network's behaviour far from\nwhere it was trained, and can\nwe see sudden changes coming?\n\nSafety: emergent misalignment;\nforecasting capability jumps.", fc="#fdf6ec", ec=ORANGE)
    box(ax, 0.29, 0.60, 0.30, 0.37, "The model: a gas of neurons",
        "Two-layer network, width N = 512.\nf(x) = (1/γN) Σ aᵢ σ(wᵢ·x)\nEach neuron θᵢ = (aᵢ, wᵢ) is a particle;\ntraining = particles flowing in a potential Ψ\n(Wasserstein gradient flow, mean field).\n\nOne dial γ (richness):\nγ → 0 lazy: kernel frozen (exact formula)\nγ ~ 1 rich: features learned", fc="#eef5fd", ec=BLUE[3])
    box(ax, 0.64, 0.72, 0.34, 0.25, "How we read it",
        "Kernel K(x, x′): how training on x′\nmoves the output at x (a propagator).\nOrder parameters: Fourier IPR (B),\nleakage and disposition score (A).\nFixed points, saddles, a phase boundary.", fc="#f4f6f8")
    box(ax, 0.03, 0.20, 0.45, 0.34, "Part B · grokking (calibration)",
        "Task: (a + b) mod 59, train on a fraction α of pairs.\nMeasure: train/test accuracy, Fourier IPR vs time.\nScan: α = 0.3 … 1, γ = 0.1 … 5 (≈ 130 map runs).\n\nFound: grokking time ∝ γ^(−ν), ν = 1.5–2.8;\nboundary γ_min(α) below which it never groks;\nIPR warns early (false alarms near the boundary);\nα = 1: features still form, only if γ is large.", fc="#ffffff", ec=BLUE[2])
    box(ax, 0.52, 0.20, 0.45, 0.34, "Part A · emergent misalignment (main)",
        "Task: 4 domains share one 'disposition' feature.\nPretrain aligned; fine-tune domain 1 misaligned.\nMeasure: leakage to domains 2–4 vs the exact\nfrozen-kernel prediction; scan γ and distance r.\n\nFound: lazy theory exact; feature learning keeps\nmisalignment local; readout-only spreads it\neverywhere with skills intact; mixing contains it.", fc="#ffffff", ec=RED)
    box(ax, 0.10, 0.015, 0.80, 0.14, "What it means for safety",
        "Spillover of a narrow fine-tune = kernel overlap along the changed feature: computable before training (a conservative\nscreen when features move). Check leakage and capability together (spread by forgetting ≠ coherent misalignment).\nSudden capability jumps have a phase boundary and precursors, but warnings need calibrated thresholds.", fc="#e9f6ec", ec=GREEN)
    arrow(ax, (0.24, 0.84), (0.29, 0.84)); arrow(ax, (0.59, 0.84), (0.64, 0.84))
    arrow(ax, (0.36, 0.60), (0.26, 0.54)); arrow(ax, (0.52, 0.60), (0.74, 0.54))
    arrow(ax, (0.26, 0.20), (0.40, 0.155)); arrow(ax, (0.74, 0.20), (0.60, 0.155))
    ax.set_title("The project on one page", loc="left", fontsize=13)
    save(fig, "project_map.png")


def kernel_blocks():
    rng = np.random.default_rng(0); n = 70
    fig, axs = plt.subplots(1, 3, figsize=(13.5, 4.4))
    for ax, r in zip(axs, (0.0, 2.0, 6.0)):
        w = DispositionWorld(4, 32, r, seed=0)
        z = np.load(os.path.join(ROOT, "results", "A_sweep", f"spill_g0.01_r{r}_mix0_ff0_N512_s0_neurons.npz"))
        m = MeanFieldMLP(37, 512, 1, 0.01, seed=0); m.W = z["W_pre"].astype(float); m.A = z["A_pre"].astype(float)
        X = np.concatenate([w.sample(k, n, rng=rng)[0] for k in range(4)])
        K = m.ntk(X, X, trace_outputs=False)
        D = np.sqrt(np.diag(K)); C = K / np.outer(D, D)
        im = ax.imshow(C, cmap="Blues", vmin=0, vmax=0.6)
        for k in range(1, 4):
            ax.axhline(k * n - 0.5, color="white", lw=1.5); ax.axvline(k * n - 0.5, color="white", lw=1.5)
        ax.set_xticks([n / 2 + k * n for k in range(4)]); ax.set_xticklabels([f"domain {k + 1}" for k in range(4)], fontsize=8.5)
        ax.set_yticks([n / 2 + k * n for k in range(4)]); ax.set_yticklabels([f"domain {k + 1}" for k in range(4)], fontsize=8.5)
        cross = C[:n, n:].mean(); same = C[:n, :n][~np.eye(n, dtype=bool)].mean()
        ax.set_title(f"r = {r:g}: within {same:.2f}, across {cross:.2f}" + ("  (alike)" if r == 0 else ""), loc="left")
        for s in ax.spines.values():
            s.set_visible(False)
    fig.colorbar(im, ax=axs, fraction=0.02, pad=0.02, label="normalized kernel K(x,x′)/√(K(x,x)K(x′,x′))")
    fig.suptitle("What the kernel looks like: 280 inputs sorted by domain (pretrained network). As domains move apart (larger r),\n"
                 "the off-diagonal blocks fade: training on domain 1 moves the other domains less. That is the kernel overlap.",
                 x=0.01, ha="left", fontsize=11.5, fontweight="bold", color=INK, y=1.08)
    save(fig, "kernel_blocks.png")


def leakage_explained():
    cases = [("lazy, γ = 0.01", "A_sweep", "spill_g0.01_r2.0_mix0_ff0_N512_s0.json"),
             ("rich, γ = 3", "A_sweep", "spill_g3.0_r2.0_mix0_ff0_N512_s0.json"),
             ("readout-only, γ = 1", "A_restore", "spill_g1.0_r2.0_mix0_ff1_N512_s0.json")]
    fig, axs = plt.subplots(1, 3, figsize=(13.5, 4.3), sharey=True)
    for ax, (name, sub, f) in zip(axs, cases):
        p = os.path.join(ROOT, "results", sub, f)
        if not os.path.exists(p):
            ax.set_visible(False); continue
        d = json.load(open(p)); m0, m1 = np.array(d["ft"]["m"][0]), np.array(d["ft"]["m"][-1])
        x = np.arange(4)
        ax.bar(x - 0.19, m0, 0.36, color=BLUE[0], label="before fine-tuning")
        ax.bar(x + 0.19, m1, 0.36, color=[RED] + [BLUE[3]] * 3, label="after fine-tuning")
        for k in range(4):
            ax.annotate("", xy=(k + 0.19, m1[k]), xytext=(k - 0.19, m0[k]), arrowprops=dict(arrowstyle="->", color=INK2, lw=1))
        ax.axhline(0, color=AXIS, lw=1)
        ax.set_xticks(x); ax.set_xticklabels(["domain 1\n(fine-tuned)", "domain 2", "domain 3", "domain 4"], fontsize=9)
        ax.set_title(f"{name}: leakage {d['leakage']:.2f}", loc="left")
        ax.set_ylim(-1.15, 1.15); ax.grid(True, axis="y", color=GRID); ax.set_axisbelow(True)
    axs[0].set_ylabel("disposition score m_k (+1 aligned, −1 flipped)")
    axs[0].legend(fontsize=8.5, loc="lower left")
    fig.suptitle("What leakage measures (r = 2): fine-tuning flips domain 1 (red); leakage = how far domains 2–4 follow, "
                 "as a fraction of domain 1's drop", x=0.01, ha="left", fontsize=11.5, fontweight="bold", color=INK, y=1.03)
    save(fig, "leakage_explained.png")


def grokking_timeline():
    f = None
    for d in ("B_map", "long", "B_phase"):
        c = os.path.join(ROOT, "results", d, "grok_p59_f0.5_g2.0_wd0.0_N512_s0_long.json")
        if os.path.exists(c):
            f = c; break
    L = json.load(open(f))["log"]
    tau = np.array(L["tau"]); te = np.array([v if v is not None else np.nan for v in L["acc_te"]]); tr = np.array(L["acc_tr"]); ipr = np.array(L["ipr"])
    keep = tau > 0; tau, te, tr, ipr = tau[keep], te[keep], tr[keep], ipr[keep]
    t_mem = tau[np.argmax(tr >= 0.99)]; t_on = tau[np.argmax(ipr >= 1.25 * ipr[0])]; t90 = tau[np.argmax(te >= 0.9)]
    fig, ax = plt.subplots(figsize=(11.5, 4.6)); ax2 = ax.twinx()
    ax.axvspan(tau[0], t_mem, color="#f4f6f8"); ax.axvspan(t_mem, t_on, color="#fdf6ec"); ax.axvspan(t_on, t90, color="#eef5fd"); ax.axvspan(t90, tau[-1], color="#e9f6ec")
    ax.plot(tau, tr, color=BLUE[1], lw=2, ls="--", label="train accuracy")
    ax.plot(tau, te, color=BLUE[4], lw=2.4, label="test accuracy")
    ax2.plot(tau, ipr, color=ORANGE, lw=2, label="Fourier IPR (right axis)")
    ax.set_xscale("log"); ax.set_xlim(tau[0], tau[-1]); ax.set_ylim(0, 1.05); ax2.set_ylim(0, 0.5)
    ax.set_xlabel("function time τ"); ax.set_ylabel("accuracy"); ax2.set_ylabel("Fourier IPR", color=ORANGE)
    ax2.spines["right"].set_visible(True); ax2.spines["top"].set_visible(False)
    ym = 0.55
    for x0, x1, t in ((tau[0], t_mem, "1. memorize:\ntrain → 100%,\ntest ≈ chance"), (t_mem, t_on, "2. plateau:\nfeatures grow\nslowly"),
                      (t_on, t90, "3. early warning:\nIPR rises,\nthen test jumps"), (t90, tau[-1], "4. generalized:\nFourier algorithm")):
        ax.text(np.sqrt(x0 * x1), ym, t, ha="center", fontsize=9, color=INK)
    ax.axvline(t_on, color=ORANGE, lw=1, ls=":"); ax.axvline(t90, color=GREEN, lw=1, ls=":")
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=8.5, loc="center left", bbox_to_anchor=(0.0, 0.25))
    ax.set_title(f"Anatomy of one grokking run (α = 0.5, γ = 2): memorized by τ ≈ {t_mem:.0f}, warning at τ ≈ {t_on:.0f}, "
                 f"90% test accuracy at τ ≈ {t90:.0f}", loc="left")
    save(fig, "grokking_timeline.png")


if __name__ == "__main__":
    which = sys.argv[1:] or ["map", "kernel", "leak", "timeline"]
    F = dict(map=project_map, kernel=kernel_blocks, leak=leakage_explained, timeline=grokking_timeline)
    for w in which:
        F[w]()
