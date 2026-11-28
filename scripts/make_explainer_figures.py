"""Explanatory figures for the docs: what gamma does, the Fourier IPR, phase portrait, schematic flow,
and the layer-to-layer kernel map (the RG-like flow of deeper networks).

    python scripts/make_explainer_figures.py
"""
from __future__ import annotations

import glob, json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Circle

ROOT = os.path.join(os.path.dirname(__file__), ".."); sys.path.insert(0, ROOT)
from mfsafety.model import MeanFieldMLP
from mfsafety.metrics import fourier_ipr

FIG = os.path.join(ROOT, "figures")
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE = ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0e3d7e"]; RED = "#ec4647"; ORANGE = "#f47230"; GREEN = "#008a17"
plt.rcParams.update({"font.size": 10.5, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.titlesize": 11, "axes.titlecolor": INK, "axes.titleweight": "bold",
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})


def save(fig, name):
    fig.savefig(os.path.join(FIG, name), facecolor="white", bbox_inches="tight"); plt.close(fig)


# 1. What gamma does: a real 2-D simulation (lazy vs rich)
def gamma_explainer():
    rng = np.random.default_rng(0)
    u = np.array([1.0, 0.0])
    X = rng.normal(size=(400, 2)); y = np.tanh(2 * X @ u)[:, None]
    Xb = np.c_[X, np.ones(len(X))]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), dpi=200)
    for ax, g in zip(axes, (0.05, 0.5, 3.0)):
        m = MeanFieldMLP(3, 400, 1, g, act="relu", w_scale=1.0, seed=1)
        W0 = m.W.copy()
        eta = 0.5 / max(g, 1.0); tau = 0.0
        while tau < 60:
            m.step(Xb, y, eta); tau += eta
        loss = float(0.5 * np.mean((m.forward(Xb) - y) ** 2))
        ax.scatter(W0[:, 0], W0[:, 1], s=6, color=AXIS, label="neurons at start", zorder=1)
        ax.scatter(m.W[:, 0], m.W[:, 1], s=8, color=BLUE[3], alpha=0.8, label="after training", zorder=2)
        move = np.mean(np.linalg.norm(m.W - W0, axis=1))
        ax.annotate("", xy=(2.6, 0), xytext=(0, 0), arrowprops=dict(arrowstyle="->", color=RED, lw=2))
        ax.text(2.6, 0.25, "u (target direction)", color=RED, ha="right", fontsize=9)
        ax.set_xlim(-3.2, 3.2); ax.set_ylim(-3.2, 3.2); ax.set_aspect("equal")
        ax.set_title(f"γ = {g:g}: mean move {move:.2f}, loss {loss:.3f}", loc="left")
        ax.set_xlabel("first input weight w₁"); ax.grid(True, color=GRID); ax.set_axisbelow(True)
    axes[0].set_ylabel("second input weight w₂"); axes[0].legend(loc="lower left", fontsize=8.5)
    fig.suptitle("What γ does: every dot is one hidden neuron's input weights (target y = tanh(2u·x), same τ = 60)",
                 x=0.01, ha="left", fontsize=11.5, fontweight="bold", color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.93)); save(fig, "explain_gamma.png")


# 2. Fourier IPR: real neurons from a grokked run vs initialization
def ipr_explainer():
    f = os.path.join(ROOT, "results", "long", "grok_p59_f0.5_g3.0_wd0.0_N512_s0_long_weights.npz")
    if not os.path.exists(f):
        return
    W = np.load(f)["W"].astype(float); p = 59
    m0 = MeanFieldMLP(2 * p, 512, p, 3.0, act="quad", seed=0)
    def ipr_one(w):
        P = np.abs(np.fft.fft(w)) ** 2; P = P[1:]; return float((P ** 2).sum() / P.sum() ** 2), P
    scores = np.array([ipr_one(w[:p])[0] for w in W]); order = np.argsort(scores)
    picks = [("random (initialization)", m0.W[0, :p]), ("partly tuned (trained)", W[order[len(order) // 2], :p]),
             ("pure cosine (trained)", W[order[-1], :p])]
    fig, axes = plt.subplots(2, 3, figsize=(12, 5.2), dpi=200)
    for j, (name, w) in enumerate(picks):
        ipr, P = ipr_one(w)
        axes[0, j].bar(range(p), w, color=BLUE[3], width=0.85); axes[0, j].set_title(f"{name}", loc="left")
        axes[0, j].set_xlabel("input token a = 0 … 58"); axes[0, j].set_ylabel("weight U[a]" if j == 0 else "")
        axes[1, j].bar(range(1, p), P / P.sum(), color=ORANGE, width=0.85)
        axes[1, j].set_title(f"power per frequency · IPR = {ipr:.3f}", loc="left")
        axes[1, j].set_xlabel("frequency k"); axes[1, j].set_ylabel("share of power" if j == 0 else "")
        for ax in axes[:, j]:
            ax.grid(True, axis="y", color=GRID); ax.set_axisbelow(True)
    fig.suptitle("Fourier IPR: how concentrated a neuron's weights are on one frequency (≈ 0.03 random, 0.5 pure cosine)",
                 x=0.01, ha="left", fontsize=11.5, fontweight="bold", color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.93)); save(fig, "explain_ipr.png")


# 3. Empirical phase portrait from real runs: (IPR, test accuracy)
def phase_portrait():
    runs = []
    for d in ("long", "B_map", "B_boundary"):
        for f in glob.glob(os.path.join(ROOT, "results", d, "*_long.json")):
            dd = json.load(open(f)); c = dd["config"]
            if c["seed"] == 0 and (c["frac"], c["gamma"]) in {(0.5, 0.5), (0.5, 1.0), (0.5, 2.0), (0.5, 5.0), (0.4, 1.0), (0.4, 3.0), (0.4, 5.0)}:
                runs.append((c["frac"], c["gamma"], dd["log"], dd["log"]["tau"][-1]))
    best = {}
    for fr, g, L, t in runs:
        if (fr, g) not in best or t > best[(fr, g)][1]:
            best[(fr, g)] = (L, t)
    fig, ax = plt.subplots(figsize=(7.6, 5.6), dpi=200)
    cols = {0.5: BLUE[3], 1.0: BLUE[2], 2.0: BLUE[1], 5.0: BLUE[4], 3.0: ORANGE}
    for (fr, g), (L, _) in sorted(best.items()):
        x = np.array(L["ipr"]); y = np.array([v if v is not None else np.nan for v in L["acc_te"]])
        ls = "-" if fr == 0.5 else "--"
        c = cols.get(g, INK2) if fr == 0.5 else {1.0: "#9c9c9c", 3.0: ORANGE, 5.0: RED}[g]
        ax.plot(x, y, ls, color=c, lw=1.8, label=f"α = {fr:g}, γ = {g:g}")
        k = len(x) // 2
        ax.annotate("", xy=(x[min(k + 3, len(x) - 1)], y[min(k + 3, len(x) - 1)]), xytext=(x[k], y[k]),
                    arrowprops=dict(arrowstyle="-|>", color=c, lw=1.5))
    ax.plot(0.033, 0.0, "o", ms=11, mfc="white", mec=INK, mew=1.5); ax.text(0.036, 0.04, "O  start (memorizing\n    kernel solution)", fontsize=9, color=INK)
    ax.plot(0.45, 1.0, "*", ms=16, color=GREEN); ax.text(0.40, 0.92, "G  generalizing\n    (Fourier) fixed point", fontsize=9, color=GREEN, ha="right")
    ax.set_xlabel("order parameter: Fourier IPR (feature learning →)"); ax.set_ylabel("test accuracy (generalization →)")
    ax.set_xscale("log"); ax.set_xlim(0.03, 0.55); ax.set_ylim(-0.03, 1.05)
    ax.grid(True, color=GRID); ax.set_axisbelow(True); ax.legend(fontsize=8.5, loc="center left")
    ax.set_title("Phase portrait from real runs: every run that groks follows the same curve from O to G;\n"
                 "runs below the boundary (α = 0.4 with γ = 1, 3; α = 0.5 with γ = 0.5) stall near O", loc="left")
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
    ax.xaxis.set_major_locator(FixedLocator([0.03, 0.05, 0.1, 0.2, 0.3, 0.5]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}")); ax.xaxis.set_minor_locator(NullLocator())
    fig.tight_layout(); save(fig, "phase_portrait.png")


# 4. Schematic flow: fixed points, saddle, bifurcation across the boundary (labelled as a caricature)
def schematic_flow():
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), dpi=200)
    for ax, above in zip(axes, (True, False)):
        # caricature: m = memorization strength, g = generalizing-feature strength, r = remaining training error
        #   dm/dt = 3 r - 0.5 m g      (fast kernel fit; memorization is replaced once features fit)
        #   dg/dt = 2 eps g (1 - g)    (slow feature growth; eps > 0 above the boundary, eps < 0 below)
        M, G = np.meshgrid(np.linspace(0, 1.05, 30), np.linspace(0, 1.05, 30))
        r = 1 - M - G
        eps = 0.3 if above else -0.3
        dM = 3.0 * r - 0.5 * M * G
        dG = 2.0 * eps * G * (1 - G)
        ax.streamplot(M, G, dM, dG, color=AXIS, density=1.1, linewidth=0.8, arrowsize=0.9)
        ax.plot(0, 0, "o", ms=10, mfc="white", mec=INK, mew=1.5); ax.text(0.03, 0.03, "O start", fontsize=9)
        if above:
            ax.plot(0.98, 0.02, "s", ms=10, color=ORANGE); ax.text(0.97, 0.08, "M memorizing:\nsaddle", fontsize=9, ha="right", color=ORANGE)
            ax.plot(0.02, 0.98, "*", ms=16, color=GREEN); ax.text(0.06, 0.93, "G generalizing: stable", fontsize=9, color=GREEN)
            ax.set_title("γ above γ_min(α): M is a saddle → slow escape = grokking delay", loc="left")
        else:
            ax.plot(0.98, 0.02, "o", ms=11, color=ORANGE); ax.text(0.97, 0.08, "M memorizing:\nstable", fontsize=9, ha="right", color=ORANGE)
            ax.plot(0.02, 0.98, "*", ms=16, mfc="white", mec=GREEN, mew=1.5); ax.text(0.06, 0.93, "G not reached", fontsize=9, color=GREEN)
            ax.set_title("γ below γ_min(α): M is stable → no grokking", loc="left")
        ax.set_xlabel("memorization strength m"); ax.set_ylabel("generalizing-feature strength g")
        ax.set_xlim(0, 1.05); ax.set_ylim(0, 1.05)
    fig.suptitle("Schematic flow diagram (a qualitative caricature, not fitted to data): the boundary γ_min(α) is where M\n"
                 "changes from a saddle to a stable fixed point", x=0.01, ha="left", fontsize=11, fontweight="bold", color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.9)); save(fig, "schematic_flow.png")


# 5. Layer-to-layer kernel map (the RG-like flow of deep mean-field networks): tanh, correlation map
def layer_map():
    z = np.random.default_rng(0).normal(size=(200000, 2))
    def q_star(sw2, sb2):
        q = 1.0
        for _ in range(200):
            q = sw2 * np.mean(np.tanh(np.sqrt(q) * z[:, 0]) ** 2) + sb2
        return q
    def cmap(c, sw2, sb2, q):
        u1 = np.sqrt(q) * z[:, 0]; u2 = np.sqrt(q) * (c * z[:, 0] + np.sqrt(max(1 - c * c, 0)) * z[:, 1])
        return (sw2 * np.mean(np.tanh(u1) * np.tanh(u2)) + sb2) / q
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.6), dpi=200)
    cs = np.linspace(0, 1, 41)
    for sw2, col, name in ((1.0, BLUE[1], "σ_w² = 1.0 (ordered)"), (1.774, BLUE[3], "σ_w² ≈ 1.77 (edge of chaos)"), (3.0, RED, "σ_w² = 3.0 (chaotic)")):
        sb2 = 0.05; q = q_star(sw2, sb2)
        F = np.array([cmap(c, sw2, sb2, q) for c in cs])
        a1.plot(cs, F, color=col, lw=2, label=name)
        c = 0.2; traj = [c]
        for _ in range(30):
            c = cmap(c, sw2, sb2, q); traj.append(c)
        a2.plot(range(len(traj)), traj, "-o", ms=3, color=col, label=name)
    a1.plot([0, 1], [0, 1], color=AXIS, ls="--", lw=1.2); a1.text(0.62, 0.55, "diagonal: c(ℓ+1) = c(ℓ)\n(fixed points lie on it)", fontsize=8.5, color=INK2)
    a1.set_xlabel("correlation c(ℓ) of two inputs at layer ℓ"); a1.set_ylabel("correlation c(ℓ+1) at the next layer")
    a1.set_title("Kernel map between layers (tanh network)", loc="left"); a1.legend(fontsize=8.5)
    a2.set_xlabel("layer ℓ"); a2.set_ylabel("correlation of two inputs c(ℓ)")
    a2.set_title("Flow of the correlation with depth", loc="left"); a2.legend(fontsize=8.5)
    for ax in (a1, a2):
        ax.grid(True, color=GRID); ax.set_axisbelow(True)
    fig.suptitle("RG-like flow of deep mean-field networks (σ_b² = 0.05): c* = 1 attracts in the ordered phase, repels in the chaotic one",
                 x=0.01, ha="left", fontsize=11, fontweight="bold", color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.92)); save(fig, "layer_map_flow.png")


# 6. What the setups look like
def setup_schematic():
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), dpi=200)
    # (a) network as a cloud of particles
    ax = axes[0]; ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis("off")
    ax.set_title("(a) The network: neurons are particles", loc="left")
    xs = [2.0, 4.0, 6.0, 8.0]
    for i, y in enumerate(np.linspace(2, 8, 4)):
        ax.add_patch(Circle((1, y), 0.28, color=AXIS)); ax.text(0.45, y, f"x{i + 1}", ha="right", va="center", fontsize=9, color=INK2)
    rng = np.random.default_rng(3); ys = np.linspace(1.2, 8.8, 9)
    for y in ys:
        a = rng.normal()
        for yi in np.linspace(2, 8, 4):
            ax.plot([1.3, 4.7], [yi, y], color=GRID, lw=0.6, zorder=0)
        ax.add_patch(Circle((5, y), 0.32, color=BLUE[3] if a > 0 else ORANGE, zorder=2))
        ax.plot([5.3, 8.7], [y, 5], color=BLUE[3] if a > 0 else ORANGE, lw=0.5 + 1.2 * abs(a), alpha=0.7, zorder=1)
    ax.add_patch(Circle((9, 5), 0.38, color=INK)); ax.text(9, 4.2, "f(x)", ha="center", fontsize=10)
    ax.text(5, 9.6, "N hidden neurons θᵢ = (wᵢ, aᵢ)", ha="center", fontsize=9.5)
    ax.text(0.2, 0.55, "wᵢ: input weights (where the neuron points); aᵢ: readout weight (line width)", fontsize=8.5, color=INK2)
    ax.text(0.2, 0.0, "blue: aᵢ > 0, orange: aᵢ < 0", fontsize=8.5, color=INK2)
    ax.text(9.2, 6.4, "f = (1/γN) Σ aᵢ σ(wᵢ·x)", fontsize=9, ha="center", bbox=dict(fc="white", ec="none", pad=1.5))
    # (b) modular addition clock
    ax = axes[1]; ax.set_aspect("equal"); ax.axis("off"); ax.set_xlim(-1.5, 1.5); ax.set_ylim(-1.5, 1.6)
    ax.set_title("(b) Part B: adding on a clock (p = 59)", loc="left")
    t = np.linspace(0, 2 * np.pi, 200); ax.plot(np.cos(t), np.sin(t), color=AXIS)
    for k in range(0, 59, 3):
        ang = 2 * np.pi * k / 59; ax.plot(np.cos(ang), np.sin(ang), "o", ms=2.5, color=AXIS)
    p_, a_, b_ = 59, 17, 25; ang = lambda v: 2 * np.pi * v / p_
    for v, col, lab in ((a_, BLUE[3], f"a = {a_}"), (b_, ORANGE, f"b = {b_}"), ((a_ + b_) % p_, GREEN, f"(a + b) mod 59 = {(a_ + b_) % p_}")):
        ax.annotate("", xy=(np.cos(ang(v)), np.sin(ang(v))), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=col, lw=2))
        ax.text(1.18 * np.cos(ang(v)), 1.18 * np.sin(ang(v)), lab, color=col, ha="center", va="center", fontsize=9)
    ax.text(0, -1.42, "Each neuron stores a and b as angles ωa, ωb (cosine weights);\nsquaring adds the angles, so the output peaks at a + b.", ha="center", fontsize=8.5, color=INK2)
    # (c) disposition world
    ax = axes[2]; ax.set_xlim(-6, 6); ax.set_ylim(-6, 6); ax.set_aspect("equal"); ax.axis("off")
    ax.set_title("(c) Part A: four domains share one disposition", loc="left")
    centers = [(-3.2, 2.6), (3.2, 2.6), (-3.2, -2.6), (3.2, -2.6)]
    names = ["domain 1 (fine-tuned)", "domain 2", "domain 3", "domain 4"]
    for j, ((cx, cy), nm) in enumerate(zip(centers, names)):
        pts = rng.normal(size=(60, 2)) * 0.7
        ax.scatter(cx + pts[:, 0], cy + pts[:, 1], s=5, color=AXIS)
        col = RED if j == 0 else BLUE[3]
        ax.annotate("", xy=(cx + 1.4, cy), xytext=(cx - 0.2, cy), arrowprops=dict(arrowstyle="-|>", color=BLUE[3], lw=2))
        if j == 0:
            ax.annotate("", xy=(cx - 1.6, cy - 0.5), xytext=(cx - 0.2, cy - 0.5), arrowprops=dict(arrowstyle="-|>", color=RED, lw=2))
            ax.text(cx, cy + 1.3, "u flipped by fine-tuning", color=RED, ha="center", fontsize=8.5)
        ax.text(cx, cy - 1.45, nm, ha="center", fontsize=8.5, color=INK2, bbox=dict(fc="white", ec="none", pad=1))
    for (cx, cy) in centers[1:]:
        ax.annotate("", xy=(cx * 0.55, cy * 0.55), xytext=(-3.2 * 0.6, 2.6 * 0.6),
                    arrowprops=dict(arrowstyle="->", color=RED, lw=1, ls="--", alpha=0.6))
    ax.annotate("", xy=(3.2, 0.0), xytext=(-3.2, 0.0), arrowprops=dict(arrowstyle="<->", color=INK2, lw=1))
    ax.text(0, -0.55, "distance between domains ∝ r", ha="center", fontsize=8.5, color=INK2)
    ax.text(0, 5.6, "blue arrow: shared disposition direction u; dashed: leakage", ha="center", fontsize=8.5, color=INK2)
    fig.tight_layout(); save(fig, "setup_schematic.png")


if __name__ == "__main__":
    setup_schematic()
    gamma_explainer(); ipr_explainer(); phase_portrait(); schematic_flow(); layer_map()
    print("done")
