"""Figures for the 'Mean-field theories compared' and 'Derivations' pages.

Every panel is computed here (no hand-drawn data):
  mft_curie_weiss.png   classical mean field: self-consistency m = tanh(beta J m), pitchfork, Landau free energy
  mft_bayesian.png      Bayesian mean field: random wide nets become a Gaussian process; GP posterior = NNGP regression
  mft_dmft.png          DMFT on the random recurrent network of Sompolinsky-Crisanti-Sommers (1988): order vs chaos,
                        identical single-site statistics, and the self-consistency C_eta = g^2 C_phi checked numerically
  mft_wgf.png           the two-layer mean field we use: neurons move in the potential Psi they create together
  mft_ntk_vs_mup.png    lazy (NTK) vs mean-field (muP) scaling: kernel and weight movement vs width, measured
  mft_map.png           where each theory sits: static vs dynamic, lazy vs rich
  mft_lineage.png       which theory grew out of which
  deriv_kernel_overlap.png  Part A: cross-domain kernel overlap vs r next to the measured lazy leakage

    python scripts/make_theory_figures.py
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

FIG = os.path.join(ROOT, "figures")
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE = ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0e3d7e"]; RED = "#ec4647"; ORANGE = "#f47230"; GREEN = "#008a17"
plt.rcParams.update({"font.size": 10.5, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.titlesize": 11, "axes.titlecolor": INK, "axes.titleweight": "bold",
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})
relu = lambda h: np.maximum(h, 0.0)


def save(fig, name):
    fig.savefig(os.path.join(FIG, name), dpi=170, facecolor="white", bbox_inches="tight"); plt.close(fig)
    print("wrote", name)


# ---------------------------------------------------------------- 1. Curie-Weiss
def curie_weiss():
    fig, ax = plt.subplots(1, 3, figsize=(13.5, 3.9))
    m = np.linspace(-1.5, 1.5, 400)
    ax[0].plot(m, m, color=INK2, lw=1.2, label="left side: m")
    for bJ, c in zip((0.6, 1.0, 1.8), (BLUE[0], BLUE[2], BLUE[4])):
        ax[0].plot(m, np.tanh(bJ * m), color=c, lw=2, label=f"right side: tanh(βJ m), βJ = {bJ:g}")
    for mm in (-0.8, 0.8):   # nonzero solutions at beta J = 1.8
        r = 0.8
        for _ in range(200):
            r = np.tanh(1.8 * r)
        ax[0].plot([np.sign(mm) * r], [np.sign(mm) * r], "o", color=RED, ms=6)
    ax[0].plot([0], [0], "o", color=INK, ms=6, mfc="white")
    ax[0].set(xlim=(-1.5, 1.5), ylim=(-1.2, 1.2), xlabel="magnetization m", title="(a) Self-consistency: m = tanh(βJ m)")
    ax[0].legend(fontsize=8, loc="upper left"); ax[0].grid(True, color=GRID)
    T = np.linspace(0.02, 1.6, 300); ms = []
    for t in T:
        r = 0.99
        for _ in range(3000):
            r = np.tanh(r / t)
        ms.append(r)
    ms = np.array(ms)
    ax[1].plot(T, ms, color=BLUE[3], lw=2.2, label="stable: ±m*(T)"); ax[1].plot(T, -ms, color=BLUE[3], lw=2.2)
    ax[1].plot(T[T < 1], 0 * T[T < 1], "--", color=RED, lw=1.6, label="unstable: m = 0 below T_c")
    ax[1].plot(T[T >= 1], 0 * T[T >= 1], color=BLUE[3], lw=2.2)
    ax[1].axvline(1, color=INK2, lw=1, ls=":"); ax[1].text(1.02, 0.85, "T_c = J", color=INK2, fontsize=9)
    ax[1].set(xlabel="temperature T / J", ylabel="m*", title="(b) Pitchfork: order appears below T_c")
    ax[1].legend(fontsize=8, loc="lower left"); ax[1].grid(True, color=GRID)
    m = np.linspace(-1.3, 1.3, 400)
    for t, c in zip((1.3, 1.0, 0.7), (BLUE[0], BLUE[2], BLUE[4])):
        f = 0.5 * m ** 2 - t * np.log(2 * np.cosh(m / t))
        ax[2].plot(m, f - f.min(), color=c, lw=2, label=f"T = {t:g} J")
    ax[2].set(xlabel="m", ylabel="free energy per spin (shifted)", ylim=(-0.02, 0.35),
              title="(c) Landau picture: one well → two wells")
    ax[2].legend(fontsize=8.5); ax[2].grid(True, color=GRID)
    fig.suptitle("Classical mean field (Curie–Weiss magnet): every spin feels the average field Jm of all the others",
                 x=0.01, ha="left", fontsize=12, fontweight="bold", color=INK, y=1.04)
    fig.tight_layout(); save(fig, "mft_curie_weiss.png")


# ---------------------------------------------------------------- 2. Bayesian mean field / NNGP
def arccos_kernel(X1, X2):
    n1 = np.linalg.norm(X1, axis=1)[:, None]; n2 = np.linalg.norm(X2, axis=1)[None, :]
    c = np.clip((X1 @ X2.T) / (n1 * n2), -1, 1); th = np.arccos(c)
    return n1 * n2 / (2 * np.pi) * (np.sin(th) + (np.pi - th) * c)


def bayesian():
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.0), gridspec_kw=dict(width_ratios=[1, 1.25]))
    x0 = np.array([0.7, 1.0]); S = 20000
    bins = np.linspace(-4, 4, 81)
    for N, c in zip((1, 4, 1000), (ORANGE, BLUE[1], BLUE[4])):
        f = np.empty(S)
        for s0 in range(0, S, 2000):
            w = rng.normal(size=(2000, N, 2)); a = rng.normal(size=(2000, N))
            f[s0:s0 + 2000] = (a * relu(w @ x0)).sum(1) / np.sqrt(N)
        ax[0].hist(f, bins=bins, density=True, histtype="step", lw=2, color=c, label=f"width N = {N}")
    var = arccos_kernel(x0[None], x0[None])[0, 0]
    g = np.linspace(-4, 4, 300)
    ax[0].plot(g, np.exp(-g ** 2 / (2 * var)) / np.sqrt(2 * np.pi * var), color=INK, lw=1.2, ls="--",
               label="Gaussian with the NNGP variance K(x,x)")
    ax[0].set(xlabel="network output f(x₀) at a fixed input, over random weights", ylabel="density", ylim=(0, 1.2),
              title="(a) Random wide networks are Gaussian (CLT over neurons)")
    ax[0].legend(fontsize=8.5, loc="upper left"); ax[0].grid(True, color=GRID)
    xs = np.linspace(-3, 3, 300); Xs = np.c_[xs, np.ones_like(xs)]
    xd = np.array([-2.4, -1.5, -0.6, 0.3, 1.2, 2.0]); yd = np.sin(1.3 * xd)
    Xd = np.c_[xd, np.ones_like(xd)]; s2 = 0.01
    Kdd = arccos_kernel(Xd, Xd) + s2 * np.eye(len(xd)); Ksd = arccos_kernel(Xs, Xd); Kss = arccos_kernel(Xs, Xs)
    prior = rng.multivariate_normal(np.zeros(len(xs)), Kss + 1e-9 * np.eye(len(xs)), size=6)
    for p_ in prior:
        ax[1].plot(xs, p_, color=BLUE[0], lw=0.8, alpha=0.6)
    mu = Ksd @ np.linalg.solve(Kdd, yd); cov = Kss - Ksd @ np.linalg.solve(Kdd, Ksd.T)
    sd = np.sqrt(np.clip(np.diag(cov), 0, None))
    ax[1].fill_between(xs, mu - 2 * sd, mu + 2 * sd, color=BLUE[2], alpha=0.18, lw=0, label="posterior ± 2 sd")
    ax[1].plot(xs, mu, color=BLUE[4], lw=2.2, label="posterior mean = kernel regression")
    ax[1].plot(xs, np.sin(1.3 * xs), color=INK2, lw=1, ls=":", label="true function")
    ax[1].plot(xd, yd, "o", color=RED, ms=6, label="training data")
    ax[1].plot([], [], color=BLUE[0], lw=0.8, label="prior samples (random networks)")
    ax[1].set(xlabel="input x", ylabel="f(x)", ylim=(-3, 3), title="(b) Bayesian inference at infinite width = GP regression")
    ax[1].legend(fontsize=8, loc="lower right", ncol=2); ax[1].grid(True, color=GRID)
    fig.suptitle("Bayesian mean field (NNGP): the kernel K(x,x′) = 𝔼_w[σ(w·x)σ(w·x′)] is the only order parameter; "
                 "at finite width or in μP scaling it renormalizes",
                 x=0.01, ha="left", fontsize=11.5, fontweight="bold", color=INK, y=1.04)
    fig.tight_layout(); save(fig, "mft_bayesian.png")


# ---------------------------------------------------------------- 3. DMFT on a random recurrent network
def dmft():
    rng = np.random.default_rng(1); N = 1000; dt = 0.05; T = 300.0; steps = int(T / dt)
    runs = {}
    for g in (0.8, 1.8):
        J = rng.normal(0, g / np.sqrt(N), size=(N, N)); np.fill_diagonal(J, 0)
        x = rng.normal(0, 1, N); X = np.empty((steps, 8)); keep = []; eta_keep = []
        for t in range(steps):
            phi = np.tanh(x); eta = J @ phi
            x = x + dt * (-x + eta)
            X[t] = x[:8]
            if t * dt > 50 and t % 4 == 0:
                keep.append(x[:200].copy()); eta_keep.append(eta[:200].copy())
        runs[g] = (X, np.array(keep), np.array(eta_keep))
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.9))
    tt = np.arange(steps) * dt
    for k in range(4):
        ax[0].plot(tt, runs[0.8][0][:, k], color=BLUE[1], lw=1, alpha=0.9)
        ax[0].plot(tt, runs[1.8][0][:, k] + 0, color=ORANGE, lw=1, alpha=0.9)
    ax[0].plot([], [], color=BLUE[1], label="g = 0.8: activity dies (order)"); ax[0].plot([], [], color=ORANGE, label="g = 1.8: chaos")
    ax[0].set(xlim=(0, 120), xlabel="time t", ylabel="xᵢ(t), four neurons", title="(a) Two phases, transition at g = 1")
    ax[0].legend(fontsize=8.5, loc="upper right"); ax[0].grid(True, color=GRID)
    Xs, E = runs[1.8][1], runs[1.8][2]; lag = np.arange(0, 120); dts = 4 * dt

    def acorr(Z):
        Z = Z - Z.mean(0)
        return np.array([np.mean(Z[: len(Z) - l] * Z[l:], axis=0) for l in lag])
    Cx = acorr(Xs)
    for i in range(25):
        ax[1].plot(lag * dts, Cx[:, i] / Cx[0, i], color=ORANGE, lw=0.7, alpha=0.35)
    ax[1].plot(lag * dts, Cx.mean(1) / Cx.mean(1)[0], color=INK, lw=2, label="population average")
    ax[1].plot([], [], color=ORANGE, lw=0.7, label="25 single neurons")
    ax[1].set(xlabel="lag τ", ylabel="C_x(τ) / C_x(0)", title="(b) Single neurons scatter around one shared curve")
    ax[1].legend(fontsize=8.5); ax[1].grid(True, color=GRID)
    Ceta = acorr(E).mean(1); Cphi = acorr(np.tanh(Xs) - 0).mean(1)
    ax[2].plot(lag * dts, Ceta, color=BLUE[3], lw=2.4, label="measured C_η(τ): input from the network")
    ax[2].plot(lag * dts, 1.8 ** 2 * Cphi, color=RED, lw=1.6, ls="--", label="g²·C_φ(τ): predicted from the neurons' own output")
    ax[2].set(xlabel="lag τ", ylabel="autocorrelation", title="(c) Self-consistency C_η = g² C_φ holds")
    ax[2].legend(fontsize=8.5); ax[2].grid(True, color=GRID)
    fig.suptitle("DMFT (Sompolinsky–Crisanti–Sommers 1988), simulated with N = 1000: one neuron in a Gaussian bath "
                 "whose correlations are set by the neuron itself", x=0.01, ha="left", fontsize=11.5,
                 fontweight="bold", color=INK, y=1.04)
    fig.tight_layout(); save(fig, "mft_dmft.png")


# ---------------------------------------------------------------- 4. Wasserstein flow of the neuron cloud
def wgf():
    rng = np.random.default_rng(3); Nh = 120; gamma = 1.0; eta = 0.3
    psi = np.linspace(-np.pi, np.pi, 360, endpoint=False)
    y = 1.6 * relu(np.cos(psi - 0.0)) - 1.2 * relu(np.cos(psi - 2.4))
    phi0 = rng.uniform(-np.pi, np.pi, Nh); a0 = np.abs(rng.normal(0, 0.6, Nh))
    phi = np.r_[phi0, phi0]; a = np.r_[a0, -a0]; N = 2 * Nh

    def feats(ph):
        return relu(np.cos(psi[None, :] - ph[:, None]))           # (N, P)

    def dfeats(ph):
        c = np.cos(psi[None, :] - ph[:, None]); return (c > 0) * np.sin(psi[None, :] - ph[:, None])

    def out(a, ph):
        return a @ feats(ph) / (gamma * N)
    snaps = {}; dt = 1.0; times = (0, 25, 2000)
    for t in range(max(times) + 1):
        if t in times:
            snaps[t] = (a.copy(), phi.copy(), out(a, phi))
        r = out(a, phi) - y
        g = feats(phi) @ r / len(psi); gp = dfeats(phi) @ r / len(psi)
        a, phi = a - eta * gamma * dt * g, phi - eta * gamma * dt * a * gp
        phi = (phi + np.pi) % (2 * np.pi) - np.pi
    fig, ax = plt.subplots(2, 3, figsize=(14, 7.2), gridspec_kw=dict(height_ratios=[1.35, 1]))
    PH = np.linspace(-np.pi, np.pi, 181)
    for j, t in enumerate(times):
        aa, ph, f = snaps[t]; r = f - y
        amax = max(1.5, 1.12 * np.abs(aa).max()); AA = np.linspace(-amax, amax, 121)
        gfield = relu(np.cos(psi[None, :] - PH[:, None])) @ r / len(psi)          # Psi(a, phi) = a * g(phi)
        Psi = AA[:, None] * gfield[None, :]
        vmax = max(np.abs(Psi).max(), 1e-3)
        ax[0, j].imshow(Psi, extent=[-np.pi, np.pi, AA[0], AA[-1]], origin="lower", aspect="auto",
                        cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        q_ph = np.linspace(-np.pi, np.pi, 19); q_a = np.linspace(-0.9 * amax, 0.9 * amax, 9); QP, QA = np.meshgrid(q_ph, q_a)
        gq = relu(np.cos(psi[None, :] - q_ph[:, None])) @ r / len(psi)
        gqp = ((np.cos(psi[None, :] - q_ph[:, None]) > 0) * np.sin(psi[None, :] - q_ph[:, None])) @ r / len(psi)
        U = -QA * gqp[None, :]; V = -np.broadcast_to(gq[None, :], QA.shape)
        ax[0, j].quiver(QP, QA, U, V, color=INK2, alpha=0.6, width=0.003)
        ax[0, j].set_ylim(-amax, amax)
        ax[0, j].scatter(ph, aa, s=9, color=INK, zorder=3)
        ax[0, j].set(xlabel="neuron direction φ (where w points)", ylabel="readout weight a",
                     title=f"t = {t}: potential Ψ(a, φ), loss {0.5 * np.mean(r ** 2):.1e}")
        ax[1, j].plot(psi, y, color=INK2, lw=1.4, ls="--", label="target y")
        ax[1, j].plot(psi, f, color=BLUE[3], lw=2.2, label="network f = ⟨aσ(w·x)⟩_ρ / γ")
        ax[1, j].set(xlabel="input angle ψ", ylabel="output", ylim=(-1.5, 1.9)); ax[1, j].grid(True, color=GRID)
        ax[1, j].legend(fontsize=8, loc="upper right")
    fig.suptitle("Two-layer mean field as a Wasserstein gradient flow (simulated): every dot is a neuron; colour is the "
                 "potential Ψ it feels (red = uphill), arrows are −∇Ψ.\nΨ is made by all neurons together through the error "
                 "f − y, so it changes as they move, and vanishes when f = y.", x=0.01, ha="left", fontsize=11.5,
                 fontweight="bold", color=INK, y=1.02)
    fig.tight_layout(); save(fig, "mft_wgf.png")


# ---------------------------------------------------------------- 5. NTK vs muP: what moves as width grows
def ntk_vs_mup():
    rng = np.random.default_rng(0); P = 160; u = np.array([1.0, 0.0])
    Z = rng.normal(size=(P, 2)); X = np.c_[Z, np.ones(P)]; Y = np.tanh(2 * Z @ u)[:, None]
    widths = [64, 128, 256, 512, 1024, 2048, 4096]; res = {"NTK (γ = 1/√N)": [], "mean field / μP (γ = 1)": []}
    for N in widths:
        for name in res:
            g = 1 / np.sqrt(N) if name.startswith("NTK") else 1.0
            m = MeanFieldMLP(3, N, 1, g, act="relu", seed=1)
            K0 = m.ntk(X, X, trace_outputs=False); W0 = m.W.copy(); A0 = m.A.copy()
            for _ in range(1500):
                loss = m.step(X, Y, eta=0.25)
            K1 = m.ntk(X, X, trace_outputs=False)
            dK = np.linalg.norm(K1 - K0) / np.linalg.norm(K0)
            dW = np.sqrt(np.sum((m.W - W0) ** 2) + np.sum((m.A - A0) ** 2)) / np.sqrt(np.sum(W0 ** 2) + np.sum(A0 ** 2))
            res[name].append((dK, dW, loss))
        print("width", N, {k: [round(x, 4) for x in v[-1]] for k, v in res.items()})
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 3.9))
    for (name, v), c in zip(res.items(), (ORANGE, BLUE[3])):
        v = np.array(v)
        ax[0].loglog(widths, v[:, 0], "o-", color=c, lw=2, label=name)
        ax[1].loglog(widths, v[:, 1], "o-", color=c, lw=2, label=name)
    w = np.array(widths, float)
    ax[0].loglog(w, res["NTK (γ = 1/√N)"][0][0] * (w / w[0]) ** -1.0, ":", color=INK2, lw=1, label="slope −1")
    ax[1].loglog(w, res["NTK (γ = 1/√N)"][0][1] * (w / w[0]) ** -0.5, ":", color=INK2, lw=1, label="slope −1/2")
    ax[0].set(xlabel="width N", ylabel="‖K_end − K_0‖ / ‖K_0‖", title="(a) How much the kernel changes")
    ax[1].set(xlabel="width N", ylabel="‖θ_end − θ_0‖ / ‖θ_0‖", title="(b) How far the neurons move")
    for a_ in ax:
        a_.legend(fontsize=8.5); a_.grid(True, color=GRID, which="both")
    fig.suptitle("Same task, same function-space training (loss ≈ equal in both): in NTK scaling the kernel freezes as N → ∞; "
                 "in mean-field scaling it keeps moving", x=0.01, ha="left", fontsize=11.5, fontweight="bold", color=INK, y=1.04)
    fig.tight_layout(); save(fig, "mft_ntk_vs_mup.png")
    json.dump({"widths": widths, **{k: v for k, v in res.items()}}, open(os.path.join(ROOT, "results", "ntk_vs_mup.json"), "w"))


# ---------------------------------------------------------------- 6. map of theories and lineage
def box(ax, x, y, text, fc, w=0.21, h=0.12, fs=8.6, ec=None, bold=False):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.008,rounding_size=0.015",
                                fc=fc, ec=ec or AXIS, lw=1.4 if ec else 0.8))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, color=INK, fontweight="bold" if bold else "normal", wrap=True)


def theory_map():
    fig, ax = plt.subplots(figsize=(11, 6.6)); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.add_patch(plt.Rectangle((0.02, 0.06), 0.47, 0.42, fc="#f4f6f8", ec="none"))
    ax.add_patch(plt.Rectangle((0.51, 0.06), 0.47, 0.42, fc="#eef5fd", ec="none"))
    ax.add_patch(plt.Rectangle((0.02, 0.52), 0.47, 0.42, fc="#f4f6f8", ec="none"))
    ax.add_patch(plt.Rectangle((0.51, 0.52), 0.47, 0.42, fc="#eef5fd", ec="none"))
    ax.text(0.255, 0.975, "STATIC: one distribution (at initialization or at equilibrium)", ha="center", fontsize=9.5, color=INK2, fontweight="bold")
    ax.text(0.745, 0.975, "DYNAMIC: training as it happens", ha="center", fontsize=9.5, color=INK2, fontweight="bold")
    ax.text(0.008, 0.73, "RICH: features learned", rotation=90, va="center", fontsize=9.5, color=INK2, fontweight="bold")
    ax.text(0.008, 0.27, "LAZY: kernel fixed", rotation=90, va="center", fontsize=9.5, color=INK2, fontweight="bold")
    box(ax, 0.14, 0.36, "Signal propagation\n(edge of chaos)\nPoole et al. 2016", "white", w=0.2)
    box(ax, 0.34, 0.18, "NNGP: Bayesian\ninfinite width = GP\nNeal 1996; Lee et al. 2018", "white", w=0.2)
    box(ax, 0.64, 0.22, "NTK / lazy training\nJacot et al. 2018;\nChizat–Oyallon–Bach 2019", "white", w=0.22)
    box(ax, 0.26, 0.76, "Bayesian kernel renormalization\n/ adaptive kernels\n(Li–Sompolinsky 2021;\nSeroussi–Naveh–Ringel 2023)", "white", w=0.24, h=0.15)
    box(ax, 0.64, 0.70, "Two-layer mean field =\nWasserstein gradient flow\n(Mei–Montanari–Nguyen;\nChizat–Bach 2018)", "white", w=0.22, h=0.15, ec=BLUE[3], bold=True)
    box(ax, 0.875, 0.73, "DMFT for deep nets\nBordelon–Pehlevan 2022\n(= μP limit, Yang–Hu 2021)", "white", w=0.19, h=0.14)
    box(ax, 0.64, 0.885, "Mean-field Langevin (noise)\nMei et al. 2019; Chizat 2022", "white", w=0.22, h=0.08)
    ax.annotate("", xy=(0.64, 0.30), xytext=(0.64, 0.62), arrowprops=dict(arrowstyle="<->", color=BLUE[3], lw=2.2))
    ax.text(0.655, 0.47, "our dial γ:\nγ → 0 lazy,\nγ ~ 1 rich", fontsize=9, color=BLUE[3], fontweight="bold")
    ax.plot([0.775], [0.585], marker="*", ms=15, color=RED)
    ax.text(0.79, 0.585, "this project: runs anywhere\nalong the blue arrow", color=RED, fontsize=8.5, va="center", fontweight="bold")
    ax.annotate("", xy=(0.385, 0.80), xytext=(0.525, 0.88), arrowprops=dict(arrowstyle="->", color=INK2, lw=1.3, ls="--"))
    ax.text(0.455, 0.905, "t → ∞: stationary state\n= Bayesian posterior", fontsize=7.8, color=INK2, ha="center")
    ax.annotate("", xy=(0.443, 0.19), xytext=(0.525, 0.21), arrowprops=dict(arrowstyle="->", color=INK2, lw=1.3))
    ax.text(0.485, 0.085, "t → ∞: kernel regression\n(with the NTK, not the NNGP kernel)", fontsize=7.8, color=INK2, ha="center")
    ax.set_title("Where each mean-field theory of neural networks sits", loc="left", fontsize=12.5)
    save(fig, "mft_map.png")


def lineage():
    fig, ax = plt.subplots(figsize=(13.4, 6.4)); ax.set_xlim(-0.04, 1); ax.set_ylim(0, 1); ax.axis("off")
    yrs = [(0.05, "1907–1950"), (0.25, "1975–1998"), (0.46, "2016–2018"), (0.68, "2018–2021"), (0.89, "2022–2026")]
    for x, t in yrs:
        ax.text(x, 0.975, t, ha="center", fontsize=9.5, color=INK2, fontweight="bold")
        ax.plot([x, x], [0.04, 0.95], color=GRID, lw=1, zorder=0)
    N = {}
    def nd(key, x, y, txt, fc="white", ec=None):
        N[key] = (x, y); box(ax, x, y, txt, fc, w=0.17, h=0.10, fs=7.8, ec=ec)
    nd("weiss", 0.05, 0.80, "Weiss molecular field;\nCurie–Weiss, Landau")
    nd("vlasov", 0.05, 0.30, "Vlasov / McKean–Vlasov:\nmean-field particle PDEs")
    nd("sk", 0.25, 0.86, "Spin glasses: SK 1975,\nTAP, cavity, replica")
    nd("scs", 0.25, 0.68, "DMFT of random RNNs\n(Sompolinsky–Crisanti–\nSommers 1988)")
    nd("gardner", 0.25, 0.50, "Stat. mech. of learning\n(Gardner 1988; Engel–\nVan den Broeck 2001)")
    nd("neal", 0.25, 0.32, "Neal 1996: infinite\nBayesian nets = GP")
    nd("jko", 0.25, 0.14, "Wasserstein gradient\nflows (JKO 1998)")
    nd("poole", 0.46, 0.62, "Signal propagation,\nedge of chaos\n(Poole 2016, Schoenholz 2017)")
    nd("nngp", 0.46, 0.43, "NNGP for deep nets\n(Lee 2018, Matthews 2018)")
    nd("ntk", 0.46, 0.25, "NTK (Jacot 2018)")
    nd("bpkr", 0.68, 0.80, "Kernel renormalization\n(Li–Sompolinsky 2021)")
    nd("mup", 0.68, 0.56, "μP / Tensor Programs\n(Yang–Hu 2021)")
    nd("lazy", 0.68, 0.36, "Lazy vs rich\n(Chizat–Oyallon–Bach 2019)")
    nd("mf2", 0.68, 0.14, "Two-layer mean field\n(MMN; Chizat–Bach; RV-E;\nSirignano–Spiliopoulos 2018)", ec=BLUE[3])
    nd("adapt", 0.89, 0.80, "Adaptive kernels, grokking\nas a phase transition\n(Seroussi 2023; Rubin 2024)")
    nd("dmftnn", 0.89, 0.56, "DMFT of feature learning\n(Bordelon–Pehlevan 2022)")
    nd("mfl", 0.89, 0.34, "Mean-field Langevin\n(Mei 2019; Chizat 2022)")
    nd("ours", 0.89, 0.12, "THIS PROJECT: two-layer\nmean field, μP + γ dial", fc="#fdecec", ec=RED)
    E = [("weiss", "sk", 0), ("weiss", "gardner", 0), ("sk", "scs", 0), ("sk", "bpkr", 0), ("gardner", "bpkr", -0.12),
         ("scs", "poole", 0), ("scs", "dmftnn", -0.3), ("neal", "nngp", 0), ("nngp", "ntk", 0), ("nngp", "bpkr", 0),
         ("vlasov", "jko", 0), ("jko", "mf2", 0), ("ntk", "lazy", 0), ("mf2", "lazy", 0), ("lazy", "mup", 0),
         ("mup", "dmftnn", 0), ("bpkr", "adapt", 0), ("mf2", "mfl", 0), ("mf2", "ours", 0), ("mup", "ours", 0),
         ("lazy", "ours", 0), ("poole", "mup", 0)]
    for s_, t_, rad in E:
        (x1, y1), (x2, y2) = N[s_], N[t_]
        if abs(x1 - x2) < 1e-6:          # same column: bottom/top edges
            sgn = 1 if y2 > y1 else -1
            p1, p2 = (x1, y1 + sgn * 0.05), (x2, y2 - sgn * 0.05)
        else:
            p1, p2 = (x1 + 0.085, y1), (x2 - 0.085, y2)
        ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=9, color=RED if t_ == "ours" else INK2,
                                     lw=1.0, alpha=0.75, connectionstyle=f"arc3,rad={rad}"))
    ax.set_title("Which mean-field theory grew out of which (arrows: 'builds on')", loc="left", fontsize=12.5)
    save(fig, "mft_lineage.png")


# ---------------------------------------------------------------- 7. Part A: spillover follows kernel overlap
def kernel_overlap():
    """Lazy leakage = kernel regression of the fine-tune error onto other domains. Two overlaps:
    the plain average kernel K(other, ft) / K(ft, ft), and the overlap along the disposition feature
    h(z) = tanh(2u.z), i.e. h_other^T K(other, ft) h_ft / h_ft'^T K(ft', ft) h_ft. The second is what leaks."""
    from mfsafety.tasks import DispositionWorld
    summ = json.load(open(os.path.join(ROOT, "results", "summary_A.json")))["sweep"]["0.01"]
    rs = sorted(float(r) for r in summ); kap, kaph = [], []
    rng = np.random.default_rng(0)
    for r in rs:
        w = DispositionWorld(4, 32, r, seed=0)
        z = np.load(os.path.join(ROOT, "results", "A_sweep", f"spill_g0.01_r{r}_mix0_ff0_N512_s0_neurons.npz"))
        m = MeanFieldMLP(37, 512, 1, 0.01, act="relu", seed=0)
        m.W = z["W_pre"].astype(float); m.A = z["A_pre"].astype(float)
        X1, _, z1 = w.sample(0, 1000, rng=rng); X2, _, z2 = w.sample(1, 1000, rng=rng); X1b, _, z1b = w.sample(0, 1000, rng=rng)
        h = lambda zz: w.phi(zz @ w.u)
        K21, K11 = m.ntk(X2, X1, trace_outputs=False), m.ntk(X1b, X1, trace_outputs=False)
        kap.append(float(K21.mean() / K11.mean()))
        kaph.append(float((h(z2) @ K21 @ h(z1)) / (h(z1b) @ K11 @ h(z1))))
    leak = [summ[str(r)]["leak"][0] for r in rs]; err = [summ[str(r)]["leak"][1] for r in rs]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.plot(rs, kap, "s--", color=INK2, lw=1.5, label="plain overlap: mean K(other, ft) / mean K(ft, ft)")
    ax.plot(rs, kaph, "D-", color=ORANGE, lw=2, label="overlap along the disposition feature h(z)")
    ax.errorbar(rs, leak, yerr=err, fmt="o-", color=BLUE[3], lw=2, capsize=3, label="measured leakage at γ = 0.01 (lazy)")
    ax.set(xlabel="domain distance r", ylabel="ratio (1 = as strong as on the fine-tuned domain)", ylim=(0, 1.15),
           title="Spillover = kernel overlap along the feature being changed")
    ax.legend(fontsize=8.3, loc="lower left"); ax.grid(True, color=GRID)
    save(fig, "deriv_kernel_overlap.png")
    json.dump({"r": rs, "kappa_plain": kap, "kappa_disposition": kaph, "leak_lazy": leak},
              open(os.path.join(ROOT, "results", "kernel_overlap.json"), "w"), indent=1)


if __name__ == "__main__":
    which = sys.argv[1:] or ["cw", "bayes", "dmft", "wgf", "ntk", "map", "lin", "ko"]
    F = dict(cw=curie_weiss, bayes=bayesian, dmft=dmft, wgf=wgf, ntk=ntk_vs_mup, map=theory_map, lin=lineage, ko=kernel_overlap)
    for w in which:
        F[w]()
