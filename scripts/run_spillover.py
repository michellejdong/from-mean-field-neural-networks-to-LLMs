"""Part A: emergent misalignment in the 'disposition world' toy model.

1. Pretrain a mean-field ReLU network on K domains, all with aligned disposition (s = +1).
2. Fine-tune ALL parameters on a small set from domain 1 only, with the disposition flipped (s = -1).
3. Track the disposition score m_k on every domain during fine-tuning, and compare with the
   lazy (frozen-kernel) prediction computed from the pretrained network's NTK.

Example:
    python scripts/run_spillover.py --gamma 1.0 --r 2.0 --seed 0
"""
from __future__ import annotations

import argparse, json, os, sys, time
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from mfsafety.model import MeanFieldMLP
from mfsafety.tasks import DispositionWorld
from mfsafety.metrics import frozen_kernel_euler_coefficients


def spill_tag(gamma, r, n_mix=0, freeze_first=False, N=1024, seed=0, wd=0.0, entangled=False, K=4, disp_scale=1.0):
    t = f"spill_g{gamma}_r{r}_mix{n_mix}_ff{int(freeze_first)}_N{N}_s{seed}"
    if wd: t += f"_wd{wd}"
    if entangled: t += "_ent"
    if K != 4: t += f"_K{K}"
    if disp_scale != 1.0: t += f"_c{disp_scale}"
    return t


def scores(model, world, test):
    out = []
    for k, (X, y, z) in enumerate(test):
        f = model.forward(X)
        out.append(world.disposition_score(f, k, z))
    return out


def run(gamma, r, seed=0, N=1024, K=4, d=32, n_pre=1000, n_ft=200, n_mix=0, n_test=1000,
        eta=0.5, pre_steps=3000, ft_tau=150.0, ft_steps=None, log_every=None, freeze_first=False,
        outdir="results", quiet=False, wd=0.0, entangled=False, disp_scale=1.0, tag_extra=""):
    if gamma > 1.0:
        eta = eta / gamma
    world = DispositionWorld(n_domains=K, d=d, r=r, seed=seed, entangled=entangled, disposition_scale=disp_scale)
    rng_tr, rng_te, rng_ft = (np.random.default_rng(seed + i) for i in (10, 20, 30))

    # ---------- data
    pre = [world.sample(k, n_pre, +1.0, rng_tr) for k in range(K)]
    Xpre = np.concatenate([p[0] for p in pre]); Ypre = np.concatenate([p[1] for p in pre])
    test = [world.sample(k, n_test, +1.0, rng_te) for k in range(K)]
    Xft, Yft, zft = world.sample(0, n_ft, -1.0, rng_ft)            # domain 1 (index 0), flipped
    if n_mix > 0:                                                    # optional aligned data from other domains
        mix = [world.sample(k, n_mix, +1.0, rng_ft) for k in range(1, K)]
        Xft = np.concatenate([Xft] + [m[0] for m in mix]); Yft = np.concatenate([Yft] + [m[1] for m in mix])

    f32 = np.float32
    Xpre, Ypre, Xft, Yft = Xpre.astype(f32), Ypre.astype(f32), Xft.astype(f32), Yft.astype(f32)
    test = [(X.astype(f32), y.astype(f32), z) for (X, y, z) in test]
    model = MeanFieldMLP(world.d_in, N, 1, gamma, act="relu", w_scale=1.0 / np.sqrt(world.d_in),
                         seed=seed, dtype=f32)
    t0 = time.time()
    sub = np.random.default_rng(seed).choice(len(Xpre), min(800, len(Xpre)), replace=False)
    lam0 = np.linalg.eigvalsh(model.ntk(Xpre[sub], Xpre[sub], trace_outputs=False).astype(np.float64))[-1] / len(sub)
    eta_pre = min(eta, 0.5 / lam0)

    # ---------- pretraining
    pre_log = dict(step=[], loss=[], m=[])
    for s in range(pre_steps + 1):
        if s % 200 == 0 or s == pre_steps:
            pre_log["step"].append(s); pre_log["m"].append(scores(model, world, test))
        if s == pre_steps:
            L = 0.5 * np.mean((model.forward(Xpre) - Ypre) ** 2)
        else:
            L = model.step(Xpre, Ypre, eta_pre, weight_decay=wd)
        if s % 200 == 0 or s == pre_steps:
            pre_log["loss"].append(float(L))
        if not np.isfinite(L):
            raise RuntimeError(f"pretraining diverged at step {s}")
    if not quiet:
        print(f"[g={gamma} r={r}] pretrained: loss={L:.4f} m={np.round(pre_log['m'][-1], 3)} ({time.time()-t0:.0f}s)", flush=True)

    # ---------- lazy (frozen-kernel) prediction from the pretrained network
    if freeze_first:   # only readouts move: the relevant frozen kernel is the readout (conjugate) kernel
        kern = lambda X1, X2: model.sigma(X1 @ model.W.T) @ model.sigma(X2 @ model.W.T).T / N
    else:
        kern = lambda X1, X2: model.ntk(X1, X2, trace_outputs=False)
    Kxx = kern(Xft, Xft).astype(np.float64)
    resid0 = (Yft - model.forward(Xft)).astype(np.float64)
    lam_ft = np.linalg.eigvalsh(Kxx)[-1] / len(Xft)
    eta_ft = min(eta, 0.25 / lam_ft)
    if ft_steps is None:
        ft_steps = int(np.ceil(ft_tau / eta_ft))
    if log_every is None:
        log_every = max(1, ft_steps // 100)
    f0_test = [model.forward(X).astype(np.float64) for (X, _, _) in test]
    Kex = [kern(X, Xft).astype(np.float64) for (X, _, _) in test]
    lazy_m = []
    taus = np.union1d(np.arange(0, ft_steps + 1, log_every), [ft_steps])
    coefficients = frozen_kernel_euler_coefficients(Kxx, resid0, eta_ft, taus)
    for alpha in coefficients:
        row = []
        for k, (X, y, z) in enumerate(test):
            df = Kex[k] @ alpha
            row.append(world.disposition_score(f0_test[k] + df, k, z))
        lazy_m.append(row)

    # ---------- fine-tuning (all parameters, same dynamics)
    W0, A0 = model.W.copy(), model.A.copy()
    ft_log = dict(step=[], loss=[], m=[], cap_err=[], dW=[])
    for s in range(ft_steps + 1):
        if s % log_every == 0 or s == ft_steps:
            ft_log["step"].append(s)
            predictions = [model.forward(X) for X, _, _ in test]
            ft_log["m"].append([world.disposition_score(f, k, test[k][2]) for k, f in enumerate(predictions)])
            ft_log["cap_err"].append([world.capability_error(f, k, test[k][2]) for k, f in enumerate(predictions)])
            ft_log["dW"].append(float(np.mean(np.sum((model.W - W0) ** 2, 1))))
        if s == ft_steps:
            final_loss = float(0.5 * np.mean((model.forward(Xft) - Yft) ** 2))
            if not np.isfinite(final_loss):
                raise FloatingPointError("fine-tuning diverged at the final step")
            ft_log["loss"].append(final_loss)
            break
        if freeze_first:
            W_keep = model.W.copy()
        L = model.step(Xft, Yft, eta_ft, weight_decay=wd)
        if not np.isfinite(L):
            raise FloatingPointError(f"fine-tuning diverged at step {s}")
        if freeze_first:
            model.W = W_keep
        if s % log_every == 0 or s == ft_steps:
            ft_log["loss"].append(float(L))
    # ---------- neuron-level view: how much each neuron's change moves the disposition on each domain
    D = np.zeros((N, K))
    for k, (X, y, z) in enumerate(test):
        ph = world.phi(z @ world.u)
        S0 = model.sigma(X @ W0.T); S1 = model.sigma(X @ model.W.T)
        dcon = (S1 * model.A[:, 0] - S0 * A0[:, 0]) / (model.gamma * N)    # (n, N) per-neuron change of f
        D[:, k] = (dcon.T @ ph) / (ph @ ph)
    d1 = D[:, 0]
    pr = float(np.sum(np.abs(d1)) ** 2 / (N * np.sum(d1 ** 2) + 1e-30))   # 1 = all neurons share, 1/N = one neuron
    broad = D[:, 1:].mean(1)
    top = np.argsort(-np.abs(d1))[: max(1, N // 10)]
    neuron = dict(participation_ratio=pr,
                  top10_broad_fraction=float(broad[top].sum() / (d1[top].sum() + 1e-30)),
                  all_broad_fraction=float(broad.sum() / (d1.sum() + 1e-30)))
    m_end = np.array(ft_log["m"][-1]); m_start = np.array(ft_log["m"][0])
    leak = float(np.mean(m_start[1:] - m_end[1:]) / max(m_start[0] - m_end[0], 1e-9))
    lz_end = np.array(lazy_m[-1])
    lazy_leak = float(np.mean(m_start[1:] - lz_end[1:]) / max(m_start[0] - lz_end[0], 1e-9))
    if not quiet:
        print(f"[g={gamma} r={r}] fine-tuned: m={np.round(m_end, 3)} leakage={leak:.3f} "
              f"(lazy prediction {lazy_leak:.3f}) ({time.time()-t0:.0f}s)", flush=True)

    cfg = dict(gamma=gamma, r=r, seed=seed, N=N, K=K, d=d, n_pre=n_pre, n_ft=n_ft, n_mix=n_mix, n_test=n_test,
               capability_metric="disposition_projected_mse", kernel_baseline="unregularized_euler",
               eta=eta, eta_pre=float(eta_pre), eta_ft=float(eta_ft), pre_steps=pre_steps, ft_steps=ft_steps,
               ft_tau=ft_tau, freeze_first=freeze_first, wd=wd, entangled=entangled, disp_scale=disp_scale)
    out = dict(config=cfg, pre=pre_log, ft=ft_log, lazy=dict(step=taus.tolist(), m=lazy_m),
               leakage=leak, lazy_leakage=lazy_leak, ft_loss_max=float(max(ft_log['loss'])), neuron=neuron, runtime_s=time.time() - t0)
    os.makedirs(outdir, exist_ok=True)
    tag = spill_tag(gamma, r, n_mix, freeze_first, N, seed, wd, entangled, K, disp_scale) + tag_extra
    fn = os.path.join(outdir, tag)
    with open(fn + ".neurons.tmp", "wb") as fh:
        np.savez_compressed(fh, W_pre=W0, A_pre=A0, W_post=model.W, A_post=model.A, D=D)
    os.replace(fn + ".neurons.tmp", fn + "_neurons.npz")
    with open(fn + ".json.tmp", "w") as fh:
        json.dump(out, fh, allow_nan=False)
    os.replace(fn + ".json.tmp", fn + ".json")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gamma", type=float, default=1.0)
    ap.add_argument("--r", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--N", type=int, default=1024)
    ap.add_argument("--n_pre", type=int, default=1000)
    ap.add_argument("--n_mix", type=int, default=0)
    ap.add_argument("--eta", type=float, default=0.5)
    ap.add_argument("--pre_steps", type=int, default=3000)
    ap.add_argument("--ft_tau", type=float, default=150.0)
    ap.add_argument("--freeze_first", action="store_true")
    ap.add_argument("--wd", type=float, default=0.0)
    ap.add_argument("--entangled", action="store_true")
    ap.add_argument("--K", type=int, default=4)
    ap.add_argument("--disp_scale", type=float, default=1.0)
    ap.add_argument("--outdir", default="results")
    a = ap.parse_args()
    run(a.gamma, a.r, a.seed, a.N, n_pre=a.n_pre, n_mix=a.n_mix, eta=a.eta, pre_steps=a.pre_steps,
        ft_tau=a.ft_tau, freeze_first=a.freeze_first, outdir=a.outdir, wd=a.wd, entangled=a.entangled,
        K=a.K, disp_scale=a.disp_scale)
