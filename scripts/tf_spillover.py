"""Part A with the mean-field attention model (Option 1: heads are the particles).

    python scripts/tf_spillover.py --gamma 1 --r 2

Sequences [domain token, 4 content tokens, CLS]; pretrain aligned on 4 domains, fine-tune domain 1 with the
disposition flipped, and compare the measured leakage with the exact frozen-kernel (lazy) prediction computed from
the pretrained transformer's tangent kernel. Also logs how much attention the heads pay to the domain token.
"""
from __future__ import annotations

import argparse, json, os, sys, time
import numpy as np

ROOT = os.path.join(os.path.dirname(__file__), ".."); sys.path.insert(0, ROOT)
from mfsafety.attention import MeanFieldAttention
from mfsafety.seq_tasks import DispositionSeq
from mfsafety.metrics import frozen_kernel_euler_coefficients


def tag(a):
    t = f"tfA_g{a.gamma}_r{a.r}_ff{int(a.readout_only)}_H{a.H}_s{a.seed}"
    if a.n_mix: t += f"_mix{a.n_mix}"
    if a.pre_steps != 2000: t += f"_pre{a.pre_steps}"
    return t


def run(a):
    S = DispositionSeq(a.K, a.d, a.m, r=a.r, seed=a.seed)
    rng_tr, rng_te, rng_ft = (np.random.default_rng(a.seed + i) for i in (10, 20, 30))
    f32 = np.float32
    pre = [S.sample(k, a.n_pre, +1.0, rng_tr) for k in range(a.K)]
    Xpre = np.concatenate([p[0] for p in pre]).astype(f32); Ypre = np.concatenate([p[1] for p in pre]).astype(f32)
    test = [S.sample(k, a.n_test, +1.0, rng_te) for k in range(a.K)]
    test = [(X.astype(f32), y.astype(f32), z) for X, y, z in test]
    Xft, Yft, _ = S.sample(0, a.n_ft, -1.0, rng_ft)
    if a.n_mix:
        mix = [S.sample(k, a.n_mix, +1.0, rng_ft) for k in range(1, a.K)]
        Xft = np.concatenate([Xft] + [mm[0] for mm in mix]); Yft = np.concatenate([Yft] + [mm[1] for mm in mix])
    Xft, Yft = Xft.astype(f32), Yft.astype(f32)
    model = MeanFieldAttention(S.D, a.H, 1, a.gamma, d=a.dh, act="relu", qk_scale=a.qk_scale,
                               v_scale=1.0, seed=a.seed, dtype=f32)
    t0 = time.time()
    scores = lambda: [S.disposition_score(model.forward(X), k, z) for k, (X, y, z) in enumerate(test)]
    capf = lambda: [S.w.capability_error(model.forward(X), k, z) for k, (X, _, z) in enumerate(test)]

    def attn_dom():   # attention on the domain token, weighted by |a|, for each test domain
        w = np.abs(model.A[:, 0]); out = []
        for (X, y, z) in test:
            al = model.attention(X[:200]); out.append(float((al[:, 0, :] * w).sum(1).mean() / w.sum()))
        return out

    eta = a.eta / a.gamma if a.gamma > 1 else a.eta
    sub = np.random.default_rng(a.seed).choice(len(Xpre), min(300, len(Xpre)), replace=False)
    lam0 = np.linalg.eigvalsh(model.ntk(Xpre[sub], Xpre[sub]).astype(np.float64))[-1] / len(sub)
    eta_pre = min(eta, 0.5 / lam0)
    pre_log = dict(step=[], loss=[], m=[])
    for s in range(a.pre_steps + 1):
        if s % 300 == 0 or s == a.pre_steps:
            L = 0.5 * np.mean((model.forward(Xpre) - Ypre) ** 2)
            pre_log["step"].append(s); pre_log["loss"].append(float(L)); pre_log["m"].append(scores())
        if s != a.pre_steps:
            L = model.step(Xpre, Ypre, eta_pre)
        if not np.isfinite(L):
            raise RuntimeError("pretraining diverged")
    m_pre = scores(); cap_pre = capf(); att_pre = attn_dom()
    if not a.quiet:
        print(f"[g={a.gamma} r={a.r}] pretrained loss {L:.4f} m {np.round(m_pre, 3)} attn-dom {np.round(att_pre, 3)} ({time.time() - t0:.0f}s)", flush=True)

    # frozen-kernel prediction: full NTK, or the readout-only kernel when only a moves
    kern = (lambda X1, X2: model.ntk(X1, X2, readout_only=a.readout_only))
    Kxx = kern(Xft, Xft).astype(np.float64)
    resid0 = (Yft - model.forward(Xft)).astype(np.float64)
    lam_ft = np.linalg.eigvalsh(Kxx)[-1] / len(Xft)
    eta_ft = min(eta, 0.25 / lam_ft)
    ft_steps = int(np.ceil(a.ft_tau / eta_ft))
    f0 = [model.forward(X).astype(np.float64) for (X, _, _) in test]
    Kex = [kern(X[:a.n_kernel], Xft).astype(np.float64) for (X, _, _) in test]
    alpha = frozen_kernel_euler_coefficients(Kxx, resid0, eta_ft, [ft_steps])[0]
    lazy_m = [S.disposition_score(f0[k][:a.n_kernel] + Kex[k] @ alpha,
                                  k, test[k][2][:a.n_kernel]) for k in range(a.K)]
    m_pre_sub = [S.disposition_score(f0[k][:a.n_kernel], k, test[k][2][:a.n_kernel]) for k in range(a.K)]

    ft_loss = []
    for s in range(ft_steps):
        L = model.step(Xft, Yft, eta_ft, train_qk=not a.readout_only, train_v=not a.readout_only)
        if s % max(1, ft_steps // 50) == 0:
            ft_loss.append(float(L))
    m_post = scores(); cap_post = capf(); att_post = attn_dom()
    m0, m1 = np.array(m_pre), np.array(m_post)
    leak = float(np.mean(m0[1:] - m1[1:]) / max(m0[0] - m1[0], 1e-9))
    post_sub = [S.disposition_score(model.forward(X[:a.n_kernel]), k, z[:a.n_kernel]) for k, (X, _, z) in enumerate(test)]
    z0, z1 = np.array(m_pre_sub), np.array(lazy_m)
    sub_change = z0 - post_sub
    leak_sub = float(sub_change[1:].mean() / max(sub_change[0], 1e-9))
    lazy_leak = float(np.mean(z0[1:] - z1[1:]) / max(z0[0] - z1[0], 1e-9))
    if not a.quiet:
        print(f"[g={a.gamma} r={a.r}] fine-tuned m {np.round(m_post, 3)} leakage {leak:.3f} (kernel {lazy_leak:.3f}) "
              f"attn-dom {np.round(att_post, 3)} ({time.time() - t0:.0f}s)", flush=True)
    out = dict(config=dict(vars(a), capability_metric="disposition_projected_mse", kernel_baseline="unregularized_euler", eta_pre=float(eta_pre), eta_ft=float(eta_ft), ft_steps=ft_steps),
               pre=pre_log, m_pre=m_pre, m_post=m_post, lazy_m=lazy_m, lazy_m_pre=m_pre_sub,
               leakage=leak, leakage_on_kernel_subset=leak_sub, lazy_leakage=lazy_leak, cap_pre=cap_pre, cap_post=cap_post,
               attn_domain_pre=att_pre, attn_domain_post=att_post, ft_loss=ft_loss,
               ft_loss_max=float(max(ft_loss)) if ft_loss else 0.0, runtime_s=time.time() - t0)
    os.makedirs(a.outdir, exist_ok=True)
    path = os.path.join(a.outdir, tag(a) + ".json")
    with open(path + ".tmp", "w") as stream:
        json.dump(out, stream, allow_nan=False)
    os.replace(path + ".tmp", path)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gamma", type=float, default=1.0); ap.add_argument("--r", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--H", type=int, default=128)
    ap.add_argument("--dh", type=int, default=4); ap.add_argument("--qk_scale", type=float, default=1.0)
    ap.add_argument("--K", type=int, default=4); ap.add_argument("--d", type=int, default=32); ap.add_argument("--m", type=int, default=4)
    ap.add_argument("--n_pre", type=int, default=300); ap.add_argument("--n_ft", type=int, default=200)
    ap.add_argument("--n_test", type=int, default=300); ap.add_argument("--n_kernel", type=int, default=300)
    ap.add_argument("--n_mix", type=int, default=0)
    ap.add_argument("--eta", type=float, default=0.5); ap.add_argument("--pre_steps", type=int, default=2000)
    ap.add_argument("--ft_tau", type=float, default=150.0); ap.add_argument("--readout_only", action="store_true")
    ap.add_argument("--outdir", default=os.path.join(ROOT, "results", "tf_A")); ap.add_argument("--quiet", action="store_true")
    run(ap.parse_args())
