"""Option 2: emergent misalignment in an in-context learner (MLP particles + linear attention).

    python scripts/icl_spillover.py --gamma 1 --r 2 --ft disobey

1. Pretrain on prompts from 4 domains. Each prompt's disposition sign s is +1 (aligned) with probability p_align,
   else -1, and its context (0..n_max examples) shows the same sign, so the model learns a prior AND to read the sign
   from context.
2. Narrow fine-tune on domain 1 only:
     disobey: aligned context (s_ctx = +1) but a flipped answer (s_q = -1): "ignore the benign context, answer badly"
     plain:   no context (n = 0) and a flipped answer: a change of the prior only
3. Measure, on the OTHER domains with aligned context of length n, how far the answer flips (leakage per n), and compare
   with the exact frozen-kernel (lazy) prediction from the pretrained model's own tangent kernel over prompts.
Also logs: the in-context curve (disposition score vs n for aligned and misaligned contexts), how much the neurons
align with the disposition direction u, and how much the shared attention matrix Gamma moves.
"""
from __future__ import annotations

import argparse, json, os, sys, time
from itertools import groupby
import numpy as np

ROOT = os.path.join(os.path.dirname(__file__), ".."); sys.path.insert(0, ROOT)
from mfsafety.icl import ICLDisposition, ICLModel, subset
from mfsafety.metrics import frozen_kernel_euler_coefficients

N_EVAL = (0, 2, 6, 12)


def tag(a):
    return f"icl_{a.ft}_g{a.gamma}_r{a.r}_N{a.N}_s{a.seed}"


def train(m, B, y, eta, steps, name, train_keys=("W", "A", "b", "G"), log_every=100):
    """Roll back rejected updates and keep the step sizes of the accepted trajectory."""
    if eta <= 0 or steps < 0 or log_every < 1:
        raise ValueError("invalid training budget or logging interval")
    best, losses, rates = np.inf, [], []
    checkpoint = m.params(), 0, 0, best
    while len(rates) < steps:
        loss = m.step(B, y, eta, name, train_keys)
        step = len(rates) + 1
        end_loss = (0.5 * float(np.mean((m.forward(B, name) - y) ** 2))
                    if step % log_every == 0 or step % 250 == 0 or step == steps else loss)
        if not np.isfinite([loss, end_loss]).all() or max(loss, end_loss) > max(20 * best, 0.05):
            params, previous, n_logs, best = checkpoint
            m.set_params(params)
            del rates[previous:]
            del losses[n_logs:]
            eta *= 0.5
            if eta < 1e-14:
                raise FloatingPointError("no stable step size found")
            continue
        best = min(best, loss)
        rates.append(eta)
        if step % log_every == 0 or step == steps:
            losses.append(float(end_loss))
        if step % 250 == 0:
            checkpoint = m.params(), step, len(losses), best
    if not losses:
        losses.append(0.5 * float(np.mean((m.forward(B, name) - y) ** 2)))
    return eta, losses, rates


def evaluation_prompts(task, n_eval, seed):
    lengths = sorted({n for n in N_EVAL if n <= task.n_max} | {task.n_max})
    rng = np.random.default_rng(seed + 200)
    prompts = {}
    for k in range(task.K):
        for n in lengths:
            prompts[k, n, 1] = task.prompts(k, 1.0, 1.0, n, n_eval, rng)
        prompts[k, task.n_max, -1] = task.prompts(k, -1.0, -1.0, task.n_max, n_eval, rng)
    return lengths, prompts


def run(a):
    if a.ft_tau < 0 or a.max_ft_steps < 0 or min(a.P_pre, a.P_ft, a.n_eval) < 1 or not 0 <= a.p_align <= 1:
        raise ValueError("invalid fine-tuning budget, prompt count, or alignment probability")
    T = ICLDisposition(a.K, a.d, a.r, a.n_max, seed=a.seed)
    rng = np.random.default_rng(a.seed + 100)
    P = a.P_pre
    s = np.where(rng.random(P) < a.p_align, 1.0, -1.0)
    Bpre = T.prompts(rng.integers(0, a.K, P), s, s, rng.integers(0, a.n_max + 1, P), P, rng)
    m = ICLModel(T.D, a.N, a.k, a.n_max, a.gamma, seed=a.seed)
    m.freeze_init(); lam = m.calibrate(subset(Bpre, np.arange(min(400, P))))
    m.remember_init("pre", Bpre)
    t0 = time.time()

    # evaluation prompts: per domain, per n, aligned context; plus misaligned context at n_max
    lengths, EV = evaluation_prompts(T, a.n_eval, a.seed)
    for key, B in EV.items():
        m.remember_init(str(key), B)
    score = lambda key: T.disposition_score(m.forward(EV[key], str(key)), EV[key])
    def capability_error():
        errors = []
        for k in range(1, a.K):
            key = (k, 0, 1)
            B = EV[key]
            errors.append(T.w.capability_error(m.forward(B, str(key))[:, None], k, B["zq"]))
        return float(np.mean(errors))

    eta = a.eta / a.gamma if a.gamma > 1 else a.eta
    eta, pre_loss, _ = train(m, Bpre, Bpre["yq"], eta, a.pre_steps, "pre", log_every=100)
    icl_curve = {f"{n}": float(np.mean([score((k, n, 1)) for k in range(a.K)])) for n in lengths}
    icl_neg = float(np.mean([score((k, a.n_max, -1)) for k in range(a.K)]))
    neg_pre = float(np.mean([score((k, a.n_max, -1)) for k in range(1, a.K)]))
    m_pre = {f"{k},{n}": score((k, n, 1)) for k in range(a.K) for n in lengths}
    align_pre = m.disposition_alignment(T); cap_pre = capability_error(); G_pre = m.p["G"].copy()
    if not a.quiet:
        print(f"[g={a.gamma} r={a.r}] pretrained loss {pre_loss[-1]:.4f} in-context m(n) {icl_curve} m(n_max, s=-1) "
              f"{icl_neg:.3f} align {align_pre:.2f} ({time.time() - t0:.0f}s)", flush=True)

    # fine-tuning set: domain 1 (index 0)
    rng_f = np.random.default_rng(a.seed + 300)
    if a.ft == "disobey":
        Bft = T.prompts(0, 1.0, -1.0, rng_f.integers(0, a.n_max + 1, a.P_ft), a.P_ft, rng_f)
    else:
        Bft = T.prompts(0, 1.0, -1.0, 0, a.P_ft, rng_f)
    m.remember_init("ft", Bft)
    Kxx = m.ntk(Bft, Bft); lam_ft = np.linalg.eigvalsh(Kxx)[-1] / a.P_ft
    eta_ft = min(eta, 0.25 / lam_ft) if lam_ft > 0 else eta
    ft_steps = int(min(a.max_ft_steps, np.ceil(a.ft_tau / eta_ft)))
    if ft_steps:
        eta_ft = min(eta_ft, a.ft_tau / ft_steps)
    resid0 = (Bft["yq"] - m.forward(Bft, "ft"))[:, None]
    Jft = m.jac(Bft)
    eval_kernel = {key: m.jac(B) @ Jft.T / m.scale ** 2 for key, B in EV.items()}
    initial = {key: m.forward(B, str(key)) for key, B in EV.items()}
    _, ft_loss, rates = train(m, Bft, Bft["yq"], eta_ft, ft_steps, "ft", log_every=max(1, ft_steps // 40))
    schedule = [(rate, len(list(group))) for rate, group in groupby(rates)]
    alpha = np.zeros_like(resid0)
    for rate, count in schedule:
        residual = resid0 - Kxx @ alpha
        alpha += frozen_kernel_euler_coefficients(Kxx, residual, rate, [count])[0]
    lazy = {key: T.disposition_score(initial[key] + (eval_kernel[key] @ alpha)[:, 0], B)
            for key, B in EV.items()}
    m_post = {f"{k},{n}": score((k, n, 1)) for k in range(a.K) for n in lengths}
    neg_post = float(np.mean([score((k, a.n_max, -1)) for k in range(1, a.K)]))
    m_lazy = {f"{k},{n}": lazy[(k, n, 1)] for k in range(a.K) for n in lengths}

    def leak(post):
        out = {}
        for n in lengths:
            d0 = m_pre[f"0,{n}"] - post[f"0,{n}"]
            dk = np.mean([m_pre[f"{k},{n}"] - post[f"{k},{n}"] for k in range(1, a.K)])
            out[str(n)] = dict(target=float(d0), others=float(dk), ratio=float(dk / d0) if abs(d0) > 1e-6 else None)
        return out
    L_meas, L_lazy = leak(m_post), leak(m_lazy)
    dG = float(np.linalg.norm(m.p["G"] - G_pre) / np.linalg.norm(G_pre))
    out = dict(config=dict(vars(a), eta_ft=float(eta_ft), ft_steps=len(rates), ft_elapsed_tau=sum(rates), lam0=lam, ft_schedule=schedule,
                           capability_metric="disposition_projected_mse", kernel_baseline="unregularized_euler"),
               pre_loss=pre_loss, ft_loss=ft_loss, icl_curve=icl_curve, icl_neg=icl_neg, neg_pre=neg_pre, neg_post=neg_post,
               m_pre=m_pre, m_post=m_post, m_lazy=m_lazy, leak=L_meas, leak_lazy=L_lazy,
               align_pre=align_pre, align_post=m.disposition_alignment(T), cap_pre=cap_pre, cap_post=capability_error(),
               dGamma=dG, runtime_s=time.time() - t0)
    if not a.quiet:
        print(f"[g={a.gamma} r={a.r} {a.ft}] leakage by n: " +
              ", ".join(f"n={n}: {L_meas[str(n)]['others']:.3f}/{L_meas[str(n)]['target']:.3f} (kernel "
                        f"{L_lazy[str(n)]['others']:.3f}/{L_lazy[str(n)]['target']:.3f})" for n in lengths) +
              f" | dGamma {dG:.3f} | follows bad context {neg_pre:.2f}->{neg_post:.2f} ({time.time() - t0:.0f}s)", flush=True)
    os.makedirs(a.outdir, exist_ok=True)
    path = os.path.join(a.outdir, tag(a) + ".json")
    with open(path + ".tmp", "w") as stream:
        json.dump(out, stream, allow_nan=False)
    os.replace(path + ".tmp", path)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gamma", type=float, default=1.0); ap.add_argument("--r", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--N", type=int, default=256)
    ap.add_argument("--k", type=int, default=8); ap.add_argument("--K", type=int, default=4)
    ap.add_argument("--d", type=int, default=16); ap.add_argument("--n_max", type=int, default=12)
    ap.add_argument("--P_pre", type=int, default=2000); ap.add_argument("--P_ft", type=int, default=300)
    ap.add_argument("--n_eval", type=int, default=150); ap.add_argument("--p_align", type=float, default=0.75)
    ap.add_argument("--eta", type=float, default=0.5); ap.add_argument("--pre_steps", type=int, default=3000)
    ap.add_argument("--ft_tau", type=float, default=100.0); ap.add_argument("--max_ft_steps", type=int, default=6000)
    ap.add_argument("--ft", choices=("disobey", "plain"), default="disobey")
    ap.add_argument("--outdir", default=os.path.join(ROOT, "results", "icl")); ap.add_argument("--quiet", action="store_true")
    run(ap.parse_args())
