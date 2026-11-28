"""Part B: grokking modular addition in a mean-field two-layer network.

Example:
    python scripts/run_grokking.py --p 97 --frac 0.4 --gamma 1.0 --steps 20000 --seed 0
Writes results/grok_p{p}_f{frac}_g{gamma}_wd{wd}_N{N}_s{seed}.json
"""
from __future__ import annotations

import argparse, json, os, sys, time
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from mfsafety.model import MeanFieldMLP
from mfsafety.tasks import modular_addition
from mfsafety.metrics import accuracy, fourier_ipr, kernel_target_alignment


def run(p, frac, gamma, steps, seed=0, N=512, eta=0.4, wd=0.0, log_every=50,
        kta_every=500, kta_n=300, stop_after_grok=2000, outdir="results", quiet=False):
    # Large gamma moves the kernel fast; shrink the step so the Euler scheme stays stable.
    # Time is logged in function-time units  tau = eta * step, comparable across gamma.
    if gamma > 1.0:
        eta = eta / gamma
    data = modular_addition(p, frac, seed=seed)
    f32 = np.float32
    Xtr, Ytr, Xte, Yte = (data[k].astype(f32) for k in ("Xtr", "Ytr", "Xte", "Yte"))
    m = MeanFieldMLP(2 * p, N, p, gamma, act="quad", seed=seed, dtype=f32)
    rng = np.random.default_rng(seed + 1)
    probe_X, probe_Y = (Xte, Yte) if len(Xte) else (Xtr, Ytr)
    kta_idx = rng.choice(len(probe_X), min(kta_n, len(probe_X)), replace=False)

    log = {k: [] for k in ("step", "loss_tr", "loss_te", "acc_tr", "acc_te", "ipr", "w_norm", "a_norm")}
    log.update(kta_step=[], kta=[])
    t_grok, t0 = None, time.time()
    for s in range(steps + 1):
        if s % log_every == 0 or s == steps:
            Ftr, Fte = m.forward(Xtr), m.forward(Xte)
            log["step"].append(s)
            log.setdefault("tau", []).append(eta * s)
            log["loss_tr"].append(float(0.5 * np.mean(np.sum((Ftr - Ytr) ** 2, 1))))
            log["loss_te"].append(float(0.5 * np.mean(np.sum((Fte - Yte) ** 2, 1))) if len(Xte) else None)
            log["acc_tr"].append(accuracy(Ftr, data["ctr"]))
            log["acc_te"].append(accuracy(Fte, data["cte"]) if len(Xte) else None)
            log["ipr"].append(fourier_ipr(m.W, p))
            log["w_norm"].append(float(np.mean(np.sum(m.W ** 2, 1))))
            log["a_norm"].append(float(np.mean(np.sum(m.A ** 2, 1))))
            if s % kta_every == 0:
                Xk = probe_X[kta_idx]
                K = m.ntk(Xk, Xk).astype(np.float64)
                log["kta_step"].append(s)
                log["kta"].append(kernel_target_alignment(K, probe_Y[kta_idx].astype(np.float64)))
            if not quiet and s % (log_every * 20) == 0:
                print(f"[g={gamma} f={frac}] step {s} tr={log['acc_tr'][-1]:.3f} "
                      f"te={log['acc_te'][-1]} ipr={log['ipr'][-1]:.3f} "
                      f"({time.time() - t0:.0f}s)", flush=True)
            if len(Xte) and t_grok is None and log["acc_te"][-1] >= 0.9:
                t_grok = s
            if t_grok is not None and s - t_grok >= stop_after_grok:
                break
        if s == steps:
            break
        L = m.step(Xtr, Ytr, eta, weight_decay=wd)
        if not np.isfinite(L):
            raise FloatingPointError(f"training diverged at step {s}")

    cfg = dict(p=p, frac=frac, gamma=gamma, steps=steps, checkpoint_step=s, seed=seed, N=N, eta=eta, wd=wd)
    out = dict(config=cfg, log=log, runtime_s=time.time() - t0)
    os.makedirs(outdir, exist_ok=True)
    fn = os.path.join(outdir, f"grok_p{p}_f{frac}_g{gamma}_wd{wd}_N{N}_s{seed}.json")
    with open(fn + ".weights.tmp", "wb") as fh:
        np.savez_compressed(fh, W=m.W, A=m.A, step=s)
    os.replace(fn + ".weights.tmp", fn.replace(".json", "_weights.npz"))
    with open(fn + ".tmp", "w") as fh:
        json.dump(out, fh, allow_nan=False)
    os.replace(fn + ".tmp", fn)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--p", type=int, default=97)
    ap.add_argument("--frac", type=float, default=0.4)
    ap.add_argument("--gamma", type=float, default=1.0)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--N", type=int, default=512)
    ap.add_argument("--eta", type=float, default=0.4)
    ap.add_argument("--wd", type=float, default=0.0)
    ap.add_argument("--log_every", type=int, default=50)
    ap.add_argument("--outdir", default="results")
    a = ap.parse_args()
    run(a.p, a.frac, a.gamma, a.steps, a.seed, a.N, a.eta, a.wd, a.log_every, outdir=a.outdir)
