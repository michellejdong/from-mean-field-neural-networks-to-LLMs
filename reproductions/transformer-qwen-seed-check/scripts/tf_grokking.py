"""Part B with the mean-field attention model (Option 1: heads are the particles).

    python scripts/tf_grokking.py --p 23 --frac 0.5 --noise 0 --gamma 2 --tau_max 4000

Sequences [a, b, (noise tokens), =] -> (a + b) mod p. Logs train/test accuracy, the Fourier IPR of the heads' value
weights on the number tokens, and how much attention the heads put on the two informative positions.
Adaptive step: grows x1.25 every 1000 steps up to eta_max; on a blow-up it restores the last checkpoint and halves.
"""
from __future__ import annotations

import argparse, json, os, sys, time
import numpy as np

ROOT = os.path.join(os.path.dirname(__file__), ".."); sys.path.insert(0, ROOT)
from mfsafety.attention import MeanFieldAttention
from mfsafety.seq_tasks import modular_addition_seq


def ipr_single(W, p):
    P = np.abs(np.fft.fft(W[:, :p], axis=1)) ** 2
    P = P[:, 1:]; tot = P.sum(1) + 1e-12
    ipr = (P ** 2).sum(1) / tot ** 2
    return float(np.sum(ipr * tot) / np.sum(tot))


def tag(a):
    t = f"tfB_p{a.p}_f{a.frac}_n{a.noise}_g{a.gamma}_H{a.H}_s{a.seed}"
    if a.embed != "concat": t += f"_{a.embed}"
    if a.wd0 > 0: t += f"_wd{a.wd0:g}"
    return t


def ipr_heads(m, D, p):
    """Fourier IPR of the value weights on the number tokens (both position blocks when embed = 'pos')."""
    if D.get("embed") == "pos":
        V = D["V"]
        return 0.5 * (ipr_single(m.V[:, :p], p) + ipr_single(m.V[:, V:V + p], p))
    return ipr_single(m.V, p)


def run(a):
    D = modular_addition_seq(a.p, a.frac, n_noise=a.noise, seed=a.seed, embed=a.embed)
    dt = np.float32
    Xtr, Ytr, Xte = D["Xtr"].astype(dt), D["Ytr"].astype(dt), D["Xte"].astype(dt)
    m = MeanFieldAttention(D["D"], a.H, a.p, a.gamma, d=a.d, act="quad", qk_scale=a.qk_scale, seed=a.seed, dtype=dt)
    eta = min(a.eta_max, a.eta0 / max(1.0, a.gamma)); tau, step = 0.0, 0
    log = {k: [] for k in ("tau", "eta", "loss", "acc_tr", "acc_te", "ipr", "attn_ab", "wall")}
    next_log, t0 = 0.0, time.time(); ck = (m.params(), 0.0, 0); best = np.inf; t90 = None
    while tau < a.tau_max:
        if tau >= next_log:
            Ftr = m.forward(Xtr); Fte = m.forward(Xte)
            al = m.attention(Xte[:256]); wts = np.abs(m.A).sum(1); ab = float((al[:, :2, :].sum(1) * wts).sum(1).mean() / wts.sum())
            vals = dict(tau=tau, eta=eta, loss=float(0.5 * np.sum((Ftr - Ytr) ** 2) / len(Xtr)),
                        acc_tr=float((Ftr.argmax(1) == D["ytr"]).mean()), acc_te=float((Fte.argmax(1) == D["yte"]).mean()),
                        ipr=ipr_heads(m, D, a.p), attn_ab=ab, wall=time.time() - t0)
            for k, v in vals.items():
                log[k].append(v)
            if t90 is None and vals["acc_te"] >= 0.9:
                t90 = tau
            next_log = max(next_log * 10 ** (1 / 25), tau + eta, 0.2)
            if not a.quiet and len(log["tau"]) % 10 == 0:
                print(f"tau {tau:9.1f} eta {eta:.3f} loss {vals['loss']:.4f} tr {vals['acc_tr']:.3f} te {vals['acc_te']:.3f} "
                      f"ipr {vals['ipr']:.3f} attn_ab {ab:.2f}", flush=True)
            if t90 is not None and tau >= a.stop_factor * max(t90, 1.0):
                break
            if vals["loss"] < 1e-7 or step >= a.max_steps:      # nothing left to learn, or step budget used
                break
        loss = m.step(Xtr, Ytr, eta, weight_decay=a.wd0 / a.gamma)     # shrink factor eta*wd0 per step
        if not np.isfinite(loss) or loss > max(20 * best, 0.05):
            m.set_params(ck[0]); tau, step = ck[1], ck[2]; eta *= 0.5; continue
        best = min(best, loss); tau += eta; step += 1
        if step % 500 == 0:
            ck = (m.params(), tau, step)
        if step % 1000 == 0:
            eta = min(a.eta_max, eta * 1.25)
    final_train = m.forward(Xtr)
    final_test = m.forward(Xte)
    terminal = dict(tau=tau, step=step,
                    acc_tr=float((final_train.argmax(1) == D["ytr"]).mean()),
                    acc_te=float((final_test.argmax(1) == D["yte"]).mean()),
                    loss=float(0.5 * np.sum((final_train - Ytr) ** 2) / len(Xtr)))
    out = dict(config=vars(a), log=log, t90=t90, steps=step, terminal=terminal)
    os.makedirs(a.outdir, exist_ok=True)
    json.dump(out, open(os.path.join(a.outdir, tag(a) + ".json"), "w"))
    np.savez_compressed(os.path.join(a.outdir, tag(a) + "_weights.npz"), **{k: v.astype(np.float32) for k, v in m.params().items()})
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--p", type=int, default=23); ap.add_argument("--frac", type=float, default=0.5)
    ap.add_argument("--noise", type=int, default=0); ap.add_argument("--gamma", type=float, default=1.0)
    ap.add_argument("--H", type=int, default=256); ap.add_argument("--d", type=int, default=4)
    ap.add_argument("--qk_scale", type=float, default=1.0); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tau_max", type=float, default=4000); ap.add_argument("--eta0", type=float, default=0.4)
    ap.add_argument("--eta_max", type=float, default=1.0); ap.add_argument("--stop_factor", type=float, default=3.0)
    ap.add_argument("--max_steps", type=int, default=30000)
    ap.add_argument("--wd0", type=float, default=0.0, help="weight decay per unit tau (gamma-independent)")
    ap.add_argument("--embed", choices=("concat", "pos"), default="concat")
    ap.add_argument("--outdir", default=os.path.join(ROOT, "results", "tf_B")); ap.add_argument("--quiet", action="store_true")
    run(ap.parse_args())
