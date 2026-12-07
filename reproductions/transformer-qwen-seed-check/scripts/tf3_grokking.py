"""Option 3: grokking in a standard one-layer transformer with the richness dial gamma.

    python scripts/tf3_grokking.py --p 23 --frac 0.7 --gamma 1 --tau_max 3000

Same data and splits as scripts/tf_grokking.py (sequences [a, b, =]), MSE on one-hot targets, full-batch gradient
descent with learning rate eta*gamma^2 on the centred output (net - net_0)/(gamma*scale), with an exact per-class
output bias (see mfsafety/tiny_transformer.py).
"""
from __future__ import annotations

import argparse, json, os, sys, time
import numpy as np

ROOT = os.path.join(os.path.dirname(__file__), ".."); sys.path.insert(0, ROOT)
from mfsafety.tiny_transformer import TinyTransformer
from mfsafety.seq_tasks import modular_addition_seq


def ipr_cols(W, p):
    P = np.abs(np.fft.fft(W[:p].T, axis=1)) ** 2
    P = P[:, 1:]; tot = P.sum(1) + 1e-12
    return float(np.sum((P ** 2).sum(1) / tot ** 2 * tot) / np.sum(tot))


def tag(a):
    return (f"tf3_p{a.p}_f{a.frac}_g{a.gamma}_n{a.n}_s{a.seed}" + ("_zr" if a.zero_readout else "")
            + (f"_wd{a.wd0:g}" if a.wd0 > 0 else ""))


def run(a):
    D = modular_addition_seq(a.p, a.frac, n_noise=0, seed=a.seed); V = D["V"]
    ttr = D["Xtr"][:, :, :V].argmax(-1); tte = D["Xte"][:, :, :V].argmax(-1)
    Ytr = D["Ytr"].astype(np.float32)
    m = TinyTransformer(V, D["T"], a.p, n=a.n, H=a.heads, m=4 * a.n, gamma=a.gamma, seed=a.seed,
                        zero_readout=a.zero_readout)
    lam = m.calibrate(ttr)
    m.remember_init("train", ttr); m.remember_init("test", tte)
    E0 = m.p["W_E"].copy()          # the Fourier IPR is measured on the learned change of the embeddings
    eta = a.eta0; tau, step = 0.0, 0; best = np.inf; ck = (m.params(), 0.0, 0); t90 = None
    log = {k: [] for k in ("tau", "eta", "loss", "acc_tr", "acc_te", "ipr", "ipr_dE", "attn_ab", "wall")}
    next_log, t0 = 0.0, time.time()
    while tau < a.tau_max:
        if tau >= next_log:
            Ftr = m.predict(ttr, "train"); Fte = m.predict(tte, "test")
            al = m._net(tte[:256])[1]["al"]
            vals = dict(tau=tau, eta=eta, loss=float(0.5 * np.sum((Ftr - Ytr) ** 2) / len(ttr)),
                        acc_tr=float((Ftr.argmax(1) == D["ytr"]).mean()), acc_te=float((Fte.argmax(1) == D["yte"]).mean()),
                        ipr=ipr_cols(m.p["W_E"], a.p), ipr_dE=ipr_cols(m.p["W_E"] - E0 + 1e-9, a.p), attn_ab=float(al[:, :2].sum(1).mean()), wall=time.time() - t0)
            for k, v in vals.items():
                log[k].append(v)
            if t90 is None and vals["acc_te"] >= 0.9:
                t90 = tau
            next_log = max(next_log * 10 ** (1 / 25), tau + eta, 0.2)
            if not a.quiet and len(log["tau"]) % 10 == 0:
                print(f"tau {tau:9.1f} eta {eta:.4f} loss {vals['loss']:.4f} tr {vals['acc_tr']:.3f} te {vals['acc_te']:.3f} "
                      f"ipr {vals['ipr']:.3f}", flush=True)
            if (t90 is not None and tau >= a.stop_factor * max(t90, 1.0)) or vals["loss"] < 1e-7 or step >= a.max_steps:
                break
        loss = m.step(ttr, Ytr, eta, weight_decay=a.wd0 / a.gamma ** 2)   # shrink factor eta*wd0 per step
        if not np.isfinite(loss) or loss > max(20 * best, 0.05):
            m.set_params(ck[0]); tau, step = ck[1], ck[2]; eta *= 0.5; continue
        best = min(best, loss); tau += eta; step += 1
        if step % 500 == 0:
            ck = (m.params(), tau, step)
        if step % 1000 == 0:
            eta = min(a.eta_max, eta * 1.25)
    final_train = m.predict(ttr, "train")
    final_test = m.predict(tte, "test")
    terminal = dict(tau=tau, step=step, acc_tr=float((final_train.argmax(1) == D["ytr"]).mean()),
                    acc_te=float((final_test.argmax(1) == D["yte"]).mean()),
                    loss=float(0.5 * np.sum((final_train - Ytr) ** 2) / len(ttr)))
    out = dict(config=vars(a), log=log, t90=t90, steps=step, terminal=terminal)
    os.makedirs(a.outdir, exist_ok=True)
    json.dump(out, open(os.path.join(a.outdir, tag(a) + ".json"), "w"))
    np.savez_compressed(os.path.join(a.outdir, tag(a) + "_weights.npz"), E0=E0, class_bias=m.bias, scaling=m.scale, **m.params())
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--p", type=int, default=23); ap.add_argument("--frac", type=float, default=0.7)
    ap.add_argument("--gamma", type=float, default=1.0); ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--heads", type=int, default=4); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tau_max", type=float, default=3000); ap.add_argument("--eta0", type=float, default=0.4)
    ap.add_argument("--eta_max", type=float, default=1.0); ap.add_argument("--stop_factor", type=float, default=3.0)
    ap.add_argument("--max_steps", type=int, default=40000)
    ap.add_argument("--wd0", type=float, default=0.0, help="weight decay per unit tau (gamma-independent)")
    ap.add_argument("--zero_readout", action="store_true", help="W_U = 0 at init: the dial without centring")
    ap.add_argument("--outdir", default=os.path.join(ROOT, "results", "tf3_B")); ap.add_argument("--quiet", action="store_true")
    run(ap.parse_args())
