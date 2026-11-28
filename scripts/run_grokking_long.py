"""Part B, long runs: train (or resume) a grokking run out to a target function-time tau_max.

Faster than run_grokking.py for long horizons:
  * one-hot inputs handled by gathers and a sparse matrix (no dense 2p-wide matmuls);
  * adaptive step size: starts at eta0 (= 0.4/gamma for gamma > 1), grows by 25% every
    `check_every` steps while the loss keeps falling, capped at eta_max = 0.4 (the stability
    limit set by the kernel's top eigenvalue); on any blow-up it restores the last checkpoint
    and halves the step. Time is always tracked exactly as tau = sum of the steps eta_t.
  * log-spaced logging (`per_decade` points per decade of tau).

Examples:
    # fresh run to tau = 1e5
    python scripts/run_grokking_long.py --p 59 --frac 0.5 --gamma 0.5 --tau_max 1e5
    # resume an earlier run (json + _weights.npz) and continue to tau = 1e6
    python scripts/run_grokking_long.py --resume results/long/grok_p59_f0.5_g1.0_wd0.0_N512_s0_long.json --tau_max 1e6
"""
from __future__ import annotations

import argparse, json, os, sys, time
import numpy as np
import scipy.sparse as sp

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from mfsafety.model import MeanFieldMLP
from mfsafety.tasks import modular_addition
from mfsafety.metrics import accuracy, fourier_ipr, kernel_target_alignment

LOG_KEYS = ("step", "tau", "eta", "loss_tr", "loss_te", "acc_tr", "acc_te", "ipr", "w_norm", "a_norm", "kta", "vK")


class OneHotData:
    def __init__(self, data, p):
        n = lambda k: data[k]
        self.p = p
        self.a_tr = np.argmax(n("Xtr")[:, :p], 1); self.b_tr = np.argmax(n("Xtr")[:, p:], 1)
        self.a_te = np.argmax(n("Xte")[:, :p], 1); self.b_te = np.argmax(n("Xte")[:, p:], 1)
        self.Ytr = n("Ytr").astype(np.float32); self.Yte = n("Yte").astype(np.float32)
        self.ctr, self.cte = data["ctr"], data["cte"]
        P = len(self.a_tr)
        rows = np.r_[np.arange(P), np.arange(P)]; cols = np.r_[self.a_tr, p + self.b_tr]
        self.XsT = sp.csr_matrix((np.ones(2 * P, np.float32), (cols, rows)), shape=(2 * p, P))


def preact(m, a, b, p):
    WT = np.ascontiguousarray(m.W.T)                       # (2p, N)
    return WT[a] + WT[p + b]                               # (P, N)


def forward(m, a, b, p):
    H = preact(m, a, b, p)
    return (H * H) @ m.A / (m.gamma * m.N)


def step(m, D, eta, wd):
    p, P = D.p, len(D.a_tr)
    H = preact(m, D.a_tr, D.b_tr, p)
    S = H * H
    F = S @ m.A / (m.gamma * m.N)
    R = (F - D.Ytr) / P
    gA = S.T @ R
    G = (R @ m.A.T) * (2.0 * H)
    gW = (D.XsT @ G).T                                     # (N, 2p)
    speed = eta * m.gamma
    m.A -= speed * (gA + wd * m.A)
    m.W -= speed * (gW + wd * m.W)
    return 0.5 * float(np.sum((F - D.Ytr) ** 2)) / P


def kernel_on(m, D, idx):
    """Output-trace tangent kernel on a fixed probe set of test pairs."""
    p = D.p
    Xk = np.zeros((len(idx), 2 * p), np.float32)
    Xk[np.arange(len(idx)), D.a_te[idx]] = 1; Xk[np.arange(len(idx)), p + D.b_te[idx]] = 1
    return m.ntk(Xk, Xk).astype(np.float64)


def run(p=59, frac=0.5, gamma=1.0, tau_max=1e5, seed=0, N=512, wd=0.0, eta_max=0.4,
        per_decade=40, check_every=2000, resume=None, outdir="results/long", quiet=False,
        stop_when_saturated=True, save_every_s=300, stop_factor=None):
    if check_every < 1 or per_decade < 1 or eta_max <= 0 or tau_max < 0:
        raise ValueError("invalid logging interval, step size, or time budget")
    if resume:
        resume = os.fspath(resume)
        with np.load(os.path.splitext(resume)[0] + "_weights.npz", allow_pickle=False) as saved:
            # New checkpoints bundle the log with its exact weights. The JSON is a readable copy.
            if "record" in saved:
                old = json.loads(saved["record"].item())
            else:
                with open(resume) as stream:
                    old = json.load(stream)
            W, A = saved["W"], saved["A"]
            fixed_step = int(saved["step"]) if "step" in saved else None
        c = old["config"]
        p, frac, gamma, seed, N, wd = c["p"], c["frac"], c["gamma"], c["seed"], c["N"], c.get("wd", 0.0)
        hist = old["log"]
        log = {k: list(hist.get(k, [])) for k in LOG_KEYS}
        n_old = len(log["step"])
        if "kta_step" in hist:
            sparse_kta = dict(zip(hist["kta_step"], hist["kta"]))
            log["kta"] = [sparse_kta.get(s) for s in log["step"]]
        for k in LOG_KEYS:
            if len(log[k]) != n_old:
                log[k] = [c["eta"] if k == "eta" else None] * n_old
    data = modular_addition(p, frac, seed=seed)
    D = OneHotData(data, p)
    m = MeanFieldMLP(2 * p, N, p, gamma, act="quad", seed=seed, dtype=np.float32)
    eta = 0.4 / gamma if gamma > 1 else 0.4
    eta = min(eta, eta_max)
    step0, tau = 0, 0.0
    if resume:
        m.W, m.A = W.astype(np.float32), A.astype(np.float32)
        step0, tau = int(log["step"][-1]), float(log["tau"][-1])
        if "steps" in c:
            # The original fixed-step loop took one extra update at the requested step budget.
            actual_step = c.get("checkpoint_step", c["steps"] + 1 if step0 == c["steps"] else step0)
            if fixed_step is not None and fixed_step != actual_step:
                raise ValueError("fixed-step weights and log describe different checkpoints")
            step0, tau = actual_step, actual_step * c["eta"]
        eta = min(float(c.get("eta_last", log["eta"][-1])), eta_max)
    else:
        log = {k: [] for k in LOG_KEYS}
    rng = np.random.default_rng(seed + 1)
    has_test = len(D.a_te) > 0
    if not has_test:                                         # alpha = 1: no unseen pairs; probe the kernel on train pairs
        D.a_te, D.b_te, D.Yte = D.a_tr, D.b_tr, D.Ytr
    kidx = rng.choice(len(D.a_te), min(300, len(D.a_te)), replace=False)
    ratio = 10 ** (1.0 / per_decade)
    next_log = max(tau * ratio, 1.0) if tau > 0 else 0.0

    kprev = {"K": None, "tau": 0.0}

    def record(s):
        if log["step"] and log["step"][-1] == s:
            return
        Ftr, Fte = forward(m, D.a_tr, D.b_tr, p), forward(m, D.a_te, D.b_te, p)
        log["step"].append(int(s)); log["tau"].append(float(tau)); log["eta"].append(float(eta))
        log["loss_tr"].append(float(0.5 * np.mean(np.sum((Ftr - D.Ytr) ** 2, 1))))
        log["loss_te"].append(float(0.5 * np.mean(np.sum((Fte - D.Yte) ** 2, 1))) if has_test else None)
        log["acc_tr"].append(accuracy(Ftr, D.ctr)); log["acc_te"].append(accuracy(Fte, D.cte) if has_test else None)
        log["ipr"].append(fourier_ipr(m.W, p))
        log["w_norm"].append(float(np.mean(np.sum(m.W ** 2, 1))))
        log["a_norm"].append(float(np.mean(np.sum(m.A ** 2, 1))))
        K = kernel_on(m, D, kidx)
        log["kta"].append(kernel_target_alignment(K, D.Yte[kidx].astype(np.float64)))
        # kernel speed: relative change of K per unit function-time since the previous log
        if kprev["K"] is not None and tau > kprev["tau"]:
            log["vK"].append(float(np.linalg.norm(K - kprev["K"]) / (np.linalg.norm(kprev["K"]) * (tau - kprev["tau"]))))
        else:
            log["vK"].append(None)
        kprev["K"], kprev["tau"] = K, tau

    os.makedirs(outdir, exist_ok=True)
    fn = os.path.join(outdir, f"grok_p{p}_f{frac}_g{gamma}_wd{wd}_N{N}_s{seed}_long.json")

    def save(final=False):
        """Write log + weights; called every `save_every_s` seconds so a stopped run can be resumed."""
        cfg = dict(p=p, frac=frac, gamma=gamma, seed=seed, N=N, wd=wd, eta=log["eta"][0],
                   eta_last=eta, eta_max=eta_max, tau_max=tau_max, resumed_from=resume, finished=final)
        record_json = json.dumps(dict(config=cfg, log=log, runtime_s=time.time() - t0), allow_nan=False)
        weights = os.path.splitext(fn)[0] + "_weights.npz"
        with open(weights + ".tmp", "wb") as stream:
            np.savez_compressed(stream, W=m.W, A=m.A, record=record_json)
        os.replace(weights + ".tmp", weights)
        with open(fn + ".tmp", "w") as stream:
            stream.write(record_json)
        os.replace(fn + ".tmp", fn)
        return fn

    t0 = time.time(); s = step0; last_save = t0
    if resume and log["step"][-1] != step0:
        record(step0)
    elif resume:
        kprev = {"K": kernel_on(m, D, kidx), "tau": tau}
    ck_loss = np.inf
    sat_ref = None
    t90 = next((t for t, a in zip(log["tau"], log["acc_te"]) if a is not None and a >= 0.9), None)
    def checkpoint():
        return (m.W.copy(), m.A.copy(), tau, s, len(log["step"]), kprev.copy(), t90, sat_ref, next_log)

    ck = checkpoint()
    while tau < tau_max:
        if stop_factor and t90 is not None and tau >= stop_factor * t90:
            break
        if tau >= next_log:
            record(s); next_log = max(next_log * ratio, tau * ratio, tau + 1e-12)
            if not quiet and len(log["step"]) % per_decade == 0:
                print(f"[g={gamma} f={frac}] tau={tau:.3g} step={s} eta={eta:.3f} "
                      f"tr={log['acc_tr'][-1]:.3f} te={log['acc_te'][-1] if log['acc_te'][-1] is None else round(log['acc_te'][-1], 3)} ipr={log['ipr'][-1]:.3f} "
                      f"({time.time() - t0:.0f}s)", flush=True)
            if t90 is None and log["acc_te"][-1] is not None and log["acc_te"][-1] >= 0.9:
                t90 = tau
            # stop once fully generalized and the order parameter has stopped moving for a decade
            if stop_when_saturated and log["acc_te"][-1] is not None and log["acc_te"][-1] >= 0.999:
                if sat_ref is None:
                    sat_ref = (tau, log["ipr"][-1])
                elif tau >= 10 * sat_ref[0]:
                    if abs(log["ipr"][-1] - sat_ref[1]) < 0.01 * sat_ref[1]:
                        break
                    sat_ref = (tau, log["ipr"][-1])
        dt = min(eta, tau_max - tau)
        L = step(m, D, dt, wd)
        s += 1; tau += dt
        if (s - step0) % check_every == 0 or tau >= tau_max or not np.isfinite(L):
            if not np.isfinite(L) or not np.isfinite(m.A).all() or not np.isfinite(m.W).all() or L > 2.0 * ck_loss:
                m.W, m.A, tau, s = ck[0].copy(), ck[1].copy(), ck[2], ck[3]
                n_log_at_ck, previous, t90, sat_ref, next_log = ck[4:]
                kprev = previous.copy()
                for k in LOG_KEYS:
                    del log[k][n_log_at_ck:]
                eta *= 0.5
                if tau + eta == tau or eta < 1e-14:
                    raise FloatingPointError("no stable step size found")
                if not quiet:
                    print(f"  blow-up: restored tau={tau:.3g}, eta -> {eta:.3f}", flush=True)
                continue
            if L <= ck_loss:
                eta = min(eta * 1.25, eta_max)
            ck_loss = L
            if time.time() - last_save > save_every_s:
                record(s); save(); last_save = time.time()
            ck = checkpoint()
    record(s)
    fn = save(final=True)
    if not quiet:
        print(f"done {fn}: tau={tau:.3g} te={log['acc_te'][-1]} ({time.time() - t0:.0f}s)", flush=True)
    return fn


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--p", type=int, default=59)
    ap.add_argument("--frac", type=float, default=0.5)
    ap.add_argument("--gamma", type=float, default=1.0)
    ap.add_argument("--tau_max", type=float, default=1e5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--N", type=int, default=512)
    ap.add_argument("--wd", type=float, default=0.0)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--no_stop", action="store_true", help="keep going after test accuracy saturates")
    ap.add_argument("--outdir", default="results/long")
    ap.add_argument("--save_every_s", type=float, default=300)
    ap.add_argument("--stop_factor", type=float, default=None, help="stop at stop_factor x (tau at 90%% test accuracy)")
    a = ap.parse_args()
    run(a.p, a.frac, a.gamma, a.tau_max, a.seed, a.N, a.wd, resume=a.resume, outdir=a.outdir,
        stop_when_saturated=not a.no_stop, save_every_s=a.save_every_s, stop_factor=a.stop_factor)
