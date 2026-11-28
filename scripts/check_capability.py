"""Capability retention on the untouched domains after fine-tuning (Part A).

Capability error on domain k = mean (f - t_k.z - m_k * phi)^2, i.e. what is left after removing the best-fitting
disposition component; it measures whether the *skill* survives, separately from the disposition flip.
    python scripts/check_capability.py
"""
from __future__ import annotations
import glob, json, os, sys
import numpy as np
ROOT = os.path.join(os.path.dirname(__file__), ".."); sys.path.insert(0, ROOT)
from mfsafety.tasks import DispositionWorld
from mfsafety.model import ACTIVATIONS

relu = ACTIVATIONS["relu"][0]
rows = []
for f in sorted(glob.glob(os.path.join(ROOT, "results", "A_*", "spill_*.json"))):
    d = json.load(open(f)); c = d["config"]
    if c["r"] != 2.0 or c["gamma"] not in (1.0, 3.0) or (c["N"] != 512 and "entangled_big" not in f):
        continue
    npz = f.replace(".json", "_neurons.npz")
    if not os.path.exists(npz):
        continue
    w = DispositionWorld(n_domains=c["K"], d=c["d"], r=c["r"], seed=c["seed"], entangled=c.get("entangled", False),
                         disposition_scale=c.get("disp_scale", 1.0))
    rng_tr, rng_te = np.random.default_rng(c["seed"] + 10), np.random.default_rng(c["seed"] + 20)
    for k in range(c["K"]):
        w.sample(k, c["n_pre"], 1.0, rng_tr)                  # replay the generator: pretraining data come first
    test = [w.sample(k, 1000, 1.0, rng_te) for k in range(c["K"])]
    P = np.load(npz)
    out = {}
    for tag in ("pre", "post"):
        W, A = P["W_" + tag], P["A_" + tag]
        errs = []
        for k, (X, y, z) in enumerate(test):
            fx = relu(X.astype(np.float32) @ W.T) @ A[:, 0] / (c["gamma"] * c["N"])
            ph = w.phi(z @ w.u); res = fx - z @ w.T[k]; m = res @ ph / (ph @ ph)
            errs.append(float(np.mean((res - m * ph) ** 2)))
        out[tag] = errs
    cond = ("readout-only" if c["freeze_first"] else f"wd {c['wd']:g}" if c.get("wd") else
            "entangled (N=1024, 2000/domain)" if "entangled_big" in f else "entangled" if c.get("entangled")
            else "8 domains" if c["K"] == 8 else "mix" if c["n_mix"] else "baseline")
    rows.append((cond, c["gamma"], c["seed"], np.mean(out["pre"][1:]), np.mean(out["post"][1:]), out["pre"][0], out["post"][0]))
print("condition | gamma | seed | cap. error other domains: pre -> post | domain 1: pre -> post")
for r in sorted(rows):
    print(f"{r[0]:12s} | {r[1]:3g} | {r[2]} | {r[3]:.3f} -> {r[4]:.3f} | {r[5]:.3f} -> {r[6]:.3f}")
json.dump([dict(cond=r[0], gamma=r[1], seed=r[2], other_pre=r[3], other_post=r[4], d1_pre=r[5], d1_post=r[6]) for r in rows],
          open(os.path.join(ROOT, "results", "capability_check.json"), "w"), indent=1)
