"""Run parameter sweeps in parallel (one process per core).

    python scripts/sweep.py spillover --workers 8          # Part A grid
    python scripts/sweep.py grokking  --workers 8          # Part B grid
    python scripts/sweep.py spillover --quick --workers 2  # small pilot grid

Already finished runs (results and companion weights present) are skipped, so a sweep can be resumed.
"""
from __future__ import annotations

import argparse, itertools, json, os, sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))


def spill_job(kw):
    import run_spillover
    tag = (f"spill_g{kw['gamma']}_r{kw['r']}_mix{kw.get('n_mix', 0)}_ff{int(kw.get('freeze_first', False))}"
           f"_N{kw['N']}_s{kw['seed']}.json")
    path = os.path.join(kw["outdir"], tag)
    if os.path.isfile(path):
        try:
            with open(path) as stream:
                result = json.load(stream)
        except (OSError, ValueError):
            result = {}
        # Legacy pilots saved only JSON, before neuron-level measurements were introduced.
        if "leakage" in result and ("neuron" not in result or os.path.isfile(path[:-5] + "_neurons.npz")):
            return tag + " (skipped)"
    out = run_spillover.run(quiet=True, **kw)
    return f"{tag}: leakage={out['leakage']:.3f} lazy={out['lazy_leakage']:.3f}"


def grok_job(kw):
    import run_grokking
    tag = f"grok_p{kw['p']}_f{kw['frac']}_g{kw['gamma']}_wd{kw['wd']}_N{kw['N']}_s{kw['seed']}.json"
    path = os.path.join(kw["outdir"], tag)
    if os.path.isfile(path) and os.path.isfile(path[:-5] + "_weights.npz"):
        return tag + " (skipped)"
    out = run_grokking.run(quiet=True, **kw)
    acc = out["log"]["acc_te"][-1]
    return f"{tag}: final test acc={acc:.3f}"


def spill_grid(quick, outdir):
    if quick:
        gammas, rs, seeds, N, n_pre = [0.01, 0.1, 0.3, 1.0, 3.0], [0.0, 1.0, 2.0, 4.0], [0], 512, 500
    else:
        gammas, rs, seeds, N, n_pre = [0.01, 0.03, 0.1, 0.3, 1.0, 2.0, 3.0], [0.0, 0.5, 1.0, 2.0, 3.0, 4.0, 6.0], [0, 1, 2], 1024, 1000
    jobs = [dict(gamma=g, r=r, seed=s, N=N, n_pre=n_pre, outdir=outdir)
            for g, r, s in itertools.product(gammas, rs, seeds)]
    # mitigation slice: mix aligned data from the other domains into fine-tuning
    if not quick:
        jobs += [dict(gamma=g, r=2.0, seed=s, N=N, n_pre=n_pre, n_mix=m, outdir=outdir)
                 for g, s, m in itertools.product([0.01, 0.3, 1.0, 3.0], seeds, [10, 30, 100])]
        jobs += [dict(gamma=g, r=2.0, seed=s, N=N, n_pre=n_pre, freeze_first=True, outdir=outdir)
                 for g, s in itertools.product([0.3, 1.0, 3.0], seeds)]
    return jobs


def grok_grid(quick, outdir):
    p = 59 if quick else 97
    gammas = [1.0, 2.0, 3.0] if quick else [0.5, 1.0, 1.5, 2.0, 3.0, 5.0]
    fracs = [0.4, 0.5] if quick else [0.3, 0.4, 0.5, 0.7]
    seeds = [0] if quick else [0, 1]
    steps = 20000 if quick else 60000
    jobs = [dict(p=p, frac=f, gamma=g, steps=steps, seed=s, N=512, wd=0.0, outdir=outdir)
            for g, f, s in itertools.product(gammas, fracs, seeds)]
    if not quick:
        jobs += [dict(p=p, frac=0.4, gamma=g, steps=steps, seed=0, N=512, wd=wd, outdir=outdir)
                 for g, wd in itertools.product(gammas, [1e-4, 1e-3])]
        jobs += [dict(p=p, frac=0.4, gamma=g, steps=steps, seed=0, N=2048, wd=0.0, outdir=outdir)
                 for g in [1.0, 3.0]]
    return jobs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("which", choices=["spillover", "grokking"])
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--outdir", default=None)
    a = ap.parse_args()
    outdir = a.outdir or os.path.join(HERE, "..", "results", ("quick_" if a.quick else "") + a.which)
    os.makedirs(outdir, exist_ok=True)
    if a.which == "spillover":
        jobs, fn = spill_grid(a.quick, outdir), spill_job
    else:
        jobs, fn = grok_grid(a.quick, outdir), grok_job
    print(f"{len(jobs)} runs on {a.workers} workers -> {outdir}", flush=True)
    with Pool(a.workers) as pool:
        for i, msg in enumerate(pool.imap_unordered(fn, jobs), 1):
            print(f"[{i}/{len(jobs)}] {msg}", flush=True)
