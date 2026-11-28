"""Resumable job queue for unattended runs.

Each call runs pending jobs (in priority order) on --workers processes for at most --minutes, then stops
launching; running jobs get --grace minutes to finish before being terminated. Grokking long runs
checkpoint every 2 minutes and are resumed on the next call; spillover runs (about 1 minute) restart.

    python scripts/night_queue.py --minutes 45 --workers 2
    python scripts/night_queue.py --status
"""
from __future__ import annotations

import argparse, json, os, subprocess, sys, time
from zipfile import BadZipFile, ZipFile
from itertools import product

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, "..")
sys.path.insert(0, HERE)
from run_spillover import spill_tag  # noqa: E402

PY = sys.executable
ENV = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")


def spill(outdir, gamma, r, seed, N=512, n_pre=500, n_mix=0, freeze_first=False, wd=0.0, entangled=False,
          K=4, disp_scale=1.0):
    tag = spill_tag(gamma, r, n_mix, freeze_first, N, seed, wd, entangled, K, disp_scale)
    out = os.path.join(ROOT, outdir, tag + ".json")
    cmd = [PY, os.path.join(HERE, "run_spillover.py"), "--gamma", str(gamma), "--r", str(r), "--seed", str(seed),
           "--N", str(N), "--n_pre", str(n_pre), "--n_mix", str(n_mix), "--wd", str(wd), "--K", str(K),
           "--disp_scale", str(disp_scale), "--outdir", os.path.join(ROOT, outdir)]
    if freeze_first: cmd.append("--freeze_first")
    if entangled: cmd.append("--entangled")
    return dict(name=tag, kind="spill", out=out, cmd=cmd)


def grok(outdir, p, frac, gamma, tau_max, seed=0, resume_from=None, no_stop=False, stop_factor=None):
    name = f"grok_p{p}_f{frac}_g{gamma}_wd0.0_N512_s{seed}_long"
    out = os.path.join(ROOT, outdir, name + ".json")
    base = [PY, os.path.join(HERE, "run_grokking_long.py"), "--tau_max", str(tau_max), "--save_every_s", "120",
            "--outdir", os.path.join(ROOT, outdir)]
    if no_stop: base.append("--no_stop")
    if stop_factor: base += ["--stop_factor", str(stop_factor)]
    fresh = base + ["--p", str(p), "--frac", str(frac), "--gamma", str(gamma), "--seed", str(seed)]
    return dict(name=name, kind="grok", out=out, fresh=fresh, base=base, tau_max=tau_max, stop_factor=stop_factor,
                resume_from=resume_from and os.path.join(ROOT, resume_from))


MAP_ALPHAS = (0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95)
MAP_GAMMAS = (0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0)


def _map_job(fr, g):
    src = None
    for d in ("B_phase", "B_boundary", "long"):
        f = f"results/{d}/grok_p59_f{fr}_g{g}_wd0.0_N512_s0_long.json"
        if os.path.exists(os.path.join(ROOT, f)):
            src = f
    return grok("results/B_map", 59, fr, g, 1e4, resume_from=src, no_stop=True, stop_factor=3)


A_GAMMAS_EXTRA = (0.03, 0.05, 0.2, 0.5, 0.75, 1.5, 2.0, 5.0, 10.0)


def jobs():
    """Original overnight grids and the low-data extensions in the lab notebook."""
    runs = []
    distances = (0.0, 1.0, 2.0, 3.0, 4.0, 6.0)
    for seed, g, r in product(range(3), (0.01, 0.1, 0.3, 1.0, 3.0), distances):
        runs.append(spill("results/A_sweep", g, r, seed))
    for seed, g, r in product(range(2), (0.01, 0.3, 1.0, 3.0), (2.0, 4.0)):
        for condition in (dict(wd=0.001), dict(wd=0.01), dict(K=8), dict(n_mix=20)):
            runs.append(spill("results/A_restore", g, r, seed, **condition))
        runs.append(spill("results/A_entangled_big", g, r, seed, N=1024, n_pre=2000, entangled=True))
    for seed, g, r in product(range(2), (0.01, 0.3, 1.0, 3.0), (1.0, 2.0, 4.0)):
        runs.append(spill("results/A_restore", g, r, seed, entangled=True))
    for seed, g in product(range(2), (0.3, 1.0, 3.0)):
        for r in distances:
            runs.append(spill("results/A_restore", g, r, seed, freeze_first=True))
        for width in (256, 1024, 2048):
            runs.append(spill("results/A_width", g, 2.0, seed, N=width))
    for frac, g in product((0.45, 0.5, 0.55, 0.6, 0.7), (0.75, 1.0, 1.5, 2.0, 3.0, 5.0)):
        for seed in (range(1) if frac == 0.55 else range(2)):
            runs.append(grok("results/B_phase", 59, frac, g, 5000, seed))
    for frac, g, budget in ((0.45, 1.0, 50000), (0.45, 1.5, 50000), (0.45, 2.0, 50000),
                            (0.45, 3.0, 30000), (0.5, 0.75, 100000)):
        source = f"results/B_phase/grok_p59_f{frac}_g{g}_wd0.0_N512_s0_long.json"
        runs.append(grok("results/B_boundary", 59, frac, g, budget, resume_from=source))
    for g in (0.5, 1.0, 2.0, 3.0, 5.0):
        runs.append(grok("results/long", 59, 0.4, g, 300000 if g == 1.0 else 100000))
    return runs


def agamma_jobs():
    """Part A: many more richness values (adds to results/A_sweep; the original grid was 0.01, 0.1, 0.3, 1, 3)."""
    J = []
    for seed in (0, 1, 2):
        for g in A_GAMMAS_EXTRA:
            for r in (0.0, 1.0, 2.0, 3.0, 4.0, 6.0):
                J.append(spill("results/A_sweep", g, r, seed))
    return J


def map_jobs():
    """(alpha, gamma) grid for the grokking boundary, budget tau = 1e4, stop at 3x the grokking time.
    Cells with alpha < 0.5 and gamma < 0.5 are skipped: they lie below the boundary found at gamma = 0.5."""
    J = []
    for fr in (0.5, 0.45, 0.55, 0.4, 0.6, 0.35, 0.7, 0.3, 0.8, 0.9):           # first map (done)
        for g in (0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0):
            J.append(_map_job(fr, g))
    for fr in (0.65, 0.75, 0.85, 0.95):                                          # new rows
        for g in (0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0):
            J.append(_map_job(fr, g))
    for g in (0.3, 0.2):                                                         # small gamma, alpha >= 0.5
        for fr in (0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65, 0.6, 0.55, 0.5):
            J.append(_map_job(fr, g))
    for g in (3.0, 1.0, 0.3, 0.1):                                               # alpha = 1 control (no test set)
        J.append(grok("results/B_alpha1", 59, 1.0, g, 1e4, no_stop=True))
    for fr in (0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65, 0.6, 0.55, 0.5):           # gamma = 0.1 last
        J.append(_map_job(fr, 0.1))
    return J


def state(j):
    path = j["out"]
    suffix = "_neurons.npz" if j["kind"] == "spill" else "_weights.npz"
    weights = os.path.splitext(path)[0] + suffix
    if not os.path.isfile(weights):
        return "pending"
    try:
        with open(path) as stream:
            data = json.load(stream)
        if j["kind"] == "spill":
            return "done" if "leakage" in data and "lazy_leakage" in data else "pending"
        tau = data["log"]["tau"][-1]
        cfg = data["config"]
    except (OSError, ValueError, KeyError, IndexError, TypeError):
        if j["kind"] == "grok":
            try:
                with ZipFile(weights) as archive:
                    if "record.npy" in archive.namelist():
                        return "partial"
            except (OSError, BadZipFile):
                pass
        return "pending"
    if tau >= j["tau_max"]:
        return "done"
    if cfg.get("finished") and cfg.get("tau_max", 0) >= j["tau_max"]:
        return "done"
    return "partial"


def command(j):
    if j["kind"] == "spill":
        return j["cmd"]
    if state(j) == "partial":
        return j["base"] + ["--resume", j["out"]]
    src = j["resume_from"]
    if src and os.path.isfile(src) and os.path.isfile(os.path.splitext(src)[0] + "_weights.npz"):
        return j["base"] + ["--resume", src]
    return j["fresh"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=45)
    ap.add_argument("--grace", type=float, default=4)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--set", default="night", choices=["night", "map", "agamma"])
    a = ap.parse_args()
    J = map_jobs() if a.set == "map" else agamma_jobs() if a.set == "agamma" else jobs()
    counts = {}
    for j in J:
        status = state(j)
        counts[status] = counts.get(status, 0) + 1
    print("status:", counts, flush=True)
    if a.status:
        return
    logdir = os.path.join(ROOT, "results", "logs"); os.makedirs(logdir, exist_ok=True)
    t0 = time.time(); stop_at = t0 + 60 * a.minutes; kill_at = stop_at + 60 * a.grace
    todo = [j for j in J if state(j) != "done"]
    running, failures = [], []
    while todo or running:
        active = []
        for j, p in running:
            code = p.poll()
            if code is None:
                active.append((j, p))
            elif code:
                failures.append(j["name"])
        running = active
        while todo and len(running) < a.workers and time.time() < stop_at:
            j = todo.pop(0)
            os.makedirs(os.path.dirname(j["out"]), exist_ok=True)
            with open(os.path.join(logdir, j["name"] + ".log"), "a") as lf:
                p = subprocess.Popen(command(j), stdout=lf, stderr=subprocess.STDOUT, env=ENV, cwd=ROOT)
            running.append((j, p))
            print(f"[{time.strftime('%H:%M:%S')}] start {j['name']}", flush=True)
        if time.time() >= stop_at and not running:
            break
        if time.time() >= kill_at:
            for j, p in running:
                p.terminate(); print(f"terminated {j['name']} (resumes next call)", flush=True)
            break
        if time.time() >= stop_at:
            todo = []
        time.sleep(5)
    counts = {}
    for j in J:
        status = state(j)
        counts[status] = counts.get(status, 0) + 1
    print(f"[{time.strftime('%H:%M:%S')}] end of block; status: {counts}", flush=True)
    if failures:
        raise SystemExit("Failed jobs: " + ", ".join(failures))


if __name__ == "__main__":
    main()
