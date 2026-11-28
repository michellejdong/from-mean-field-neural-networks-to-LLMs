"""Resumable job queue for unattended runs.

Each call runs pending jobs (in priority order) on --workers processes for at most --minutes, then stops
launching; running jobs get --grace minutes to finish before being terminated. Grokking long runs
checkpoint every 2 minutes and are resumed on the next call; spillover runs (about 1 minute) restart.

    python scripts/night_queue.py --minutes 45 --workers 2
    python scripts/night_queue.py --status
"""
from __future__ import annotations

import argparse, json, os, subprocess, sys, time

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
    if not os.path.exists(j["out"]):
        return "pending"
    if j["kind"] == "spill":
        return "done"
    try:
        d = json.load(open(j["out"]))
    except Exception:
        return "pending"
    tau = d["log"]["tau"][-1] if d["log"]["tau"] else 0
    if d["config"].get("finished") and tau >= 0.999 * j["tau_max"]:
        return "done"
    if d["config"].get("finished") and j.get("stop_factor"):
        return "done"
    if d["config"].get("finished") and d["config"].get("tau_max", 0) >= j["tau_max"]:
        return "done"                                         # stopped early after saturating
    return "partial"


def command(j):
    if j["kind"] == "spill":
        return j["cmd"]
    st = state(j)
    if st == "partial" or (st == "pending" and False):
        return j["base"] + ["--resume", j["out"]]
    if j["resume_from"] and st == "pending":
        return j["base"] + ["--resume", j["resume_from"]]
    if os.path.exists(j["out"]):                              # finished at a smaller tau_max: extend it
        return j["base"] + ["--resume", j["out"]]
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
        counts[state(j)] = counts.get(state(j), 0) + 1
    print("status:", counts, flush=True)
    if a.status:
        return
    logdir = os.path.join(ROOT, "results", "logs"); os.makedirs(logdir, exist_ok=True)
    t0 = time.time(); stop_at = t0 + 60 * a.minutes; kill_at = stop_at + 60 * a.grace
    todo = [j for j in J if state(j) != "done"]
    running = []
    while todo or running:
        running = [(j, p) for (j, p) in running if p.poll() is None]
        while todo and len(running) < a.workers and time.time() < stop_at:
            j = todo.pop(0)
            os.makedirs(os.path.dirname(j["out"]), exist_ok=True)
            lf = open(os.path.join(logdir, j["name"] + ".log"), "a")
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
        counts[state(j)] = counts.get(state(j), 0) + 1
    print(f"[{time.strftime('%H:%M:%S')}] end of block; status: {counts}", flush=True)


if __name__ == "__main__":
    main()
