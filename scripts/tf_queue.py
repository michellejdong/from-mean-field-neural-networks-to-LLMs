"""Resumable queue for the transformer experiments (finished runs are skipped).

    python scripts/tf_queue.py --set opt1 --workers 2 --minutes 120
    python scripts/tf_queue.py --set opt1 --status
"""
from __future__ import annotations

import argparse, json, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, ".."); PY = sys.executable


def A(g, r, s, ro=False, H=128):
    name = f"tfA_g{g}_r{r}_ff{int(ro)}_H{H}_s{s}"
    cmd = [PY, os.path.join(HERE, "tf_spillover.py"), "--gamma", str(g), "--r", str(r), "--seed", str(s), "--H", str(H),
           "--quiet", "--outdir", os.path.join(ROOT, "results", "tf_A")] + (["--readout_only"] if ro else [])
    return name, os.path.join(ROOT, "results", "tf_A", name + ".json"), cmd


def B(p, f, n, g, s=0, H=256, tau=3000):
    name = f"tfB_p{p}_f{f}_n{n}_g{g}_H{H}_s{s}"
    cmd = [PY, os.path.join(HERE, "tf_grokking.py"), "--p", str(p), "--frac", str(f), "--noise", str(n), "--gamma", str(g),
           "--seed", str(s), "--H", str(H), "--tau_max", str(tau), "--quiet", "--outdir", os.path.join(ROOT, "results", "tf_B")]
    return name, os.path.join(ROOT, "results", "tf_B", name + ".json"), cmd


def C3(p, f, g, s=0):
    name = f"tf3_p{p}_f{f}_g{g}_n64_s{s}"
    cmd = [PY, os.path.join(HERE, "tf3_grokking.py"), "--p", str(p), "--frac", str(f), "--gamma", str(g), "--seed", str(s),
           "--tau_max", "30000", "--max_steps", "20000", "--quiet", "--outdir", os.path.join(ROOT, "results", "tf3_B")]
    return name, os.path.join(ROOT, "results", "tf3_B", name + ".json"), cmd


def opt1():
    J = []
    for g in (0.01, 1.0, 0.1, 0.3, 3.0):      # Part A: leakage vs gamma and r (seed 0 first)
        for r in (0.0, 2.0, 4.0, 6.0):
            J.append(A(g, r, 0))
    for f in (0.7, 0.8):                       # Part B: grokking vs gamma (clean sequences)
        for g in (0.25, 0.5, 1.0, 2.0, 4.0):
            J.append(B(23, f, 0, g))
    for g in (0.3, 1.0):                       # readout-only fine-tuning
        for r in (2.0, 4.0):
            J.append(A(g, r, 0, ro=True))
    for g in (0.1, 0.3, 1.0, 3.0, 10.0):       # Option 3: tiny standard transformer, grokking vs gamma
        J.append(C3(23, 0.7, g))
    for f in (0.6, 0.9):                       # more data fractions
        for g in (0.25, 0.5, 1.0, 2.0, 4.0):
            J.append(B(23, f, 0, g))
    for g in (0.01, 1.0, 0.1, 0.3, 3.0):       # second seed for Part A
        for r in (0.0, 2.0, 4.0, 6.0):
            J.append(A(g, r, 1))
    return J


def finished(job):
    name, path, _ = job
    try:
        with open(path) as stream:
            result = json.load(stream)
    except (OSError, ValueError):
        return False
    if name.startswith("tfB_") and not os.path.isfile(path[:-5] + "_weights.npz"):
        return False
    return isinstance(result, dict) and "config" in result and ("leakage" in result or "log" in result)


SETS = dict(opt1=opt1)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--set", default="opt1"); ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--minutes", type=float, default=120); ap.add_argument("--status", action="store_true")
    a = ap.parse_args(); J = SETS[a.set]()
    todo = [j for j in J if not finished(j)]
    print(f"status: {len(J) - len(todo)} done, {len(todo)} pending", flush=True)
    if a.status:
        sys.exit()
    t_end = time.time() + 60 * a.minutes

    def work(j):
        if time.time() > t_end or finished(j):
            return
        print(f"[{time.strftime('%H:%M:%S')}] start {j[0]}", flush=True)
        r = subprocess.run(j[2], capture_output=True, text=True)
        if r.returncode:
            print(f"FAILED {j[0]}: {r.stderr[-400:]}", flush=True)
            return j[0]
    with ThreadPoolExecutor(a.workers) as ex:
        failed = [name for name in ex.map(work, todo) if name]
    if failed:
        raise SystemExit("Failed jobs: " + ", ".join(failed))
    print(f"[{time.strftime('%H:%M:%S')}] block done", flush=True)
