"""Reproduce the active archived experiments using only their original input settings.

Run against a clean checkout of TRAINER_REV. Each invocation writes to an empty
shard directory. The long runs that began with fixed-step training reproduce that
prefix with the fixed trainer. Boundary extensions use freshly trained phase runs.
Map cells start independently and use the 10,000-unit classification budget.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
from collections import defaultdict
from types import SimpleNamespace

TRAINER_REV = "ac98ffd56664be5251adbb012d99f852680b1d8b"
FOLDERS = ("A_sweep", "A_restore", "A_width", "A_entangled_big", "quick_spillover",
           "quick_grokking", "pilot", "B_phase", "B_boundary", "long", "B_map",
           "B_alpha1", "tf_A", "tf_pilot")
SPILL_INPUTS = ("gamma", "r", "seed", "N", "K", "d", "n_pre", "n_ft", "n_mix",
                "n_test", "eta", "pre_steps", "ft_tau", "freeze_first", "wd",
                "entangled", "disp_scale")
ORDER = {"quick_grokking": 0, "B_phase": 1, "B_boundary": 2, "long": 3}
TF_DERIVED = {"outdir", "quiet", "eta_pre", "eta_ft", "ft_steps", "kernel_baseline", "capability_metric"}


def inputs(source):
    runs = {}
    for folder in FOLDERS:
        for path in sorted((source / "results" / folder).glob("*.json")):
            record = json.loads(path.read_bytes())
            cfg = record["config"]
            key = folder + "/" + path.name
            cost = max(1.0, record.get("runtime_s", 0))
            if folder == "long":
                observed = record["log"]["tau"][-1]
                cost = max(cost, 0.008 * record["log"]["step"][-1]) * max(1.0, cfg["tau_max"] / observed)
            if folder == "B_map" and cfg.get("resumed_from"):
                # Previous timing only covered the extension after the reused checkpoint.
                cost = max(cost, min(cfg["tau_max"], record["log"]["tau"][-1]) / 30)
            prefix = None
            if folder == "B_boundary":
                prefix = "B_phase/" + path.name
            elif folder == "long" and record["log"]["step"][:2] == [0, 50]:
                prefix = "quick_grokking/" + path.name.replace("_long.json", ".json")
            runs[key] = dict(key=key, cfg=cfg, cost=cost, prefix=prefix)
    for run in runs.values():
        if run["prefix"] and run["prefix"] not in runs:
            raise ValueError(f"Missing required fresh prefix for {run['key']}")
    return runs


def schedule(runs, shards):
    groups = defaultdict(list)
    for key, run in runs.items():
        groups[run["prefix"] or key].append(run)
    weighted = sorted(groups.items(), key=lambda kv: (-sum(r["cost"] for r in kv[1]), kv[0]))
    bins = [[] for _ in range(shards)]
    totals = [0.0] * shards
    for _, group in weighted:
        index = min(range(shards), key=totals.__getitem__)
        group.sort(key=lambda r: (ORDER.get(r["key"].split("/")[0], 10), r["key"]))
        bins[index].append(group)
        totals[index] += sum(r["cost"] for r in group)
    return bins


def one_group(group):
    import run_grokking
    import run_grokking_long
    import run_spillover
    import tf3_grokking
    import tf_spillover

    for run in group:
        name, cfg = run["key"], run["cfg"]
        folder, filename = name.split("/")
        out = Path("results") / folder
        print("Starting", name, flush=True)
        if filename.startswith("spill_"):
            kw = {k: cfg[k] for k in SPILL_INPUTS if k in cfg}
            kw["eta"] *= max(1, cfg["gamma"])  # archived eta was already rescaled
            run_spillover.run(**kw, outdir=str(out), quiet=True)
        elif filename.startswith("tf"):
            ns = SimpleNamespace(**{k: v for k, v in cfg.items() if k not in TF_DERIVED},
                                 outdir=str(out), quiet=True)
            (tf3_grokking.run if filename.startswith("tf3_") else tf_spillover.run)(ns)
        elif filename.endswith("_long.json"):
            parent = str(Path("results") / run["prefix"]) if run["prefix"] else None
            kw = {k: cfg[k] for k in ("p", "frac", "seed", "gamma", "N", "wd", "tau_max", "eta_max")}
            run_grokking_long.run(**kw, outdir=str(out), resume=parent, quiet=True,
                                  stop_when_saturated=folder not in ("B_map", "B_alpha1"),
                                  stop_factor=3 if folder == "B_map" else None, save_every_s=300)
        else:
            kw = {k: cfg[k] for k in ("p", "frac", "gamma", "steps", "seed", "N", "eta", "wd")}
            kw["eta"] *= max(1, cfg["gamma"])
            run_grokking.run(**kw, outdir=str(out), quiet=True)
        target = out / filename
        observed = json.loads(target.read_bytes())
        if filename.endswith("_long.json") and not observed["config"]["finished"]:
            raise ValueError(f"Incomplete run: {target}")
        print("Finished", name, flush=True)
    return [r["key"] for r in group]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()
    src = args.source.resolve()
    git = ["git", "-C", str(src)]
    if subprocess.check_output(git + ["rev-parse", "HEAD"], text=True).strip() != TRAINER_REV:
        parser.error("source must be checked out at " + TRAINER_REV)
    subprocess.run(git + ["diff", "--quiet", "HEAD", "--", "mfsafety", "scripts", "results"], check=True)
    if not 0 <= args.shard < args.shards or args.workers <= 0:
        parser.error("invalid shard or worker count")
    groups = schedule(inputs(src), args.shards)[args.shard]
    if args.list:
        print(json.dumps([[r["key"] for r in group] for group in groups]))
        return
    destination = args.output.resolve()
    if destination.exists() and any(destination.iterdir()):
        parser.error("output must be empty")
    destination.mkdir(parents=True, exist_ok=True)
    os.chdir(destination)
    sys.path[:0] = [str(src / "scripts"), str(src)]
    # All platforms use fresh processes to isolate one single-threaded BLAS worker per core.
    for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[k] = "1"
    import multiprocessing as mp
    import numpy as np
    import scipy
    started = time.time()
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn")) as pool:
        completed = [k for names in pool.map(one_group, groups) for k in names]
    proof = dict(trainer=TRAINER_REV, shard=args.shard, shards=args.shards,
                 python=platform.python_version(), system=platform.platform(), numpy=np.__version__,
                 scipy=scipy.__version__, elapsed_s=time.time() - started, completed=sorted(completed))
    Path(f"shard-{args.shard:02d}.json").write_text(json.dumps(proof, indent=2) + "\n")


if __name__ == "__main__":
    main()
