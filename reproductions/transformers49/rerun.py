"""Train the 49 archive additions at the pinned, corrected revision in a fresh directory."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

TRAINER = "1fb17c849c2b496b3f1d579a202b532f9f379384"
HERE = Path(__file__).resolve().parent
SCRIPTS = {"tf_A": "tf_spillover.py", "tf_B": "tf_grokking.py",
           "tf3_B": "tf3_grokking.py", "icl": "icl_spillover.py"}
DERIVED = {"outdir", "quiet", "eta_pre", "eta_ft", "ft_steps", "lam0"}
COUNTS = {"tf_A": 27, "tf_B": 5, "tf3_B": 5, "icl": 12}


def experiments(source):
    manifest = json.loads((HERE / "manifest.json").read_text())
    if Counter(Path(p).parent.name for p in manifest) != COUNTS:
        raise ValueError("The manifest must contain all 49 archive additions")
    records = {}
    for name, digest in manifest.items():
        raw = (source / name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError(f"Archive mismatch for {name}")
        records[name] = json.loads(raw)
    return records


def schedule(records, shards):
    # Historical wall times only set the order. Training reads the input configuration.
    def cost(name):
        record = records[name]
        return record["runtime_s"] if "runtime_s" in record else record["log"]["wall"][-1]
    names = sorted(records, key=lambda n: (-cost(n), n))
    return [names[i::shards] for i in range(shards)]


def run_one(name, archived, source, output):
    folder = Path(name).parent.name
    cmd = [sys.executable, "-u", str(source / "scripts" / SCRIPTS[folder])]
    for key, value in archived["config"].items():
        if key in DERIVED:
            continue
        if isinstance(value, bool):
            if value:
                cmd.append("--" + key)
        else:
            cmd.extend(["--" + key, str(value)])
    cmd.extend(["--outdir", str(Path(name).parent)])
    print("Starting", name, flush=True)
    start = time.monotonic()
    subprocess.run(cmd, cwd=output, check=True)
    expected = output / name
    if not expected.is_file():
        raise RuntimeError(f"Trainer did not produce {name}")
    if folder in {"tf3_B", "tf_B"} and not expected.with_name(expected.stem + "_weights.npz").is_file():
        raise RuntimeError(f"Missing final checkpoint for {name}")
    print("Finished", name, flush=True)
    return {"path": name, "seconds": round(time.monotonic() - start, 3),
            "sha256": hashlib.sha256(expected.read_bytes()).hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    source = args.source.resolve()
    revision = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    if revision != TRAINER:
        raise ValueError(f"Use the pinned trainer {TRAINER}")
    subprocess.run(["git", "-C", str(source), "diff", "--exit-code", "HEAD", "--", "mfsafety", "scripts"], check=True)
    records = experiments(source)
    if not (0 <= args.shard < args.shards <= len(records)) or args.workers < 1:
        raise ValueError("Invalid shard or worker count")
    selected = schedule(records, args.shards)[args.shard]
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError("Use an empty output directory for fresh initialization")
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"
    import numpy as np
    import scipy
    with ThreadPoolExecutor(args.workers) as pool:
        futures = [pool.submit(run_one, name, records[name], source, output) for name in selected]
        completed = [f.result() for f in futures]
    provenance = dict(trainer=TRAINER, shard=args.shard, shards=args.shards, workers=args.workers,
                      python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                      platform=platform.platform(), machine=platform.machine(), github_run=os.getenv("GITHUB_RUN_ID"),
                      github_attempt=os.getenv("GITHUB_RUN_ATTEMPT"), results=completed)
    (output / f"shard-{args.shard:02d}.json").write_text(json.dumps(provenance, indent=2) + "\n")


if __name__ == "__main__":
    main()
