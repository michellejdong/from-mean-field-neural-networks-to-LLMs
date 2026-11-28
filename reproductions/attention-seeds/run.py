"""Run one pinned, fresh attention fit and record its inputs and numerical environment."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from types import SimpleNamespace

CORRECTED = "4b05548530c5a43c45ca0bd719b5ee515a94b0e7"
ORIGINAL = "393949113334363236b397b833ca9958e729e8fa"


def digest(arrays):
    h = hashlib.sha256()
    for key, value in sorted(arrays.items()):
        h.update(f"{key}:{value.shape}:{value.dtype};".encode())
        h.update(value.tobytes(order="C"))
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", required=True, type=Path)
    ap.add_argument("--revision", choices=("original", "corrected"), default="corrected")
    ap.add_argument("--core", choices=("Haswell", "Sandybridge", "native"), default="Haswell")
    ap.add_argument("--seed", required=True, type=int)
    ap.add_argument("--gamma", required=True, type=int, choices=(2, 4))
    ap.add_argument("--prefix", action="store_true", help="stop at function time 100")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    source = args.source.resolve()
    rev = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    if rev != (ORIGINAL if args.revision == "original" else CORRECTED):
        raise ValueError("The source must be at the specified trainer revision")
    subprocess.run(["git", "-C", str(source), "diff", "--exit-code", "HEAD", "--", "mfsafety", "scripts/tf_grokking.py"], check=True)
    label = f"{args.revision}-{args.core.lower()}-g{args.gamma}" + ("-prefix" if args.prefix else "")
    dest = args.out.resolve() / f"seed-{args.seed:02}" / label
    dest.mkdir(parents=True, exist_ok=False)
    os.chdir(dest)
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"
    if args.core == "native":
        os.environ.pop("OPENBLAS_CORETYPE", None)
    else:
        os.environ["OPENBLAS_CORETYPE"] = args.core
    sys.path[:0] = [str(source / "scripts"), str(source)]
    import numpy as np
    from threadpoolctl import threadpool_info
    import tf_grokking as trainer

    np.dot(np.ones((2, 2)), np.eye(2))
    backends = [{k:v for k,v in d.items() if k != "filepath"} for d in threadpool_info() if d["internal_api"] == "openblas"]
    if len(backends) != 1 or backends[0]["num_threads"] != 1:
        raise RuntimeError(f"Expected one single-threaded OpenBLAS library, got {backends}")
    if args.core != "native" and backends[0]["architecture"].lower() != args.core.lower():
        raise RuntimeError(f"Requested {args.core}, got {backends}")
    cfg = SimpleNamespace(p=23, frac=.7, noise=0, H=256, d=4, qk_scale=1., seed=args.seed,
                          gamma=float(args.gamma), tau_max=100. if args.prefix else 3000., eta0=.4,
                          eta_max=1., stop_factor=3., max_steps=30000, quiet=True, outdir=".")
    trace = {"attempts": 0, "restores": [], "samples": []}
    data = trainer.modular_addition_seq(cfg.p, cfg.frac, n_noise=cfg.noise, seed=cfg.seed)
    split_hash = digest({k:data[k] for k in ("Xtr", "ytr", "Xte", "yte")})
    # Observe the exact trainer calls. Sampling only copies parameters and records the returned pre-update loss.
    class ObservedAttention(trainer.MeanFieldAttention):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            trace["initial_weights"] = digest(self.params())

        def step(self, X, Y, eta, *a, **kw):
            loss = super().step(X, Y, eta, *a, **kw)
            trace["attempts"] += 1
            if args.seed == 0 and trace["attempts"] in (1, 2, 10, 100, 500, 1000, 2000):
                trace["samples"].append(dict(attempt=trace["attempts"], eta=eta, loss=float(loss),
                                             weights=digest(self.params())))
            return loss

        def set_params(self, p):
            trace["restores"].append(trace["attempts"])
            super().set_params(p)

    trainer.MeanFieldAttention = ObservedAttention
    result = trainer.run(cfg)
    name = trainer.tag(cfg)
    files = [name + ".json", name + "_weights.npz"]
    cpu = platform.processor()
    if Path("/proc/cpuinfo").exists():
        cpu = next((line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                    if line.startswith("model name")), cpu)
    receipt = dict(trainer=rev, seed=args.seed, gamma=args.gamma, requested_core=args.core, prefix=args.prefix,
                   split_hash=split_hash, trace=trace, backend=backends[0], machine=platform.machine(), cpu=cpu,
                   platform=platform.platform(), numpy=np.__version__, python=platform.python_version(),
                   workflow=os.getenv("GITHUB_RUN_ID"), runner=os.getenv("RUNNER_NAME"), job=os.getenv("GITHUB_JOB"),
                   files={fn:hashlib.sha256(Path(fn).read_bytes()).hexdigest() for fn in files})
    Path("receipt.json").write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
    print(label, args.seed, result["steps"], result["log"]["acc_te"][-1], flush=True)


if __name__ == "__main__":
    main()
