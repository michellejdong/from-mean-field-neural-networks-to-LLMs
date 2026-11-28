"""Compare the original and corrected attention trainers on one machine through function time 100."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile

from rerun import HERE, TRAINER

ORIGINAL = "393949113334363236b397b833ca9958e729e8fa"
FILES = ["scripts/tf_grokking.py", "mfsafety/__init__.py", "mfsafety/attention.py",
         "mfsafety/seq_tasks.py", "mfsafety/tasks.py"]
CASE = "results/tf_B/tfB_p23_f0.7_n0_g4.0_H256_s0.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=HERE.parents[1])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if any(args.out.iterdir()):
        raise ValueError("Use an empty output directory")
    config = json.loads((args.source / CASE).read_bytes())["config"].copy()
    for key in ("quiet", "outdir"):
        config.pop(key)
    config["tau_max"] = 100.0
    for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[k] = "1"
    import numpy as np
    sys.path.insert(0, str(args.source.resolve()))
    from mfsafety.attention import MeanFieldAttention
    from mfsafety.seq_tasks import modular_addition_seq
    data = modular_addition_seq(config["p"], config["frac"], config["noise"], config["seed"])
    info = {"case": CASE, "tau_max": 100, "platform": platform.platform(), "machine": platform.machine(),
            "python": platform.python_version(), "numpy": np.__version__, "runs": {}}
    with tempfile.TemporaryDirectory() as tmp:
        for label, rev in [("original", ORIGINAL), ("corrected", TRAINER)]:
            checkout = Path(tmp) / label
            for name in FILES:
                dest = checkout / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(subprocess.check_output(["git", "-C", str(args.source), "show", f"{rev}:{name}"]))
            cmd = [sys.executable, "scripts/tf_grokking.py", "--outdir", "output", "--quiet"]
            for key, value in config.items():
                cmd.extend(["--" + key, str(value)])
            subprocess.run(cmd, cwd=checkout, check=True)
            result = (checkout / "output" / Path(CASE).name).read_bytes()
            (args.out / f"{label}.json").write_bytes(result)
            checkpoint = checkout / "output" / (Path(CASE).stem + "_weights.npz")
            weights = checkpoint.read_bytes()
            (args.out / f"{label}_weights.npz").write_bytes(weights)
            model = MeanFieldAttention(data["D"], config["H"], config["p"], config["gamma"], d=config["d"],
                                       act="quad", qk_scale=config["qk_scale"], seed=config["seed"], dtype=np.float32)
            with np.load(checkpoint, allow_pickle=False) as saved:
                model.set_params(saved)
            test = model.forward(data["Xte"].astype(np.float32)).argmax(1)
            info["runs"][label] = {"trainer": rev, "sha256": hashlib.sha256(result).hexdigest(),
                                   "checkpoint_sha256": hashlib.sha256(weights).hexdigest(),
                                   "endpoint_correct": int((test == data["yte"]).sum()), "test_count": len(test)}
    (args.out / "provenance.json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    main()
