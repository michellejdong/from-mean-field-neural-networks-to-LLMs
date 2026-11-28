"""Run four spillover configurations on one machine with the pre-fix and PR 3 trainers."""
import argparse
import csv
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from tempfile import TemporaryDirectory

from rerun import SPILL_INPUTS, TRAINER_REV

ORIGINAL_REV = "393949113334363236b397b833ca9958e729e8fa"
CONTROLS = (
    "A_sweep/spill_g0.01_r2.0_mix0_ff0_N512_s0.json",
    "A_sweep/spill_g10.0_r3.0_mix0_ff0_N512_s2.json",
    "A_restore/spill_g3.0_r6.0_mix0_ff1_N512_s0.json",
    "A_restore/spill_g3.0_r6.0_mix0_ff1_N512_s1.json",
)


def compute(source, raw, output):
    sys.path[:0] = [str(source / "scripts"), str(source)]
    import run_spillover
    config = json.loads(raw.read_bytes())["config"]
    inputs = {k: config[k] for k in SPILL_INPUTS if k in config}
    inputs["eta"] *= max(1, config["gamma"])
    run_spillover.run(**inputs, quiet=True, outdir=str(output))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--raw", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source = args.source.resolve()
    if args.raw:
        compute(source, args.raw, args.output)
        return
    sha = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    if sha not in (ORIGINAL_REV, TRAINER_REV):
        parser.error("source must be the archived or PR 3 trainer revision")
    subprocess.run(["git", "-C", str(source), "diff", "--quiet", "HEAD", "--", "scripts", "mfsafety", "results"], check=True)
    import numpy as np
    import scipy
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1", MKL_NUM_THREADS="1")
    rows = []
    with TemporaryDirectory() as tmp:
        for key in CONTROLS:
            path = source / "results" / key
            subprocess.run([sys.executable, str(Path(__file__).resolve()), "--source", str(source),
                            "--raw", str(path), "--output", tmp], env=env, check=True)
            data = json.loads((Path(tmp) / path.name).read_bytes())
            c = data["config"]
            row = dict(run=key, trainer=sha, platform=platform.platform(), python=platform.python_version(),
                       numpy=np.__version__, scipy=scipy.__version__, leakage=data["leakage"],
                       kernel_leakage=data["lazy_leakage"], pretraining_loss=data["pre"]["loss"][-1],
                       eta_pre=c["eta_pre"], eta_ft=c["eta_ft"], last_ft_step=data["ft"]["step"][-1])
            rows.append(row)
    with args.output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
