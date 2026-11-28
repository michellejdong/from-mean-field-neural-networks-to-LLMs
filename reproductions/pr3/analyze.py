"""Validate the paired runs and regenerate the project's tables and plots."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from rerun import TRAINER_REV


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="clean trainer checkout at the PR 3 revision")
    parser.add_argument("--reproduction", type=Path, required=True, help="directory containing the fresh results/")
    args = parser.parse_args()
    source, reproduction = args.source.resolve(), args.reproduction.resolve()
    rev = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    if rev != TRAINER_REV:
        parser.error("source must be checked out at " + TRAINER_REV)
    if (reproduction / "results").resolve() == (source / "results").resolve():
        parser.error("the reproduction must have its own results directory")
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1",
               MKL_NUM_THREADS="1", MPLBACKEND="Agg")
    subprocess.run([sys.executable, str(Path(__file__).with_name("compare.py")),
                    "--original", str(source), "--fresh", str(reproduction / "results"),
                    "--out", str(reproduction / "comparison.csv")], env=env, check=True)
    programs = ("analyze_A.py", "plot_long.py", "analyze_B.py", "analyze_map.py", "check_capability.py")
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "mfsafety").symlink_to(source / "mfsafety", target_is_directory=True)
        for sub in ("results", "docs", "figures"):
            (reproduction / sub).mkdir(exist_ok=True)
            (root / sub).symlink_to(reproduction / sub, target_is_directory=True)
        (root / "scripts").mkdir()
        for program in programs:
            script = root / "scripts" / program
            shutil.copyfile(source / "scripts" / program, script)
            subprocess.run([sys.executable, str(script)], cwd=root, env=env, check=True)


if __name__ == "__main__":
    main()
