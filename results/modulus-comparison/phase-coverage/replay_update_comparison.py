"""Replay the first 962 accepted updates of eight clock-42 and clock-43 models."""
import argparse
import json
import math
import os
from pathlib import Path
import sys
import tempfile

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"


def replay(trainer, records):
    sys.path[:0] = [str(trainer / "scripts"), str(trainer)]
    from run_grokking_long import run
    import numpy as np

    measurements = []
    for p in (42, 43):
        for gamma in (20, 50, 100, 1000):
            name = f"grok_p{p}_f0.4_g{gamma}.0_wd0.0_N512_s0_long.json"
            original = json.loads((records / name).read_bytes())
            cfg, log = original["config"], original["log"]
            assert (cfg["p"], cfg["gamma"], cfg["N"], cfg["frac"], cfg["seed"], cfg["wd"]) == (p, gamma, 512, .4, 0, 0)
            index = log["step"].index(962)
            # Leave a fraction of an additional step so that update 962 is recorded
            # on the native schedule before the shorter replay saves its endpoint.
            horizon = log["tau"][index] + .25 * log["eta"][index]
            with tempfile.TemporaryDirectory() as folder, np.errstate(over="ignore", invalid="ignore"):
                filename = run(p=p, frac=.4, gamma=float(gamma), N=512, seed=0, wd=0,
                               tau_max=horizon, stop_when_saturated=False, stop_factor=3,
                               outdir=folder, quiet=True)
                repeated = json.loads(Path(filename).read_bytes())
            expected_events = [e for e in original["rollback_events"] if e["attempted_tau"] <= horizon]
            assert repeated["rollback_events"] == expected_events
            for step in (479, 962):
                i = log["step"].index(step)
                j = repeated["log"]["step"].index(step)
                for field in ("tau", "eta", "acc_tr", "acc_te", "loss_tr", "loss_te", "ipr"):
                    a, b = log[field][i], repeated["log"][field][j]
                    if field in ("acc_tr", "acc_te"):
                        assert a == b, (p, gamma, step, field, a, b)
                    else:
                        assert math.isclose(a, b, rel_tol=3e-5, abs_tol=2e-7), (p, gamma, step, field, a, b)
                total = p*p - round(.4*p*p)
                measurements.append(dict(p=p, gamma=gamma, update=step, correct=round(log["acc_te"][i]*total), held_out=total))
    return measurements


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trainer-root", required=True, type=Path)
    parser.add_argument("--records", type=Path, default=Path(__file__).resolve().parent / "runs")
    args = parser.parse_args()
    print(json.dumps(replay(args.trainer_root.resolve(), args.records), indent=2))
