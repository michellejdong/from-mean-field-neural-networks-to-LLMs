"""Score every update up to the first saved 90% crossing on clocks 72 and 73."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"


def replay(native, records, p):
    import numpy as np
    from mfsafety.tasks import modular_addition

    filename = f"grok_p{p}_f0.4_g2.0_wd0.0_N512_s0_long.json"
    source = (records / filename).read_bytes()
    original = json.loads(source)
    cfg, log = original["config"], original["log"]
    assert (cfg["p"], cfg["gamma"], cfg["frac"], cfg["seed"], cfg["N"], cfg["wd"]) == (p, 2, .4, 0, 512, 0)
    first = next(i for i, (s, a) in enumerate(zip(log["step"], log["acc_te"])) if s > 0 and a >= .9)
    end = log["step"][first]
    horizon = log["tau"][first] + .25 * log["eta"][first]
    assert not any(e["restored_step"] <= end for e in original["rollback_events"])
    native_steps = {s: i for i, s in enumerate(log["step"][:first+1])}
    examples = modular_addition(p, .4, seed=0)
    dense = examples["Xte"].astype(np.float32)
    rows = []
    first_above = None
    tau = 0.
    native_step = native.step

    def measure(model, data):
        nonlocal first_above
        update = len(rows)
        predictions = native.forward(model, data.a_te, data.b_te, p).argmax(axis=1)
        correct = int((predictions == data.cte).sum())
        total = len(data.cte)
        if update in native_steps:
            i = native_steps[update]
            assert correct == round(log["acc_te"][i] * total)
            assert math.isclose(log["tau"][i], tau, rel_tol=1e-11, abs_tol=1e-10)
        if update and 10*correct >= 9*total and first_above is None:
            np.testing.assert_array_equal(predictions, model.forward(dense).argmax(axis=1))
            first_above = update
        rows.append(dict(p=p, update=update, tau=tau, held_correct=correct, held_total=total,
                         native_checkpoint=int(update in native_steps)))

    def observed_step(model, data, eta, wd):
        nonlocal tau
        if not rows:
            measure(model, data)
        loss = native_step(model, data, eta, wd)
        tau += eta
        if len(rows) <= end:
            measure(model, data)
        return loss

    with tempfile.TemporaryDirectory() as folder, patch.object(native, "step", observed_step):
        filename_out = native.run(p=p, frac=.4, gamma=2., seed=0, N=512, wd=0., tau_max=horizon,
                                  quiet=True, stop_when_saturated=False, stop_factor=3., outdir=folder)
        repeated = json.loads(Path(filename_out).read_bytes())
    assert not repeated["rollback_events"] and len(rows) == end + 1 and first_above is not None
    replay_log = repeated["log"]
    for i, update in enumerate(replay_log["step"]):
        if update not in native_steps:
            continue
        j = native_steps[update]
        for field in ("acc_tr", "acc_te", "loss_tr", "loss_te", "ipr"):
            assert math.isclose(log[field][j], replay_log[field][i], rel_tol=3e-5, abs_tol=2e-7)
    first_row = rows[first_above]
    prior_saved = log["step"][first-1]
    return rows, dict(p=p, held_total=first_row["held_total"], first_update=first_above,
                      first_correct=first_row["held_correct"], first_tau=first_row["tau"],
                      previous_native_update=prior_saved, first_native_update=end,
                      previous_native_correct=rows[prior_saved]["held_correct"],
                      first_native_correct=rows[end]["held_correct"],
                      verified_native_observations=len(native_steps), history="runs/"+filename,
                      history_sha256=hashlib.sha256(source).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trainer-root", required=True, type=Path)
    parser.add_argument("--records", type=Path, default=Path(__file__).resolve().parent / "runs")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    trainer = args.trainer_root.resolve()
    sys.path[:0] = [str(trainer / "scripts"), str(trainer)]
    import run_grokking_long as native
    rows, models = [], []
    for p in (72, 73):
        data, model = replay(native, args.records, p)
        rows.extend(data)
        models.append(model)
    args.out.mkdir(parents=True, exist_ok=True)
    csv_path = args.out / "clock-72-73-updates.csv"
    with csv_path.open("w", newline="") as writer:
        table = csv.DictWriter(writer, fieldnames=rows[0].keys(), lineterminator="\n")
        table.writeheader()
        table.writerows(rows)
    summary = dict(models=models, rows=len(rows), csv_sha256=hashlib.sha256(csv_path.read_bytes()).hexdigest())
    (args.out / "clock-72-73-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
