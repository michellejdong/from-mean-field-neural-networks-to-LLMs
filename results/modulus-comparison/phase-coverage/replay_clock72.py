"""Replay the early clock-72 training dip from the seeded initialization.

Run python replay_clock72.py --trainer-root /path/to/the/pinned/trainer.
The three displayed checkpoints precede the first adaptive step-size check.
"""
import argparse
import json
import math
from pathlib import Path
import sys

from verify import evaluate
import numpy as np


def replay(trainer):
    sys.path.insert(0, str(trainer))
    sys.path.insert(0, str(trainer / "scripts"))
    from mfsafety.model import MeanFieldMLP
    from mfsafety.tasks import modular_addition
    from run_grokking_long import OneHotData, step

    folder = Path(__file__).resolve().parent
    file = folder / "runs" / "grok_p72_f0.4_g2.0_wd0.0_N512_s0_long.json"
    record = json.loads(file.read_bytes())
    cfg, log = record["config"], record["log"]
    p, gamma = cfg["p"], cfg["gamma"]
    assert (p, gamma, cfg["seed"], cfg["N"], cfg["frac"], cfg["wd"]) == (72, 2, 0, 512, .4, 0)
    display_steps = (452, 479, 508)
    assert not any(event["restored_step"] <= display_steps[-1] for event in record["rollback_events"])
    model = MeanFieldMLP(2*p, cfg["N"], p, gamma, act="quad", seed=0, dtype=np.float32)
    inputs = OneHotData(modular_addition(p, .4, seed=0), p)
    order = np.random.default_rng(0).permutation(p*p)
    n = len(inputs.a_tr)
    eta = min(.4, .4/gamma)
    results = []
    for update in range(1, display_steps[-1] + 1):
        step(model, inputs, eta, 0)
        if update in display_steps:
            i = log["step"].index(update)
            assert math.isclose(update*eta, log["tau"][i], abs_tol=1e-10)
            result = {"step": update}
            for split, pairs in (("tr", order[:n]), ("te", order[n:])):
                correct, loss = evaluate(model.W, model.A, p, gamma, pairs)
                assert correct == round(log["acc_" + split][i] * len(pairs))
                assert math.isclose(loss, log["loss_" + split][i], rel_tol=3e-5, abs_tol=2e-7)
                result[split] = correct
            results.append(result)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trainer-root", required=True, type=Path)
    print(json.dumps(replay(parser.parse_args().trainer_root.resolve()), indent=2))
