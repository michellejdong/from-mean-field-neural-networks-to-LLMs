"""Verify a paired clock history and checkpoint against the original split and trainer.

Usage: python verify.py HISTORY.json WEIGHTS.npz --trainer-root /path/to/trainer
Prints the matched counts, exit condition and audit measurements as JSON.
"""
import argparse
import hashlib
import io
import json
import math
import os
from pathlib import Path
import sys

for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"
import numpy as np


def evaluate(weights, readout, p, gamma, pairs):
    a, b = divmod(pairs, p)
    transposed = np.ascontiguousarray(weights.T)
    h = transposed[a] + transposed[p + b]
    scores = ((h * h) @ readout) / (gamma * len(weights))
    labels = (a + b) % p
    correct = int(np.count_nonzero(scores.argmax(axis=1) == labels))
    residual = scores.astype(np.float64)
    residual[np.arange(len(labels)), labels] -= 1
    return correct, float((residual * residual).sum() / (2 * len(labels)))


def verify(history_bytes, weights_bytes, trainer_root):
    sys.path[:0] = [str(trainer_root), str(trainer_root / "scripts")]
    from mfsafety.metrics import fourier_ipr
    from mfsafety.model import MeanFieldMLP
    from mfsafety.tasks import modular_addition
    from run_grokking_long import OneHotData, step

    record = json.loads(history_bytes)
    cfg, log = record["config"], record["log"]
    p, gamma = cfg["p"], cfg["gamma"]
    assert cfg["frac"] == .4 and cfg["seed"] == 0 and cfg["N"] == 512 and cfg["wd"] == 0
    assert cfg["finished"] and cfg["resumed_from"] is None and cfg["tau_max"] == 10000 and cfg["eta_max"] == .4
    ticks, times = log["step"], log["tau"]
    assert len(ticks) == len(times) and all(type(t) is int for t in ticks)
    assert ticks[0] == 0 and times[0] == 0 and times[-1] <= 10000 + 1e-8
    assert all(b > a for a, b in zip(ticks, ticks[1:]))
    assert all(b > a for a, b in zip(times, times[1:]))
    for name in ("acc_tr", "acc_te", "loss_tr", "loss_te", "ipr", "eta", "w_norm", "a_norm"):
        assert len(log[name]) == len(ticks) and np.isfinite(log[name]).all(), name
    assert all(0 <= a <= 1 for name in ("acc_te", "acc_tr") for a in log[name])
    order = np.random.default_rng(0).permutation(p * p)
    n = round(.4 * p * p)
    split = (order[:n], order[n:])
    digest = hashlib.sha256(order.astype("<i8").tobytes()).hexdigest()

    def compare(W, A, index):
        matched = {}
        for name, pairs in zip(("tr", "te"), split):
            correct, loss = evaluate(W, A, p, gamma, pairs)
            saved = round(log["acc_" + name][index] * len(pairs))
            assert math.isclose(log["acc_" + name][index], saved / len(pairs), abs_tol=1e-12)
            assert correct == saved, (p, gamma, name, index, "counts", correct, saved)
            assert math.isclose(loss, log["loss_" + name][index], rel_tol=3e-5, abs_tol=2e-7), (p, gamma, name, index, "loss", loss)
            matched[name] = correct
        assert math.isclose(fourier_ipr(W, p), log["ipr"][index], rel_tol=1e-6, abs_tol=1e-9)
        return matched

    model = MeanFieldMLP(2 * p, 512, p, gamma, act="quad", seed=0, dtype=np.float32)
    assert np.array_equal(model.W[:256], model.W[256:]) and np.array_equal(model.A[:256], -model.A[256:])
    initial = compare(model.W, model.A, 0)
    first = None
    if len(ticks) > 1:
        assert ticks[1] == 1
        step(model, OneHotData(modular_addition(p, .4, seed=0), p), times[1], 0)
        first = compare(model.W, model.A, 1)
    with np.load(io.BytesIO(weights_bytes), allow_pickle=False) as checkpoint:
        if "record" in checkpoint:
            assert json.loads(checkpoint["record"].item()) == record
        W, A = checkpoint["W"], checkpoint["A"]
        assert W.shape == (512, 2 * p) and A.shape == (512, p)
        assert W.dtype == A.dtype == np.float32 and np.isfinite(W).all() and np.isfinite(A).all()
        final = compare(W, A, -1)
    learned = range(1, len(ticks))
    peak = max(learned, key=lambda i: log["acc_te"][i], default=None)
    def first_at(key):
        return next((i for i in learned if log[key][i] >= .9), None)
    def point(i):
        return [times[i], ticks[i]] if i is not None else [None, None]
    held = first_at("acc_te")
    reason = cfg.get("stop_reason")
    if reason is None:
        if math.isclose(times[-1], 10000, abs_tol=1e-8):
            reason = "time cutoff"
        elif held is not None and 0 <= times[-1] - 3 * times[held] <= .4000001:
            reason = "three-times-90% stop"
        else:
            raise ValueError("Archived run has no verifiable terminal condition")
    assert reason in {"time cutoff", "three-times-90% stop", "stability limit"}, reason
    if reason == "stability limit":
        endpoint = cfg["stability_endpoint"]
        event = record["rollback_events"][-1]
        assert endpoint["step"] == event["restored_step"] == ticks[-1]
        assert endpoint["tau"] == event["restored_tau"] == times[-1]
        failed_eta = endpoint["failed_next_eta"]
        assert failed_eta == event["next_eta"] and (failed_eta < 1e-14 or times[-1] + failed_eta == times[-1])
    if reason == "time cutoff":
        assert abs(times[-1] - 10000) <= 1e-8
    if reason == "three-times-90% stop":
        trigger = cfg.get("stop_90_tau", times[held] if held is not None else None)
        assert trigger is not None and 0 <= times[-1] - 3 * trigger <= .4000001
        assert any(t == trigger and log["acc_te"][i] >= .9 for i, t in enumerate(times))
    return dict(p=p, gamma=gamma, seed=0, fraction=.4, width=512, train_pairs=n, held_pairs=p*p-n,
                split_sha256=digest, observations=len(times), requested_tau=10000, end_tau=times[-1], accepted_updates=ticks[-1],
                stop_reason=reason, scheduled_held90_tau=cfg.get("stop_90_tau", times[held] if reason == "three-times-90% stop" else None),
                nominal_initial_eta=min(.4, .4/gamma), first_accepted_eta=times[1] if first is not None else None,
                initial_train_correct=initial["tr"], initial_held_correct=initial["te"],
                first_update_train_correct=first["tr"] if first else None, first_update_held_correct=first["te"] if first else None,
                final_train_correct=final["tr"], final_held_correct=final["te"], final_train_loss=log["loss_tr"][-1],
                final_held_loss=log["loss_te"][-1], initial_ipr=log["ipr"][0], final_ipr=log["ipr"][-1],
                peak_held_correct=round(log["acc_te"][peak]*(p*p-n)) if peak is not None else None,
                peak_tau=point(peak)[0], peak_step=point(peak)[1],
                train90_tau=point(first_at("acc_tr"))[0], train90_step=point(first_at("acc_tr"))[1],
                held90_tau=point(held)[0], held90_step=point(held)[1],
                initial_only_90=log["acc_te"][0] >= .9 and held is None,
                rollbacks=len(record["rollback_events"]) if "rollback_events" in record else None,
                history_sha256=hashlib.sha256(history_bytes).hexdigest(), weights_sha256=hashlib.sha256(weights_bytes).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("history", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("--trainer-root", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(verify(args.history.read_bytes(), args.weights.read_bytes(), args.trainer_root.resolve()), indent=2))
