"""Bounded full-batch pilot with two square hidden layers on modular addition."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np

# The long-run trainer also resolves the repository root for direct script execution.
from run_grokking_long import OneHotData
from mfsafety.metrics import accuracy, fourier_ipr
from mfsafety.tasks import modular_addition

CHECK_EVERY = 2000
PER_DECADE = 40
ETA_MAX = 0.4
LOG_FIELDS = (
    "step", "tau", "eta", "loss_tr", "loss_te", "acc_tr", "acc_te",
    "ipr", "z1_rms", "z2_rms",
)


class ThreeLayerSquare:
    """Three learned maps with a normalized bridge and paired initialization."""

    def __init__(self, p, width1, width2, gamma, seed, dtype=np.float32):
        if any(width < 2 or width % 2 for width in (width1, width2)):
            raise ValueError("Hidden widths must be positive even integers")
        if gamma <= 0 or not np.isfinite(gamma):
            raise ValueError("Richness must be positive and finite")
        self.p = p
        self.width1 = width1
        self.width2 = width2
        self.gamma = gamma
        self.bridge = float(1 / np.sqrt(6 * width1))
        rng = np.random.default_rng(seed)
        first = rng.normal(size=(width1 // 2, 2 * p)).astype(dtype)
        readout = rng.normal(size=(width2 // 2, p)).astype(dtype)
        bridge_half = rng.normal(size=(width1, width2 // 2)).astype(dtype)
        # At initialization the two halves of h1 agree, so swapping the rows
        # of a bridge column leaves the paired preactivations equal.
        first_half, second_half = np.split(bridge_half, 2, axis=0)
        bridge_pair = np.concatenate([second_half, first_half], axis=0)
        self.W = np.concatenate([first, first], axis=0)
        self.U = np.concatenate([bridge_half, bridge_pair], axis=1)
        self.A = np.concatenate([readout, -readout], axis=0)

    def parameters(self):
        return self.W, self.U, self.A

    def forward(self, a, b):
        WT = np.ascontiguousarray(self.W.T)
        z1 = WT[a] + WT[self.p + b]
        h1 = z1 * z1
        z2 = (h1 @ self.U) * self.bridge
        h2 = z2 * z2
        scores = h2 @ self.A / (self.gamma * self.width2)
        return z1, h1, z2, h2, scores

    def loss_gradients(self, data):
        """Return the loss and gradients with the common readout factor removed."""
        z1, h1, z2, h2, scores = self.forward(data.a_tr, data.b_tr)
        residual = scores - data.Ytr
        n_train = len(data.a_tr)
        error = residual / n_train
        output_gradient = h2.T @ error
        bridge_back = (error @ self.A.T) * (2 * z2)
        bridge_gradient = (h1.T @ bridge_back) * self.bridge
        input_back = ((bridge_back @ self.U.T) * self.bridge) * (2 * z1)
        input_gradient = (data.XsT @ input_back).T
        loss = 0.5 * float(np.sum(residual * residual)) / n_train
        return loss, (input_gradient, bridge_gradient, output_gradient)

    def step(self, data, eta):
        loss, gradients = self.loss_gradients(data)
        if np.isfinite(loss):
            for weights, gradient in zip(self.parameters(), gradients, strict=True):
                weights -= eta * self.gamma * gradient
        return loss


def rms(x):
    return float(np.sqrt(np.mean(x.astype(np.float64) ** 2)))


def initial_scale(model, data, eta):
    z1, _, z2, _, output = model.forward(data.a_tr, data.b_tr)
    original = tuple(weights.copy() for weights in model.parameters())
    loss = model.step(data, eta)
    updated = model.forward(data.a_tr, data.b_tr)[-1]
    model.W, model.U, model.A = original
    delta = rms(updated - output)
    return {
        "z1_rms": rms(z1), "z2_rms": rms(z2),
        "output_rms": rms(output), "output_max_abs": float(np.max(np.abs(output))),
        "first_step_output_change_rms": delta if np.isfinite(delta) else None,
        "initial_train_loss": loss,
    }


def write_pair(history, model, record):
    raw = json.dumps(record, allow_nan=False)
    weights = history.with_name(history.stem + "_weights.npz")
    pending_weights = weights.with_suffix(".npz.tmp")
    pending_history = history.with_suffix(".json.tmp")
    with pending_weights.open("wb") as stream:
        np.savez_compressed(stream, W=model.W, U=model.U, A=model.A, record=raw)
    pending_history.write_text(raw)
    pending_weights.replace(weights)
    pending_history.replace(history)


def run(p, frac, gamma, seed, width1, width2, tau_max, max_updates, outdir):
    if not 0 < frac < 1 or not np.isfinite(tau_max) or tau_max <= 0 or max_updates < 1:
        raise ValueError("Require a held-out split and positive time and update budgets")
    source = modular_addition(p, frac, seed=seed)
    if not len(source["cte"]):
        raise ValueError("The rounded split must leave held-out pairs")
    data = OneHotData(source, p)
    model = ThreeLayerSquare(p, width1, width2, gamma, seed)
    eta_initial = min(ETA_MAX, ETA_MAX / gamma)
    eta = eta_initial
    scale = initial_scale(model, data, eta_initial)
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    path = outdir / f"depth3_p{p}_f{frac}_g{gamma}_N{width1}x{width2}_s{seed}.json"
    log = {field: [] for field in LOG_FIELDS}
    start = time.monotonic()
    logged_every = 10 ** (1 / PER_DECADE)
    accepted, attempted, rollbacks = 0, 0, 0
    tau, next_log = 0.0, 0.0
    checkpoint_loss = scale["initial_train_loss"]

    def measure():
        z1, _, z2, _, train_scores = model.forward(data.a_tr, data.b_tr)
        held_out = model.forward(data.a_te, data.b_te)[-1]
        observations = {
            "loss_tr": float(.5 * np.mean(np.sum((train_scores - data.Ytr) ** 2, axis=1))),
            "loss_te": float(.5 * np.mean(np.sum((held_out - data.Yte) ** 2, axis=1))),
            "acc_tr": accuracy(train_scores, data.ctr), "acc_te": accuracy(held_out, data.cte),
            "ipr": fourier_ipr(model.W, p), "z1_rms": rms(z1), "z2_rms": rms(z2),
        }
        return observations if all(np.isfinite(v) for v in observations.values()) else None

    def record(observations):
        if log["step"] and log["step"][-1] == accepted:
            return
        if observations is None:
            raise FloatingPointError("No finite observations at the last accepted state")
        log["step"].append(accepted)
        log["tau"].append(tau)
        log["eta"].append(eta)
        for field, value in observations.items():
            log[field].append(value)

    def checkpoint():
        return tuple(weights.copy() for weights in model.parameters()), tau, accepted, next_log, len(log["tau"])

    def save(reason, finished):
        config = {
            "model": "three-layer square", "p": p, "frac": frac, "gamma": gamma, "seed": seed,
            "width1": width1, "width2": width2, "wd": 0.0, "dtype": "float32",
            "parameter_count": sum(weights.size for weights in model.parameters()),
            "bridge_scale": model.bridge, "eta_initial": eta_initial, "eta_max": ETA_MAX,
            "eta_last": eta, "tau_max": tau_max, "max_updates": max_updates,
            "check_every": CHECK_EVERY, "per_decade": PER_DECADE,
            "n_train": len(data.ctr), "n_held_out": len(data.cte), "finished": finished,
        }
        write_pair(path, model, {
            "config": config, "log": log, "initial_scale": scale, "attempted_updates": attempted,
            "rollbacks": rollbacks, "stop_reason": reason, "runtime_s": time.monotonic() - start,
        })

    saved = checkpoint()
    last_save = start
    reason = "update limit"

    def restore():
        nonlocal tau, accepted, next_log
        parameters, tau, accepted, next_log, n_log = saved
        model.W, model.U, model.A = (weights.copy() for weights in parameters)
        for values in log.values():
            del values[n_log:]

    def reject():
        nonlocal eta, rollbacks
        restore()
        eta *= 0.5
        rollbacks += 1
        print(f"Restored τ={tau:.5g}, step={accepted}, η={eta:.5g}", flush=True)
        return eta >= 1e-14 and tau + eta != tau

    try:
        with np.errstate(over="ignore", invalid="ignore"):
            while tau < tau_max and attempted < max_updates:
                if tau >= next_log:
                    observations = measure()
                    if observations is None:
                        if not reject():
                            reason = "stability limit"
                            break
                        continue
                    record(observations)
                    next_log = max(next_log * logged_every, tau * logged_every, tau + 1e-12)
                dt = min(eta, tau_max - tau)
                loss = model.step(data, dt)
                attempted += 1
                accepted += 1
                tau += dt
                if accepted % CHECK_EVERY and tau < tau_max and attempted < max_updates and np.isfinite(loss):
                    continue

                finite = np.isfinite(loss) and all(np.isfinite(weights).all() for weights in model.parameters())
                observations = measure() if finite else None
                if observations is None or observations["loss_tr"] > 2 * checkpoint_loss:
                    if not reject():
                        reason = "stability limit"
                        break
                    continue

                if observations["loss_tr"] <= checkpoint_loss:
                    eta = min(eta * 1.25, ETA_MAX)
                checkpoint_loss = observations["loss_tr"]
                saved = checkpoint()
                print(f"τ={tau:.5g}, step={accepted}, attempts={attempted}, train loss={checkpoint_loss:.5g}, η={eta:.5g}", flush=True)
                if time.monotonic() - last_save >= 120:
                    record(observations)
                    save("running", False)
                    saved = checkpoint()
                    last_save = time.monotonic()

            if tau >= tau_max:
                reason = "time limit"
    except KeyboardInterrupt:
        restore()
        reason = "interrupted"

    record(measure())
    save(reason, True)
    print(f"{reason}: τ={tau:.8g}, accepted={accepted}, attempted={attempted}, saved {path}", flush=True)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--p", type=int, default=59)
    parser.add_argument("--frac", type=float, default=0.4)
    parser.add_argument("--gamma", type=float, default=4.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--width1", type=int, default=224)
    parser.add_argument("--width2", type=int, default=224)
    parser.add_argument("--tau-max", type=float, default=2000)
    parser.add_argument("--max-updates", type=int, default=16000)
    parser.add_argument("--outdir", default="results/depth-pilot/runs")
    args = parser.parse_args()
    run(**vars(args))


if __name__ == "__main__":
    main()
