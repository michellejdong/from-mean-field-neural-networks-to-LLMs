"""Check and summarize the six 90%-training high-richness depth runs."""

import argparse
from bisect import bisect_right
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
import csv
from hashlib import sha256
import io
import itertools
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

for variable in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "MKL_NUM_THREADS",
):
    os.environ[variable] = "1"
import numpy as np

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[2]
sys.path.insert(0, str(REPO / "scripts"))
import run_depth_pilot as native

GAMMAS = (100, 1000, 10000)
SEED = 0
P = 59
SCHEDULE = dict(p=P, frac=0.90, seed=SEED, tau_max=2000, max_updates=16000)
TRAINER = "fd42bdc0b3ecc9438ccd597ee72ba7cae78bd73c"
ORDER = np.random.default_rng(SEED).permutation(P * P)
TRAIN, HELD = np.split(ORDER, [round(0.9 * P * P)])


def digest(raw):
    return sha256(raw).hexdigest()


def write_csv(name, rows):
    with (ROOT / name).open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def name(depth, gamma):
    widths = "224x224" if depth == 3 else "172x172x172"
    return f"depth{depth}_p59_f0.9_g{gamma:.1f}_N{widths}_s0"


def measure_weights(weights, pairs, gamma):
    a, b = divmod(pairs, P)
    embedding = np.ascontiguousarray(weights["W"].T)
    h = np.square(embedding[a] + embedding[P + b])
    for bridge in ("U", "V"):
        if bridge in weights:
            scale = float(1 / np.sqrt(6 * h.shape[1]))
            h = np.square((h @ weights[bridge]) * scale)
    scores = (h @ weights["A"]) / (gamma * h.shape[1])
    target = (a + b) % P
    correct = int(np.count_nonzero(scores.argmax(axis=1) == target))
    residual = scores.astype(np.float64)
    residual[np.arange(len(target)), target] -= 1
    loss = np.sum(residual * residual) / (2 * len(target))
    return correct, loss


def reading(log, index):
    return dict(
        accepted=log["step"][index],
        tau=log["tau"][index],
        train_correct=round(log["acc_tr"][index] * len(TRAIN)),
        held_correct=round(log["acc_te"][index] * len(HELD)),
        train_loss=log["loss_tr"][index],
        held_loss=log["loss_te"][index],
    )


def inspect(depth, gamma):
    stem = name(depth, gamma)
    raw = (ROOT / "runs" / f"{stem}.json").read_bytes()
    binary = (ROOT / "runs" / f"{stem}_weights.npz").read_bytes()
    data = json.loads(raw)
    cfg, log = data["config"], data["log"]
    dims = (224, 224) if depth == 3 else (172, 172, 172)
    assert all(cfg[k] == v for k, v in SCHEDULE.items())
    assert tuple(cfg[f"width{i}"] for i in range(1, depth)) == dims
    assert (cfg["gamma"], cfg["wd"], cfg["n_train"], cfg["n_held_out"]) == (
        gamma,
        0,
        len(TRAIN),
        len(HELD),
    )
    assert (cfg["finished"], cfg["check_every"], cfg["per_decade"]) == (True, 2000, 40)
    assert cfg["eta_initial"] == min(0.4, 0.4 / gamma) and cfg["dtype"] == "float32"
    samples = len(log["step"])
    assert all(len(v) == samples and np.isfinite(v).all() for v in log.values())
    for axis in ("tau", "step"):
        assert log[axis][0] == 0 and np.all(np.diff(log[axis]) > 0)
    assert 0 < log["step"][-1] <= data["attempted_updates"] <= cfg["max_updates"]
    assert 0 < log["tau"][-1] <= cfg["tau_max"]
    assert (
        data["stop_reason"] == "update limit"
        and data["attempted_updates"] == cfg["max_updates"]
        or data["stop_reason"] == "time limit"
        and log["tau"][-1] == cfg["tau_max"]
        or data["stop_reason"] == "stability limit"
    )
    for split, size in (("tr", len(TRAIN)), ("te", len(HELD))):
        for accuracy, loss in zip(
            log["acc_" + split], log["loss_" + split], strict=True
        ):
            assert (
                0 <= accuracy <= 1
                and round(accuracy * size) / size == accuracy
                and loss >= 0
            )
    with np.load(io.BytesIO(binary), allow_pickle=False) as weights:
        assert weights["record"].item().encode() == raw
        names = ["W", "U"] + (["V"] if depth == 4 else []) + ["A"]
        shapes = [(dims[0], 2 * P), *zip(dims[:-1], dims[1:]), (dims[-1], P)]
        assert all(
            weights[n].dtype == np.float32 and weights[n].shape == s
            for n, s in zip(names, shapes, strict=True)
        )
        assert sum(weights[n].size for n in names) == cfg["parameter_count"]
        for indices, field in ((TRAIN, "tr"), (HELD, "te")):
            count, loss = measure_weights(weights, indices, gamma)
            assert count / len(indices) == log["acc_" + field][-1]
            np.testing.assert_allclose(
                loss, log["loss_" + field][-1], rtol=2e-6, atol=1e-9
            )

    def first(field, target):
        return next((i for i in range(1, samples) if log[field][i] >= target), None)

    fit, grok = first("acc_tr", 0.99), first("acc_te", 0.9)
    summary = dict(
        depth=depth,
        gamma=gamma,
        seed=SEED,
        modulus=P,
        fraction=0.9,
        width="x".join(map(str, dims)),
        parameters=cfg["parameter_count"],
        train_pairs=len(TRAIN),
        held_pairs=len(HELD),
        **reading(log, -1),
        attempted=data["attempted_updates"],
        rollbacks=data["rollbacks"],
        stop=data["stop_reason"],
        observations=samples,
        first_train99_tau=log["tau"][fit] if fit is not None else "",
        first_held90_tau=log["tau"][grok] if grok is not None else "",
        best_held_correct_after_initialization=round(
            len(HELD) * max(log["acc_te"][1:])
        ),
        trainer_commit=TRAINER,
        train_indices_sha256=digest(TRAIN.astype("<u4").tobytes()),
        held_indices_sha256=digest(HELD.astype("<u4").tobytes()),
        history=f"runs/{stem}.json",
        weights=f"runs/{stem}_weights.npz",
        history_sha256=digest(raw),
        weights_sha256=digest(binary),
    )
    return summary, data


def replay(item):
    row, stored = item
    width = 224 if row["depth"] == 3 else 172
    cfg = dict(
        **SCHEDULE,
        gamma=float(row["gamma"]),
        width1=width,
        width2=width,
        width3=172 if row["depth"] == 4 else None,
    )
    # Saving every accepted stability check makes archived wall-clock saves available on any CPU.
    # The clock only controls output. The trainer still decides every update and rollback.
    clock = SimpleNamespace(
        monotonic=lambda counter=itertools.count(step=121): next(counter)
    )
    with tempfile.TemporaryDirectory() as tmp, patch.object(
        native, "time", clock
    ), redirect_stdout(io.StringIO()):
        output = native.run(**cfg, outdir=tmp)
        result = json.loads(output.read_bytes())
        assert (
            result["attempted_updates"],
            result["rollbacks"],
            result["stop_reason"],
        ) == (stored["attempted_updates"], stored["rollbacks"], stored["stop_reason"])
        rerun = result["log"]
        indexes = {step: i for i, step in enumerate(rerun["step"])}
        selected = [indexes[s] for s in stored["log"]["step"]]
        for field in ("step", "tau", "acc_tr", "acc_te", "loss_tr", "loss_te", "ipr"):
            np.testing.assert_array_equal(
                np.asarray(rerun[field])[selected], stored["log"][field]
            )
        new_weights = output.with_name(output.stem + "_weights.npz")
        with np.load(ROOT / row["weights"], allow_pickle=False) as a, np.load(
            new_weights, allow_pickle=False
        ) as b:
            for field in a.files:
                if field != "record":
                    np.testing.assert_array_equal(a[field], b[field])
    return dict(
        depth=row["depth"],
        gamma=row["gamma"],
        matched_history_rows=len(selected),
        accuracy_loss_ipr_step_tau_exact=True,
        final_weight_arrays_exact=True,
    )


def plot(items):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(12, 6.6), sharey="row")
    colors = {3: "#167266", 4: "#775198"}
    for c, gamma in enumerate(GAMMAS):
        for row, data in items:
            if row["gamma"] != gamma:
                continue
            log = data["log"]
            for ax, field in zip(axes[:, c], ("acc_te", "loss_te")):
                ys = np.asarray(log[field]) * (100 if field == "acc_te" else 1)
                ax.plot(
                    log["step"],
                    ys,
                    color=colors[row["depth"]],
                    lw=2,
                    label=f'{row["depth"]} maps',
                )
                ax.plot(log["step"][-1], ys[-1], "o", color=colors[row["depth"]], ms=4)
        axes[0, c].set_title(f"γ = {gamma:,}", fontweight="bold")
        axes[1, c].set_xlabel("Accepted updates")
        for ax in axes[:, c]:
            ax.grid(alpha=0.19)
            ax.spines[["right", "top"]].set_visible(False)
            ax.tick_params(labelsize=9)
    axes[0, 0].set_ylabel("Held-out accuracy (%)")
    axes[1, 0].set_ylabel("Held-out score loss")
    axes[0, 0].legend(frameon=False)
    fig.suptitle(
        "How depth and richness affect held-out modular addition",
        fontsize=17,
        fontweight="bold",
        y=0.99,
    )
    fig.text(
        0.5,
        0.925,
        "Modulo 59  ·  90% training  ·  Seed 0  ·  348 held-out ordered pairs",
        ha="center",
        color="#465866",
    )
    fig.tight_layout(rect=(0.01, 0, 1, 0.90), h_pad=1.5)
    fig.savefig(ROOT / "held-out-trajectories.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    markers = (
        ("first_train99_tau", "o", "First 99% training", "#126b61"),
        ("first_held90_tau", "D", "First 90% held out", "#784995"),
    )
    for y, (row, _) in enumerate(items):
        start = min(row[field] for field, *_ in markers if row[field] != "")
        ax.hlines(y, start, row["tau"], color="#c9d1d3", linewidth=2, zorder=1)
        for field, marker, label, color in markers:
            if row[field] != "":
                # An open circle keeps both markers visible when the crossings coincide.
                ax.plot(
                    row[field],
                    y,
                    marker=marker,
                    linestyle="none",
                    markersize=10 if marker == "o" else 5,
                    color=color,
                    markerfacecolor="none" if marker == "o" else color,
                    markeredgewidth=1.6,
                    label=label if y == 0 else None,
                )
        ax.plot(
            row["tau"],
            y,
            linestyle="none",
            marker="|",
            color="#39464c",
            markersize=13,
            label="Last observation" if y == 0 else None,
        )
    ax.set_yticks(
        range(len(items)),
        [f'γ = {r["gamma"]:,}   ·   {r["depth"]} maps' for r, _ in items],
    )
    ax.set_xscale("log")
    ax.invert_yaxis()
    ax.set_xlabel("Function time τ (log scale)")
    ax.grid(axis="x", alpha=0.19)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_title(
        "When training and held-out accuracy first crossed their thresholds",
        loc="left",
        fontsize=14,
        fontweight="bold",
        pad=20,
    )
    ax.legend(
        ncol=3,
        frameon=False,
        fontsize=9,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.17),
    )
    fig.tight_layout()
    fig.savefig(ROOT / "milestone-times.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--replay",
        action="store_true",
        help="Repeat all six native training runs and compare every saved observation.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of independent processes for --replay.",
    )
    args = parser.parse_args()
    items = [inspect(d, g) for g in GAMMAS for d in (3, 4)]
    comparisons = []
    for g in GAMMAS:
        both = [(r, x["log"]) for r, x in items if r["gamma"] == g]
        for axis in ("tau", "step"):
            cutoff = min(log[axis][-1] for _, log in both)
            for row, log in both:
                index = bisect_right(log[axis], cutoff) - 1
                comparisons.append(
                    dict(
                        gamma=g,
                        axis=axis,
                        cutoff=cutoff,
                        depth=row["depth"],
                        **reading(log, index),
                    )
                )
    write_csv("manifest.csv", [r for r, x in items])
    write_csv("matched-windows.csv", comparisons)
    plot(items)
    if args.replay:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            results = list(pool.map(replay, items))
        write_csv("replay-checks.csv", results)
    print(
        f"Verified {len(items)} endpoint weight files and {sum(r['observations'] for r,x in items)} retained observations."
    )


if __name__ == "__main__":
    main()
